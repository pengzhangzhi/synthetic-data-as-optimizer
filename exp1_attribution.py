"""Experiment 1: does downstream attribution identify hallucinated samples?

Group-level hypergradients at fixed checkpoints, for unroll horizons K=1,10,100,
scored against the known corruption labels (DIAGNOSTIC ONLY) and -- more
importantly -- validated against actual training interventions.
"""
from __future__ import annotations
import json, math, sys
from collections import defaultdict

import numpy as np
import torch

import bilevel as B
from gradient_diag import auroc
from objectives import FMBatch, fm_loss
from train import Config, make_run


def make_batches(data, K, real_bs, synth_bs, gen, dev, gassign):
    rb, sb, gi = [], [], []
    for _ in range(K):
        i = torch.randint(data.real_train.shape[0], (real_bs,), generator=gen, device=dev)
        rb.append(FMBatch(data.real_train[i], torch.randn(real_bs, 2, generator=gen, device=dev),
                          torch.rand(real_bs, generator=gen, device=dev)))
        j = torch.randint(data.synth_train.shape[0], (synth_bs,), generator=gen, device=dev)
        sb.append(FMBatch(data.synth_train[j], torch.randn(synth_bs, 2, generator=gen, device=dev),
                          torch.rand(synth_bs, generator=gen, device=dev)))
        gi.append(gassign[j])
    return rb, sb, gi


def group_corruption(gassign, bad, ngroups):
    """Fraction of each cluster that is hallucinated (diagnostic only)."""
    return torch.tensor([bad[gassign == g].float().mean() if (gassign == g).any() else 0.0
                         for g in range(ngroups)])


def run(rho=0.5, ngroups=32, lam=0.5, inner_lr=1e-3, n_rep=24, seed=0,
        snaps=(0, 500, 2000, 10000), Ks=(1, 10, 100)):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config(method="mix", hp=dict(lam=lam), n_real_train=64, n_real_val=64,
                 real_bs=64, synth_bs=16, val_bs=64, coverage=8, rho=rho,
                 steps=max(snaps), eval_every=10**9, full_eval_every=10**9,
                 diag_every=0, strv_probe_every=0, device=dev, lr=1e-3,
                 out="results/_attr")
    d, data, fm, ctx, m, ev, dg = make_run(cfg)

    # --- unsupervised grouping: K-means on the raw synthetic samples -------
    ga = B.kmeans(data.synth_train, ngroups, seed=0)
    bad = data.synth_train_bad
    gc = group_corruption(ga, bad, ngroups).to(dev)      # diagnostic only
    print(f"[rho={rho}] group corruption: min {gc.min():.3f} max {gc.max():.3f} "
          f"| {(gc>0.5).sum().item()}/{ngroups} groups majority-bad", flush=True)

    th = {}
    if 0 in snaps: th[0] = m.theta.clone()
    for it in range(max(snaps)):
        m.step(it)
        if it + 1 in snaps: th[it + 1] = m.theta.clone()

    gen = torch.Generator(device=dev).manual_seed(seed + 100)
    rows, scores = [], {}
    for st, theta in sorted(th.items()):
        for K in Ks:
            acc = []
            for r in range(n_rep):
                rb, sb, gi = make_batches(data, K, 64, 16, gen, dev, ga)
                vi = torch.randint(data.real_val.shape[0], (64,), generator=gen, device=dev)
                vb = FMBatch(data.real_val[vi], torch.randn(64, 2, generator=gen, device=dev),
                             torch.rand(64, generator=gen, device=dev))
                lg = torch.zeros(ngroups, device=dev)    # uniform weights
                gw, _ = B.hypergrad(fm, theta, B.DiffSGD(inner_lr), K, lam,
                                    rb, sb, gi, lg, vb)
                acc.append(gw)
            Gm = torch.stack(acc)
            s = Gm.mean(0)
            # positive hypergradient => upweighting this group HURTS val loss
            seen = (Gm != 0).any(0)
            a = auroc(s[seen & (gc > 0.5)].cpu().numpy(), s[seen & (gc <= 0.5)].cpu().numpy())
            # stability: split-half agreement across independent val batches
            h1, h2 = Gm[:n_rep // 2].mean(0), Gm[n_rep // 2:].mean(0)
            stab = float(torch.corrcoef(torch.stack([h1[seen], h2[seen]]))[0, 1])
            cc = float(torch.corrcoef(torch.stack([s[seen], gc[seen]]))[0, 1])
            rows.append(dict(step=st, K=K, auroc=a, stability=stab, corr_with_corruption=cc,
                             n_seen=int(seen.sum()),
                             mean_bad=float(s[seen & (gc > 0.5)].mean()),
                             mean_good=float(s[seen & (gc <= 0.5)].mean())))
            scores[f"{st}_{K}"] = s.cpu().tolist()
            print(f"  step {st:6d} K={K:4d}  AUROC {a:.3f}  stability {stab:+.3f} "
                  f"corr(score,corruption) {cc:+.3f}", flush=True)
    return dict(rows=rows, scores=scores, group_corruption=gc.cpu().tolist(),
                assign=ga.cpu().tolist(), config=dict(rho=rho, ngroups=ngroups, lam=lam))


if __name__ == "__main__":
    rho = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    ng = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    out = run(rho=rho, ngroups=ng)
    json.dump(out, open(f"results/attr_rho{rho}_g{ng}.json", "w"), indent=1)
    print("wrote", f"results/attr_rho{rho}_g{ng}.json")
