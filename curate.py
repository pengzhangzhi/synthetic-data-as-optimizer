"""Experiments 2 and 3: learn synthetic weights, then retrain a FRESH model.

Outer loop optimises group weights by backprop through K inner steps; the
student is carried forward (the inner steps are committed), so the cost is the
unrolled training plus one outer backward per outer step.

Experiment 3 then throws that student away and trains a new one from scratch on
the frozen learned weights -- the test of whether we improved the DATASET or
merely one trajectory.
"""
from __future__ import annotations
import json, math, os, sys, time
from dataclasses import asdict, replace

import numpy as np
import torch

import bilevel as B
from objectives import FMBatch, fm_loss
from train import Config, make_run


def sample_batches(data, K, real_bs, synth_bs, gen, dev, ga):
    rb, sb, gi = [], [], []
    for _ in range(K):
        i = torch.randint(data.real_train.shape[0], (real_bs,), generator=gen, device=dev)
        rb.append(FMBatch(data.real_train[i], torch.randn(real_bs, 2, generator=gen, device=dev),
                          torch.rand(real_bs, generator=gen, device=dev)))
        j = torch.randint(data.synth_train.shape[0], (synth_bs,), generator=gen, device=dev)
        sb.append(FMBatch(data.synth_train[j], torch.randn(synth_bs, 2, generator=gen, device=dev),
                          torch.rand(synth_bs, generator=gen, device=dev)))
        gi.append(ga[j])
    return rb, sb, gi


def curate(rho=0.5, ngroups=32, lam=0.5, K=10, outer_lr=0.05, total_steps=10_000,
           inner_lr=1e-3, real_bs=64, synth_bs=16, seed=0, data_seed=0,
           n_real_train=64, free_lambda=False, log_every=20, device=None):
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config(method="mix", hp=dict(lam=lam), n_real_train=n_real_train,
                 n_real_val=n_real_train, real_bs=real_bs, synth_bs=synth_bs,
                 val_bs=64, coverage=8, rho=rho, steps=total_steps,
                 eval_every=10**9, full_eval_every=10**9, diag_every=0,
                 strv_probe_every=0, device=dev, lr=inner_lr, seed=seed,
                 data_seed=data_seed, out="results/_curate")
    d, data, fm, ctx, m, ev, dg = make_run(cfg)
    ga = B.kmeans(data.synth_train, ngroups, seed=0)
    bad = data.synth_train_bad
    gen = torch.Generator(device=dev).manual_seed(seed + 7)

    logits = torch.zeros(ngroups, device=dev, requires_grad=True)
    wopt = torch.optim.Adam([logits], lr=outer_lr)
    theta = fm.init(seed).to(dev)
    opt = B.DiffAdam(inner_lr)
    hist, n_outer = [], total_steps // K
    t0 = time.time()
    counters = dict(inner_grad=0, outer_grad=0, val_fwd=0)

    for o in range(n_outer):
        rb, sb, gi = sample_batches(data, K, real_bs, synth_bs, gen, dev, ga)
        vi = torch.randint(data.real_val.shape[0], (64,), generator=gen, device=dev)
        vb = FMBatch(data.real_val[vi], torch.randn(64, 2, generator=gen, device=dev),
                     torch.rand(64, generator=gen, device=dev))
        # ---- differentiable unroll, then outer step on the weights --------
        th_in = theta.detach().requires_grad_(True)
        thK, optK = B.unroll(fm, th_in, opt, K, lam, rb, sb, gi, logits,
                             create_graph=True)
        J = fm_loss(fm, thK, vb)
        wopt.zero_grad(); J.backward(); wopt.step()
        counters["inner_grad"] += K * (real_bs + synth_bs)
        counters["outer_grad"] += K * (real_bs + synth_bs)
        counters["val_fwd"] += 64
        # ---- commit the inner steps with the UPDATED weights --------------
        with torch.no_grad():
            lg = logits.detach()
        th = theta.detach()
        o2 = opt
        for k in range(K):
            thr = th.requires_grad_(True)
            w = torch.nn.functional.softplus(lg)[gi[k]]
            loss = (1 - lam) * fm_loss(fm, thr, rb[k]) + \
                   lam * B.weighted_synth_loss(fm, thr, sb[k], w)
            (g,) = torch.autograd.grad(loss, thr)
            th, o2 = o2.step(th.detach(), g.detach())
            th = th.detach()
        theta, opt = th, o2.detach()

        if o % log_every == 0 or o == n_outer - 1:
            w = torch.nn.functional.softplus(logits.detach())
            st = B.weight_stats(w, bad, ga)
            st.update(outer=o, step=o * K, J=float(J.detach()))
            hist.append(st)
            if o % (log_every * 10) == 0:
                print(f"  outer {o:5d}/{n_outer} J={st['J']:.4f} rho_eff={st['rho_eff']:.4f} "
                      f"ESS%={st['ess_frac']:.3f} w_bad/w_good={st['w_ratio']:.3f}", flush=True)

    w = torch.nn.functional.softplus(logits.detach())
    final = ev.full(theta)
    return dict(weights=w.cpu().tolist(), assign_hash=int(ga.sum()),
                hist=hist, final={k: float(v) for k, v in final.items()
                                  if isinstance(v, (int, float))},
                stats=B.weight_stats(w, bad, ga), counters=counters,
                wall=time.time() - t0,
                config=dict(rho=rho, ngroups=ngroups, lam=lam, K=K, outer_lr=outer_lr,
                            total_steps=total_steps, seed=seed, data_seed=data_seed,
                            n_real_train=n_real_train)), (w, ga, data, fm, ev, dev, cfg)


def retrain_fresh(w, ga, data, fm, ev, dev, cfg, lam=0.5, steps=10_000, seeds=(0, 1, 2),
                  mode="learned", rng_seed=0):
    """Experiment 3: fresh student on the FROZEN learned weights."""
    out = []
    bad = data.synth_train_bad
    for sd in seeds:
        gen = torch.Generator(device=dev).manual_seed(1000 + sd)
        if mode == "learned":
            wg = w.clone()
        elif mode == "random":                       # matched ESS, random assignment
            perm = torch.randperm(len(w), generator=gen, device=dev)
            wg = w[perm].clone()
        elif mode == "uniform":
            wg = torch.ones_like(w)
        else:
            raise KeyError(mode)
        theta = fm.init(sd).to(dev)
        opt = B.DiffAdam(cfg.lr)
        for it in range(steps):
            i = torch.randint(data.real_train.shape[0], (cfg.real_bs,), generator=gen, device=dev)
            br = FMBatch(data.real_train[i], torch.randn(cfg.real_bs, 2, generator=gen, device=dev),
                         torch.rand(cfg.real_bs, generator=gen, device=dev))
            j = torch.randint(data.synth_train.shape[0], (cfg.synth_bs,), generator=gen, device=dev)
            bs = FMBatch(data.synth_train[j], torch.randn(cfg.synth_bs, 2, generator=gen, device=dev),
                         torch.rand(cfg.synth_bs, generator=gen, device=dev))
            thr = theta.requires_grad_(True)
            loss = (1 - lam) * fm_loss(fm, thr, br) + \
                   lam * B.weighted_synth_loss(fm, thr, bs, wg[ga[j]])
            (g,) = torch.autograd.grad(loss, thr)
            theta, opt = opt.step(theta.detach(), g.detach())
            theta = theta.detach()
        f = ev.full(theta)
        out.append(dict(mode=mode, seed=sd, rho_eff=B.weight_stats(wg, bad, ga)["rho_eff"],
                        **{k: float(v) for k, v in f.items() if isinstance(v, (int, float))}))
        print(f"    fresh[{mode}] seed {sd}: excess {out[-1]['excess_risk']:.4f} "
              f"halluc {out[-1]['halluc_mass']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    rho = float(sys.argv[1]); K = int(sys.argv[2]); ng = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    ds = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    nrt = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    tag = f"rho{rho}_K{K}_g{ng}_n{nrt}_d{ds}_s{seed}"
    print(f"=== curate {tag}", flush=True)
    res, ctx = curate(rho=rho, K=K, ngroups=ng, seed=seed, data_seed=ds, n_real_train=nrt)
    w, ga, data, fm, ev, dev, cfg = ctx
    print(f"  final rho_eff {res['stats']['rho_eff']:.4f} "
          f"(started {rho})  excess {res['final']['excess_risk']:.4f}", flush=True)
    res["fresh"] = []
    for mode in ("learned", "uniform", "random"):
        res["fresh"] += retrain_fresh(w, ga, data, fm, ev, dev, cfg, mode=mode)
    os.makedirs("results/curate", exist_ok=True)
    json.dump(res, open(f"results/curate/{tag}.json", "w"), indent=1)
    print("wrote", f"results/curate/{tag}.json")
