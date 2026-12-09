"""Experiments 3-5: is synthetic-first T3 a gradient-bias correction?

g_* is the population gradient.  Because the flow-matching noise floor does not
depend on theta, the gradient of the population FM loss under the TRUE p equals
the gradient of the analytic excess risk, so a very large batch drawn from p is
a low-variance estimator of g_*.  It is used for diagnostics only.

Naming follows the spec:
    b = g_s^pop - g_*        measured synthetic bias
    c = g_T3   - g_mix       the T3 correction
and the central test is cos(c, -b).
"""
from __future__ import annotations
import json, math, os, sys
from collections import defaultdict

import numpy as np
import torch
from torch import Tensor

from objectives import FMBatch, fm_loss, grad_of
from methods import _nrm


def cos(a: Tensor, b: Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def big_batch(data_x: Tensor, n: int, g: torch.Generator, dev: str) -> FMBatch:
    idx = torch.randint(data_x.shape[0], (n,), generator=g, device=dev)
    return FMBatch(data_x[idx], torch.randn(n, 2, generator=g, device=dev),
                   torch.rand(n, generator=g, device=dev))


def hvp(fm, theta: Tensor, b: FMBatch, v: Tensor) -> Tensor:
    """Exact real-Hessian-vector product by double backward."""
    th = theta.detach().requires_grad_(True)
    loss = fm_loss(fm, th, b)
    (g,) = torch.autograd.grad(loss, th, create_graph=True)
    (h,) = torch.autograd.grad(g @ v, th)
    return h.detach()


def analyse(theta, fm, data, dev, lam=0.5, alpha=3.0, unit=None,
            real_bs=64, synth_bs=16, n_pop=200_000, n_mb=64, seed=0):
    """All of Experiments 3 and 4 at one checkpoint."""
    g = torch.Generator(device=dev).manual_seed(seed)
    unit = unit or 1e-3 * math.sqrt(fm.dim)
    out = {}

    # ---- population gradients (diagnostic only) -------------------------- #
    gstar = grad_of(fm, theta, big_batch(data.test, n_pop, g, dev))
    gs_pop = grad_of(fm, theta, big_batch(data.synth_train, n_pop, g, dev))
    bvec = gs_pop - gstar                       # the synthetic bias
    out["pop"] = dict(gstar_norm=float(gstar.norm()), gs_pop_norm=float(gs_pop.norm()),
                      bias_norm=float(bvec.norm()),
                      bias_rel=float(bvec.norm() / gstar.norm()),
                      cos_gs_gstar=cos(gs_pop, gstar))

    # ---- Experiment 3: bias / variance of each estimator ----------------- #
    acc = defaultdict(list)
    for _ in range(n_mb):
        br = big_batch(data.real_train, real_bs, g, dev)
        bs = big_batch(data.synth_train, synth_bs, g, dev)
        gr = grad_of(fm, theta, br)
        gsy = grad_of(fm, theta, bs)
        gmix = (1 - lam) * gr + lam * gsy
        d = alpha * unit * _nrm(gsy)
        grt = grad_of(fm, theta, br.__class__(br.x1, br.x0, br.t) if False else br) \
              if False else grad_of(fm, theta - d, br)
        gt3 = (1 - lam) * grt + lam * gsy
        acc["real"].append(gr); acc["synth"].append(gsy)
        acc["mix"].append(gmix); acc["t3"].append(gt3)
        acc["_c"].append(gt3 - gmix); acc["_d"].append(d)

    rows = {}
    for name in ("real", "synth", "mix", "t3"):
        G = torch.stack(acc[name])
        mean = G.mean(0)
        rows[name] = dict(
            bias=float((mean - gstar).norm()),
            bias_rel=float((mean - gstar).norm() / gstar.norm()),
            var=float(((G - mean) ** 2).sum(1).mean()),
            mse=float(((G - gstar) ** 2).sum(1).mean()),
            cos_pop=cos(mean, gstar),
            cos_pop_mb=float(np.mean([cos(x, gstar) for x in G])),
            norm=float(mean.norm()))
    out["estimators"] = rows

    # ---- the central test: does the correction oppose the bias? ---------- #
    C = torch.stack(acc["_c"])
    cmean = C.mean(0)
    out["correction"] = dict(
        cos_c_negb=cos(cmean, -bvec),
        cos_c_negb_mb=float(np.mean([cos(x, -bvec) for x in C])),
        corr_norm=float(cmean.norm()),
        bias_norm=float(bvec.norm()),
        # how much of the bias it actually removes, with optimal scaling
        bias_removed_frac=float((cmean @ (-bvec)) / (bvec @ bvec)),
        resid_bias=float((rows["t3"]["bias"])),
        resid_vs_mix=float(rows["t3"]["bias"] / rows["mix"]["bias"]),
        trial_disp=float(torch.stack(acc["_d"]).norm(dim=1).mean()))

    # ---- Experiment 4: is it the real Hessian? --------------------------- #
    br = big_batch(data.real_train, real_bs, g, dev)
    bs = big_batch(data.synth_train, synth_bs, g, dev)
    gr = grad_of(fm, theta, br); gsy = grad_of(fm, theta, bs)
    tay = []
    for a in (0.3, 1.0, 3.0, 10.0):
        d = a * unit * _nrm(gsy)
        c_exact = (1 - lam) * (grad_of(fm, theta - d, br) - gr)
        c_approx = -(1 - lam) * hvp(fm, theta, br, d)   # actual displacement d
        tay.append(dict(alpha=a, disp=float(d.norm()), cos=cos(c_exact, c_approx),
                        rel_err=float((c_exact - c_approx).norm() / (c_exact.norm() + 1e-12)),
                        exact_norm=float(c_exact.norm())))
    out["taylor"] = tay

    # alternative correction directions, all matched in norm to the real T3 one
    d = alpha * unit * _nrm(gsy)
    c_t3 = (1 - lam) * (grad_of(fm, theta - d, br) - gr)
    tgt = c_t3.norm()
    alts = {
        "t3_real_curvature": c_t3,
        "explicit_realH": -(1 - lam) * hvp(fm, theta, br, d),
        "synthetic_H": -(1 - lam) * hvp(fm, theta, bs, d),
        "random_dir": torch.randn(theta.numel(), generator=g, device=dev),
        "real_grad_dir": -gr.clone(),
    }
    out["alternatives"] = {k: dict(cos_negb=cos(v, -bvec),
                                   cos_t3=cos(v, c_t3),
                                   bias_removed=float((_nrm(v) * tgt) @ (-bvec) / (bvec @ bvec)))
                           for k, v in alts.items()}
    return out


def decompose(theta, fm, data, dev, lam=0.5, alpha=3.0, unit=None, n=4096, seed=3):
    """Experiment 5a: how the real-curvature transform acts on the correct and
    hallucinated parts of the synthetic gradient, separately.

        g_s = (1-rho_B) g_good + rho_B g_bad

    Corruption labels are used here for measurement only."""
    g = torch.Generator(device=dev).manual_seed(seed)
    unit = unit or 1e-3 * math.sqrt(fm.dim)
    bad = data.synth_train_bad
    gi = torch.nonzero(~bad).squeeze(1); bi = torch.nonzero(bad).squeeze(1)
    if len(bi) == 0:
        return None

    def gradof(idx, k):
        s = idx[torch.randint(len(idx), (k,), generator=g, device=dev)]
        return grad_of(fm, theta, FMBatch(data.synth_train[s],
                       torch.randn(k, 2, generator=g, device=dev),
                       torch.rand(k, generator=g, device=dev)))

    g_good, g_bad = gradof(gi, n), gradof(bi, n)
    br = big_batch(data.real_train, 1024, g, dev)
    gstar = grad_of(fm, theta, big_batch(data.test, 200_000, g, dev))
    out = {}
    for nm, gc in (("good", g_good), ("bad", g_bad)):
        # effective synthetic coefficient applied to this component:
        #   lam*g  ->  lam*g - alpha*unit*(1-lam) H_r ghat
        corr = -(1 - lam) * hvp(fm, theta, br, alpha * unit * _nrm(gc))
        eff = lam * gc + corr
        out[nm] = dict(
            norm=float(gc.norm()),
            cos_with_gstar=cos(gc, gstar),
            corr_norm=float(corr.norm()),
            # <1 means this component is SUPPRESSED by the transform
            gain=float(eff.norm() / (lam * gc.norm())),
            cos_corr_neg=cos(corr, -gc),
            proj_retained=float((eff @ gc) / (lam * (gc @ gc))))
    out["suppression_ratio"] = out["bad"]["gain"] / out["good"]["gain"]
    out["cos_good_bad"] = cos(g_good, g_bad)
    return out


def exp5_rollout(cfg_base, checkpoint_steps, methods, dev, k=500):
    """Experiment 5b: from one checkpoint, run k steps of each method and report
    the change in every distributional metric."""
    from dataclasses import replace
    from train import make_run
    rows = []
    for ck in checkpoint_steps:
        for nm, (meth, hp) in methods.items():
            cfg = replace(cfg_base, method=meth, hp=hp, steps=ck + k)
            d, data, fm, ctx, m, ev, dg = make_run(cfg)
            for it in range(ck):
                m.step(it)
            before = ev.full(m.theta)
            for it in range(ck, ck + k):
                m.step(it)
            after = ev.full(m.theta)
            rows.append(dict(ckpt=ck, method=nm,
                             **{f"d_{key}": float(after[key] - before[key])
                                for key in ("excess_risk", "halluc_mass", "mode_tv",
                                            "off_rate", "swd")},
                             **{f"after_{key}": float(after[key])
                                for key in ("excess_risk", "halluc_mass")}))
            print("  ", rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    from train import Config, make_run
    rho = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = Config(method="real_only", hp=dict(real_bs=64), n_real_train=64,
                  n_real_val=64, real_bs=64, synth_bs=16, val_bs=64, coverage=8,
                  rho=rho, steps=10_000, eval_every=10**9, full_eval_every=10**9,
                  diag_every=0, strv_probe_every=0, device=dev, lr=1e-3,
                  out="results/_t3diag")
    snaps = (0, 500, 2000, 10000)
    res = {"config": dict(rho=rho, lam=lam, alpha=alpha, snaps=list(snaps))}
    for traj, (meth, hp) in {"real_only": ("real_only", dict(real_bs=64)),
                             "mix": ("mix", dict(lam=lam))}.items():
        from dataclasses import replace
        cfg = replace(base, method=meth, hp=hp)
        d, data, fm, ctx, m, ev, dg = make_run(cfg)
        th = {}
        if 0 in snaps: th[0] = m.theta.clone()
        for it in range(max(snaps)):
            m.step(it)
            if it + 1 in snaps: th[it + 1] = m.theta.clone()
        for st, t in sorted(th.items()):
            r = analyse(t, fm, data, d, lam=lam, alpha=alpha)
            r["decompose"] = decompose(t, fm, data, d, lam=lam, alpha=alpha)
            res[f"{traj}_{st}"] = r
            print(f"[{traj} step {st}] cos(c,-b)={r['correction']['cos_c_negb']:+.4f} "
                  f"bias_removed={r['correction']['bias_removed_frac']:+.4f}", flush=True)
    json.dump(res, open(f"results/t3diag_rho{rho}_lam{lam}_a{alpha}.json", "w"), indent=1)
    print("wrote", f"results/t3diag_rho{rho}_lam{lam}_a{alpha}.json")
