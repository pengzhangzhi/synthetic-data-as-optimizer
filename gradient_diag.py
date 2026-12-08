"""Fixed-checkpoint mechanistic diagnostics (spec section 8).

Experiment A  can real gradients tell correct from hallucinated synthetic data?
Experiment B  does temporary adaptation improve that separation?
Experiment D  is the corruption easier to see at particular flow-matching times?

Corruption labels and the true distribution are used ONLY here, for measurement.

Key implementation note: the per-sample utility u_i = g_v^T grad L_i is a
directional derivative, so all u_i come from ONE jvp -- no per-sample backward
pass is needed, and the result is exact rather than finite-differenced.
"""
from __future__ import annotations
import json, math, os, sys
from collections import defaultdict

import numpy as np
import torch
from torch import Tensor

from datasets import GMM, build_data
from evaluate import Evaluator
from models import make_model
from objectives import Adam, BatchSampler, FMBatch, fm_loss, grad_of, v_star


# ---------------------------------------------------------------- utils --- #
def per_sample_u(fm, theta: Tensor, b: FMBatch, direction: Tensor):
    """u_i = direction . grad_theta L_i(theta), for every sample, in one jvp."""
    f = lambda th: fm_loss(fm, th, b, reduce="none")
    losses, u = torch.func.jvp(f, (theta,), (direction,))
    return losses.detach(), u.detach()


def responsibilities(g: GMM, x: Tensor, t: Tensor) -> Tensor:
    """Posterior over mixture components given x_t at time t (N(0,I) source)."""
    if t.dim() == 1:                 # same convention as objectives.v_star
        t = t[:, None]
    m = g.centers[None]
    s2 = (g.stds ** 2)[None, :, None]
    a = (1 - t)[:, None] ** 2 + (t[:, None] ** 2) * s2
    d = x[:, None, :] - t[:, None] * m
    logr = (-0.5 * d.pow(2).sum(-1, keepdim=True) / a - torch.log(2 * math.pi * a)
            + torch.log(g.weights)[None, :, None])
    return torch.softmax(logr.squeeze(-1), dim=-1)


def velocity_bias(p: GMM, q: GMM, bad_mask: Tensor, x: Tensor, t: Tensor):
    """v_q - v_p = omega_t(x) [v_bad(x,t) - v_p(x,t)], computed analytically.

    omega_t(x) is the posterior mass of q on its hallucinated components."""
    vq = v_star(q, x, t)
    vp = v_star(p, x, t)
    r = responsibilities(q, x, t)
    omega = r[:, bad_mask].sum(-1)
    return (vq - vp), omega


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg); rank-based, ties counted as 0.5."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    a = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(a)) + 1.0
    # average ranks for ties
    order = np.argsort(a)
    s = a[order]
    rr = r[order].astype(float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            rr[i:j + 1] = rr[i:j + 1].mean()
        i = j + 1
    r[order] = rr
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


# ------------------------------------------------------------ checkpoints - #
def train_checkpoints(cfg, snaps=(0, 500, 2000, 10000)):
    """Train one model, returning theta at the requested steps."""
    from train import make_run
    dev, data, fm, ctx, method, ev, dg = make_run(cfg)
    out = {}
    if 0 in snaps:
        out[0] = method.theta.clone()
    for it in range(max(snaps)):
        method.step(it)
        if (it + 1) in snaps:
            out[it + 1] = method.theta.clone()
    return out, data, fm, ev, dev


# ----------------------------------------------------------- experiment A - #
def expA_B(theta_by_step, data, fm, dev, alphas=(0.0, 0.3, 1.0, 3.0),
           n_synth=4096, n_val=None, seed=7):
    """Utility separation between good and hallucinated synthetic samples,
    at theta and at temporarily adapted parameters (Experiment B)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    rows = []
    val = data.real_val
    bad_all = data.synth_train_bad
    for step, theta in sorted(theta_by_step.items()):
        # verification gradient on the real verification split
        idx = torch.randint(val.shape[0], (val.shape[0],), generator=g, device=dev)
        bv = FMBatch(val[idx], torch.randn(len(idx), 2, generator=g, device=dev),
                     torch.rand(len(idx), generator=g, device=dev))
        gv = grad_of(fm, theta, bv)
        # a synthetic batch with known labels
        si = torch.randint(data.synth_train.shape[0], (n_synth,), generator=g, device=dev)
        bs = FMBatch(data.synth_train[si],
                     torch.randn(n_synth, 2, generator=g, device=dev),
                     torch.rand(n_synth, generator=g, device=dev))
        bad = bad_all[si].cpu().numpy().astype(bool)
        gr = grad_of(fm, theta, FMBatch(
            data.real_train[torch.randint(data.real_train.shape[0], (64,),
                                          generator=g, device=dev)],
            torch.randn(64, 2, generator=g, device=dev),
            torch.rand(64, generator=g, device=dev)))
        gs = grad_of(fm, theta, bs)
        unit = 1.0 / (gr.norm() + 1e-12)
        for mode, base in [("theta", None), ("real_first", gr), ("synth_first", gs)]:
            for a in (alphas if base is not None else (0.0,)):
                if base is None and a != 0.0:
                    continue
                phi = theta if base is None else theta - a * unit * base
                _, u = per_sample_u(fm, phi, bs, gv)
                un = u.cpu().numpy()
                rows.append(dict(step=step, adapt=mode, alpha=float(a),
                                 u_good=float(un[~bad].mean()),
                                 u_bad=float(un[bad].mean()) if bad.any() else float("nan"),
                                 sd_good=float(un[~bad].std()),
                                 sd_bad=float(un[bad].std()) if bad.any() else float("nan"),
                                 # AUROC for detecting corruption: lower u should
                                 # mean "bad", so score = -u
                                 auroc=auroc(-un[bad], -un[~bad]) if bad.any() else float("nan"),
                                 frac_pos_good=float((un[~bad] > 0).mean()),
                                 frac_pos_bad=float((un[bad] > 0).mean()) if bad.any() else float("nan"),
                                 # raw utilities (subsampled) for the histograms
                                 u_sample=un[:3000].tolist(),
                                 bad_sample=bad[:3000].astype(int).tolist()))
    return rows


# ----------------------------------------------------------- experiment D - #
def expD(theta_by_step, data, fm, dev, n=20000, seed=11, nbins=10):
    """Timestep-resolved: analytic velocity bias, gradient alignment, AUROC."""
    g = torch.Generator(device=dev).manual_seed(seed)
    p, q = data.real_gmm, data.synth_gmm
    bad_mask = (q.mode_ids < 0)
    rows = []
    # x_t drawn from the REAL marginal, times stratified over [0,1]
    x1, _ = p.sample(n, g)
    x0 = torch.randn(n, 2, generator=g, device=dev)
    t = torch.rand(n, generator=g, device=dev)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    bias, omega = velocity_bias(p, q, bad_mask, xt, t)
    bias_n = bias.norm(dim=-1)
    # synthetic samples with labels, for per-bin AUROC
    si = torch.randint(data.synth_train.shape[0], (n,), generator=g, device=dev)
    sb = FMBatch(data.synth_train[si], torch.randn(n, 2, generator=g, device=dev),
                 torch.rand(n, generator=g, device=dev))
    bad = data.synth_train_bad[si]
    val = data.real_val
    for step, theta in sorted(theta_by_step.items()):
        vi = torch.randint(val.shape[0], (val.shape[0],), generator=g, device=dev)
        bv = FMBatch(val[vi], torch.randn(len(vi), 2, generator=g, device=dev),
                     torch.rand(len(vi), generator=g, device=dev))
        gv = grad_of(fm, theta, bv)
        _, u = per_sample_u(fm, theta, sb, gv)
        for b in range(nbins):
            lo, hi = b / nbins, (b + 1) / nbins
            m = (t >= lo) & (t < hi)
            ms = (sb.t >= lo) & (sb.t < hi)
            ub = u[ms].cpu().numpy(); bb = bad[ms].cpu().numpy().astype(bool)
            rows.append(dict(step=step, t_lo=lo, t_hi=hi,
                             bias_mag=float(bias_n[m].mean()),
                             omega=float(omega[m].mean()),
                             n_synth=int(ms.sum()),
                             u_good=float(ub[~bb].mean()) if (~bb).any() else float("nan"),
                             u_bad=float(ub[bb].mean()) if bb.any() else float("nan"),
                             auroc=auroc(-ub[bb], -ub[~bb]) if bb.any() and (~bb).any()
                                   else float("nan")))
    return rows


if __name__ == "__main__":
    from train import Config
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rho = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    base = dict(n_real_train=64, n_real_val=64, real_bs=64, synth_bs=128, val_bs=64,
                coverage=8, rho=rho, steps=10_000, eval_every=10**9,
                full_eval_every=10**9, diag_every=0, strv_probe_every=0,
                device=dev, out="results/_graddiag")
    out = {}
    for src, meth, hp in [("real_only", "real_only", dict(real_bs=64)),
                          ("mix", "mix", dict(lam=0.5))]:
        cfg = Config(method=meth, hp=hp, lr=1e-3, **base)
        th, data, fm, ev, dv = train_checkpoints(cfg)
        print(f"[{src}] checkpoints at {sorted(th)}", flush=True)
        out[f"{src}_A"] = expA_B(th, data, fm, dv)
        out[f"{src}_D"] = expD(th, data, fm, dv)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/graddiag_rho{rho}.json", "w"), indent=1)
    print("wrote", f"results/graddiag_rho{rho}.json")
