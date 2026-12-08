"""Stage 0 sanity checks."""
from __future__ import annotations
import json, math, sys
import torch
import torch.nn.functional as F

from datasets import build_data, real_gmm, synthetic_gmm
from evaluate import Evaluator, heun_sample, mode_stats, sliced_wasserstein
from methods import REGISTRY, Ctx
from models import make_model
from objectives import Adam, BatchSampler, FMBatch, fm_loss, grad_of, v_star
from train import Config, run, make_run

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OK, FAIL = [], []

def check(name, cond, info=""):
    (OK if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}", flush=True)


def c0_analytic_vstar():
    """Validate the analytic Bayes-optimal velocity three ways."""
    g = torch.Generator().manual_seed(0)
    gmm = real_gmm()

    # (a) independent derivation: v* = (E[x1|x_t] - x_t) / (1 - t)
    def v_star_alt(gmm, x, t):
        t = t[:, None] if t.dim() == 1 else t
        m = gmm.centers[None]
        s2 = (gmm.stds ** 2)[None, :, None]
        a = (1 - t)[:, None] ** 2 + (t[:, None] ** 2) * s2
        d = x[:, None, :] - t[:, None] * m
        logr = (-0.5 * d.pow(2).sum(-1, keepdim=True) / a - torch.log(2 * math.pi * a)
                + torch.log(gmm.weights)[None, :, None])
        r = torch.softmax(logr.squeeze(-1), -1)[..., None]
        Ex1 = (r * (m + (t[:, None] * s2 / a) * d)).sum(1)
        return (Ex1 - x) / (1 - t)
    xs = torch.randn(512, 2) * 2
    for tv in [0.05, 0.3, 0.5, 0.9]:
        t = torch.full((512,), tv)
        e = (v_star(gmm, xs, t) - v_star_alt(gmm, xs, t)).abs().max().item()
        check(f"vstar: two analytic derivations agree (t={tv})", e < 1e-3, f"max abs {e:.2e}")

    # (b) Monte-Carlo conditional expectation with kernel-bandwidth extrapolation
    for tv, target in [(0.3, torch.tensor([[1.0, 0.5]])),
                       (0.5, torch.tensor([[2.1, 0.3]])),
                       (0.7, torch.tensor([[3.0, 0.2]]))]:
        x1, _ = gmm.sample(2_000_000, g)
        x0 = torch.randn(2_000_000, 2, generator=g)
        t = torch.full((2_000_000,), tv)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        an = v_star(gmm, target, torch.tensor([tv]))[0]
        ests = []
        for h2 in [0.02, 0.01]:
            w = torch.exp(-0.5 * (xt - target).pow(2).sum(-1) / h2)
            ests.append((w[:, None] * (x1 - x0)).sum(0) / w.sum())
        mc = 2 * ests[1] - ests[0]          # Richardson-style bandwidth extrapolation
        err = (mc - an).norm().item()
        check(f"vstar matches MC (t={tv})", err < 0.08,
              f"abs err {err:.3f}, |v*|={an.norm().item():.3f}")

    # (c) end-to-end: training on 100k real samples must drive excess risk to ~0
    cfg = Config(method="real_only", n_real_train=100_000, real_bs=2048, steps=20000,
                 lr=1e-3, device=DEV, n_synth=2000, eval_every=10**9,
                 full_eval_every=20000, diag_every=0, out="results/_sanity",
                 tag="_vstar", stratified=False)
    r = run(cfg, verbose=False)
    check("excess risk -> 0 with abundant real data", r["final"]["excess_risk"] < 0.03,
          f"excess={r['final']['excess_risk']:.4f} test_fm={r['final']['test_fm']:.4f}")
    gap = r["final"]["test_fm"] - r["final"]["test_fm_floor"]
    check("test FM loss - analytic floor == excess risk",
          abs(gap - r["final"]["excess_risk"]) < 0.01,
          f"gap={gap:.4f} excess={r['final']['excess_risk']:.4f}")

def c1_param_restore():
    """Functional perturbation leaves theta bit-identical."""
    fm = make_model(device=DEV)
    th = fm.init(0)
    th_bak = th.clone()
    data = build_data(device=DEV, n_synth=2000, n_test=2000)
    rs = BatchSampler(data.real_train, 128, 0, device=DEV)
    b = rs()
    g = grad_of(fm, th, b)
    phi = th - 0.1 * g / g.norm()
    _ = grad_of(fm, phi, b)
    check("exact parameter restoration", torch.equal(th, th_bak),
          f"max|d|={(th - th_bak).abs().max().item():.2e}")


def c2_limiting_cases():
    """lambda=0 / K=1 / eta->0 reduce to the corresponding baseline, bit-exact."""
    base = dict(steps=12, device=DEV, n_synth=5000, n_test=5000, eval_every=10**9,
                full_eval_every=10**9, diag_every=0, out="results/_sanity")
    def theta_of(method, hp, lr=1e-3):
        cfg = Config(method=method, hp=hp, lr=lr, **base)
        dev, data, fm, ctx, m, ev, dg = make_run(cfg)
        for i in range(cfg.steps):
            m.step(i)
        return m.theta

    t_real = theta_of("real_only", {})
    check("B1 lam=0 == real-only Adam", torch.equal(theta_of("B1", dict(lam=0.0)), t_real),
          f"max|d|={(theta_of('B1', dict(lam=0.0)) - t_real).abs().max():.2e}")
    check("mix lam=0 == real-only Adam",
          torch.allclose(theta_of("mix", dict(lam=0.0)), t_real, atol=0, rtol=0))
    check("C1 cands=[real] == real-only Adam",
          torch.equal(theta_of("C1", dict(cands=["real"], match_norm=False)), t_real))
    check("A2 alpha=0 == real-only Adam", torch.equal(theta_of("A2", dict(alpha=0.0)), t_real))
    check("A3 beta=0 == real-only Adam", torch.equal(theta_of("A3", dict(beta=0.0)), t_real))
    t_sgd = theta_of("real_sgd", dict(K=1))
    t_b3 = theta_of("B3", dict(K=1, outer="sgd"))
    check("B3 K=1 (sgd outer) == real SGD", torch.allclose(t_b3, t_sgd, atol=1e-6),
          f"max|d|={(t_b3 - t_sgd).abs().max():.2e}")


def c3_hvp_vs_fd():
    """Finite-difference curvature must approximate the exact HVP."""
    fm = make_model(device=DEV)
    th = fm.init(1)
    data = build_data(device=DEV, n_synth=20000, n_test=2000)
    ss = BatchSampler(data.synth_train, 4096, 0, device=DEV)
    b = ss()
    g = grad_of(fm, th, b)
    vec = g.clone()
    thr = th.detach().requires_grad_(True)
    l = fm_loss(fm, thr, b)
    (g1,) = torch.autograd.grad(l, thr, create_graph=True)
    (hv,) = torch.autograd.grad((g1 * vec).sum(), thr)
    for eta_unit in [1.0, 0.1, 0.01]:
        eta = eta_unit * 1e-3 * math.sqrt(fm.dim) / vec.norm()
        fd = (grad_of(fm, th, b) - grad_of(fm, th - eta * vec, b)) / eta
        c = F.cosine_similarity(fd, hv, dim=0).item()
        rel = ((fd - hv).norm() / hv.norm()).item()
        check(f"FD curvature ~ exact HVP (unit={eta_unit})", c > 0.9,
              f"cos={c:.4f} rel={rel:.3f}")


def c4_eval_determinism():
    fm = make_model(device=DEV)
    th = fm.init(2)
    data = build_data(device=DEV, n_synth=2000, n_test=20000)
    ev1 = Evaluator(fm, data.real_gmm, data.synth_gmm, data.test, data.missing_modes,
                    n_excess=5000, n_gen=5000, n_test_fm=5000, device=DEV)
    ev2 = Evaluator(fm, data.real_gmm, data.synth_gmm, data.test, data.missing_modes,
                    n_excess=5000, n_gen=5000, n_test_fm=5000, device=DEV)
    a, b = ev1.full(th), ev2.full(th)
    same = all(abs(a[k] - b[k]) < 1e-9 for k in ["excess_risk", "test_fm", "swd", "mode_tv"])
    check("evaluation deterministic for equal seeds", same, json.dumps(
        {k: (a[k], b[k]) for k in ["excess_risk", "swd"]}))


def c5_distribution_learning():
    """real-only learns 8 modes; synth-only learns the synthetic distribution."""
    base = dict(steps=4000, device=DEV, eval_every=10**9, full_eval_every=4000,
                diag_every=0, out="results/_sanity", heun_steps=50)
    r = run(Config(method="real_only", tag="_sanity", **base), verbose=False)
    check("real-only recovers 8 modes", r["final"]["modes_recovered"] == 8,
          f"modes={r['final']['modes_recovered']} tv={r['final']['mode_tv']:.3f} "
          f"off={r['final']['off_rate']:.3f} ex={r['final']['excess_risk']:.3f}")
    s = run(Config(method="synth_only", tag="_sanity", **base), verbose=False)
    covered = set(s["covered"]) ; missing = set(s["missing"])
    p = s["final"]["mode_probs"]
    mass_missing = sum(p[i] for i in missing)
    check("synth-only covers only synthetic modes", mass_missing < 0.02,
          f"missing mass={mass_missing:.4f} covered mass={sum(p[i] for i in covered):.3f} "
          f"ex_real={s['final']['excess_risk']:.3f} ex_synth={s['final']['excess_risk_synth']:.3f}")
    check("synth-only fits synthetic better than real",
          s["final"]["excess_risk_synth"] < s["final"]["excess_risk"],
          f"{s['final']['excess_risk_synth']:.3f} < {s['final']['excess_risk']:.3f}")
    m = run(Config(method="mix", hp=dict(lam=0.5), tag="_sanity", **base), verbose=False)
    check("direct mixing shifts mode probabilities",
          m["final"]["missing_mode_mass"] < r["final"]["missing_mode_mass"] * 0.8,
          f"mix mm={m['final']['missing_mode_mass']:.4f} real mm={r['final']['missing_mode_mass']:.4f}")


def c6_opt_state():
    """Rejected C1 candidates must not touch optimiser state."""
    cfg = Config(method="C1", hp=dict(cands=["real", "mix50", "none"], match_norm=True),
                 steps=5, device=DEV, n_synth=5000, n_test=2000, eval_every=10**9,
                 full_eval_every=10**9, diag_every=0, out="results/_sanity")
    dev, data, fm, ctx, m, ev, dg = make_run(cfg)
    for i in range(3):
        st_before = m.opt.state_dict()
        cands, loss, gr = m._build()
        bval = ctx.val()
        for k, (d, _) in cands.items():
            ctx.l(m.theta + d, bval, "val")
        st_after = m.opt.state_dict()
        same = (torch.equal(st_before["m"], st_after["m"])
                and torch.equal(st_before["v"], st_after["v"])
                and st_before["t"] == st_after["t"])
        check(f"C1 candidate scoring leaves optimiser state intact (iter {i})", same)


if __name__ == "__main__":
    which = sys.argv[1:] or ["0", "1", "2", "3", "4", "5", "6"]
    fns = {"0": c0_analytic_vstar, "1": c1_param_restore, "2": c2_limiting_cases,
           "3": c3_hvp_vs_fd, "4": c4_eval_determinism, "5": c5_distribution_learning,
           "6": c6_opt_state}
    for w in which:
        print(f"\n=== check {w} ===", flush=True)
        fns[w]()
    print(f"\n{len(OK)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
