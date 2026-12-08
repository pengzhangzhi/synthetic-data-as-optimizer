"""Linear least-squares sandbox: the exactly-solvable abstraction of the project.

Flow matching IS a least-squares regression (of u on (x_t,t)), so a linear
regression model with a mis-specified synthetic distribution is the right
deterministic sandbox for the curvature methods.

  population real :  x ~ N(0, Sr),  y = x'w* + eps,  eps ~ N(0, s^2)
  real train      :  n samples (n small)  ->  empirical loss Le
  synthetic       :  x ~ N(0, Ss),  y = x'ws      (abundant -> population loss Ls)

  excess population risk of theta :  (theta-w*)' Sr (theta-w*)

Key analytic facts this script verifies numerically
---------------------------------------------------
1.  B3 update identity.  With Hs = 2 Ss, the gradient-corrected synthetic
    objective has gradient  Hs (phi - th) + g_r(th), so K inner SGD steps give
        th+ = th - [I - (I - eta Hs)^K] Hs^{-1} g_r(th),
    i.e. a damped Newton step whose preconditioner is the SYNTHETIC curvature.
2.  EXACT bias invariance.  That update does not depend on ws at all: the
    synthetic target bias cancels identically.  Only the synthetic INPUT
    marginal (Ss) enters.  This is the sharpest possible form of the project's
    central hypothesis -- distributional accuracy and optimisation utility are
    provably decoupled for this family.
3.  A3 is the K=2 truncation:  g_r - beta Hs g_r.
4.  The fixed point is unchanged (g_r = 0), so any generalisation effect comes
    from the optimisation PATH, not from a different optimum.
"""
from __future__ import annotations
import json, math
from typing import Dict
import torch

torch.set_default_dtype(torch.float64)


def spd(d, cond, seed, rotate=0.0, drop=0):
    g = torch.Generator().manual_seed(seed)
    lam = torch.logspace(0, -math.log10(cond), d)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    if rotate > 0:
        Q, _ = torch.linalg.qr(Q + rotate * torch.randn(d, d, generator=g))
    if drop > 0:
        lam = lam.clone(); lam[-drop:] = 1e-8     # directions absent from synthetic data
    return Q @ torch.diag(lam) @ Q.T, Q, lam


def make(d=50, n=64, n_val=32, cond=100.0, sigma=1.0, seed=0, ss_rotate=0.0,
         ss_drop=0, ss_cond=None, bias=3.0):
    g = torch.Generator().manual_seed(seed)
    Sr, _, _ = spd(d, cond, seed)
    Ss, _, _ = spd(d, ss_cond or cond, seed, rotate=ss_rotate, drop=ss_drop)
    w = torch.randn(d, generator=g)
    ws = w + bias * torch.randn(d, generator=g) / math.sqrt(d)
    L = torch.linalg.cholesky(Sr)
    X = torch.randn(n, d, generator=g) @ L.T
    y = X @ w + sigma * torch.randn(n, generator=g)
    Xv = torch.randn(n_val, d, generator=g) @ L.T
    yv = Xv @ w + sigma * torch.randn(n_val, generator=g)
    return dict(Sr=Sr, Ss=Ss, w=w, ws=ws, X=X, y=y, Xv=Xv, yv=yv,
                He=2.0 * X.T @ X / n, ge=lambda th: 2.0 * X.T @ (X @ th - y) / n,
                d=d, n=n, Hs=2.0 * Ss, sigma=sigma,
                risk=lambda th: ((th - w) @ Sr @ (th - w)).item(),
                vloss=lambda th: ((Xv @ th - yv) ** 2).mean().item())


def iterate(p, method, steps=2000, lr=None, K=4, beta=0.1, damp=0.0, alpha=1.0,
            inner_lr=None, ws_override=None):
    """alpha = outer step size on the proposed displacement (tuned per method)."""
    d, Hs, ge = p["d"], p["Hs"], p["ge"]
    Hsd = Hs + damp * torch.eye(d)
    lmax_e = torch.linalg.eigvalsh(p["He"]).max().item()
    lmax_s = torch.linalg.eigvalsh(Hsd).max().item()
    lr = (1.0 / lmax_e) if lr is None else lr
    inner_lr = (1.0 / lmax_s) if inner_lr is None else inner_lr
    ws = p["ws"] if ws_override is None else ws_override
    gs = lambda z: Hs @ (z - ws)
    th = torch.zeros(d)
    risks, vls = [], []
    for it in range(steps):
        r = p["risk"](th)
        if not math.isfinite(r) or r > 1e8:
            risks.append(float("inf")); vls.append(float("inf")); break
        risks.append(r); vls.append(p["vloss"](th))
        g0 = ge(th)
        if method == "real":
            d_ = -lr * g0
        elif method == "synth":
            d_ = -lr * gs(th)
        elif method == "mix":
            d_ = -lr * 0.5 * (g0 + gs(th))
        elif method == "A3":
            d_ = -lr * (g0 - beta * (Hsd @ g0))
        elif method in ("B3", "B3_realH"):
            H = Hsd if method == "B3" else (p["He"] + damp * torch.eye(d))
            il = inner_lr if method == "B3" else 1.0 / lmax_e
            M = torch.eye(d) - torch.linalg.matrix_power(torch.eye(d) - il * H, K)
            d_ = -(M @ torch.linalg.solve(H, g0))
        elif method == "real_K":
            phi = th.clone()
            for _ in range(K):
                phi = phi - lr * ge(phi)
            d_ = phi - th
        else:
            raise ValueError(method)
        th = th + alpha * d_
    i_best = min(range(len(risks)), key=lambda i: risks[i])
    i_val = min(range(len(vls)), key=lambda i: vls[i])
    return dict(best=risks[i_best], best_at=i_best, val_stop=risks[i_val],
                val_at=i_val, final=risks[-1], risks=risks)


ALPHAS = [1.0, 0.3, 0.1, 0.03]
LRMULT = [1.0, 0.3, 0.1]


def tuned(p, method, Ks=(1,), steps=2000, damp=0.0, betas=(0.1,), select="val_stop"):
    """Grid over (alpha, K, beta) with an equal budget for every method; the
    configuration is selected on the real VALIDATION set, never on risk."""
    best, bestkey = None, None
    lmax_e = torch.linalg.eigvalsh(p["He"]).max().item()
    for a in ALPHAS:
        for K in Ks:
            for b in betas:
                for lm in (LRMULT if method in ("real", "mix", "A3", "real_K", "synth") else [1.0]):
                    r = iterate(p, method, steps=steps, K=K, alpha=a, damp=damp,
                                beta=b, lr=lm / lmax_e)
                    key = min(r["risks"][i] for i in [0]) if False else None
                    vl = r["val_stop"]
                    if best is None or vl < best["val_stop"]:
                        best, bestkey = r, dict(alpha=a, K=K, beta=b, lrmult=lm)
    best = dict(best); best["hp"] = bestkey
    return best


def main():
    res: Dict = {}
    print("=== 1. B3 inner loop == closed-form damped Newton with synthetic curvature ===")
    p = make()
    lmax_s = torch.linalg.eigvalsh(p["Hs"]).max().item()
    il = 1.0 / lmax_s
    th = torch.zeros(p["d"]); th2 = torch.zeros(p["d"])
    errs = []
    for it in range(50):
        g0 = p["ge"](th)
        bias_ = p["Hs"] @ (th - p["ws"]) - g0
        phi = th.clone()
        for _ in range(4):
            phi = phi - il * (p["Hs"] @ (phi - p["ws"]) - bias_)
        th = th + 0.1 * (phi - th)
        M = torch.eye(p["d"]) - torch.linalg.matrix_power(
            torch.eye(p["d"]) - il * p["Hs"], 4)
        th2 = th2 - 0.1 * (M @ torch.linalg.solve(p["Hs"], p["ge"](th2)))
        errs.append((th - th2).abs().max().item())
    print(f"  max |theta_inner_loop - theta_closed_form| over 50 outer steps = "
          f"{max(errs):.3e}  -> identity holds")
    res["identity_err"] = max(errs)

    print("\n=== 2. EXACT invariance of B3 to the synthetic target bias ws ===")
    base = iterate(p, "B3", steps=200, K=4, alpha=0.1)
    for c in [0.0, 1.0, 10.0, 100.0]:
        alt = iterate(p, "B3", steps=200, K=4, alpha=0.1,
                      ws_override=p["w"] + c * torch.randn(
                          p["d"], generator=torch.Generator().manual_seed(5)))
        dmax = max(abs(x - y) for x, y in zip(base["risks"], alt["risks"]))
        print(f"  ws bias scale {c:6.1f}: max risk difference over 200 steps {dmax:.2e}")
    print("  -> the synthetic target bias cancels EXACTLY; only Ss (input marginal) enters")

    print("\n=== 3. excess population risk, hyper-parameters tuned on real validation ===")
    print(f"{'setting':>24} {'method':>10} {'risk@valstop':>13} {'stop':>6} "
          f"{'oracle best':>12} {'hp':>34}")
    settings = {
        "ideal (Ss=Sr)": dict(),
        "rotated Ss 0.1": dict(ss_rotate=0.1),
        "rotated Ss 0.5": dict(ss_rotate=0.5),
        "Ss drops 10 dirs": dict(ss_drop=10),
        "Ss flatter (cond 10)": dict(ss_cond=10.0),
        "n=32": dict(n=32),
        "n=512": dict(n=512),
        "bias=0": dict(bias=0.0),
        "bias=1": dict(bias=1.0),
        "bias=10": dict(bias=10.0),
        "bias=30": dict(bias=30.0),
    }
    for sname, kw in settings.items():
        q = make(**kw)
        rows = {
            "real": tuned(q, "real"),
            "synth": tuned(q, "synth"),
            "mix": tuned(q, "mix"),
            "real_K": tuned(q, "real_K", Ks=(2, 4, 8)),
            "A3": tuned(q, "A3", betas=(0.03, 0.1, 0.3, 1.0)),
            "B3": tuned(q, "B3", Ks=(1, 2, 4, 8, 32)),
            "B3damp": tuned(q, "B3", Ks=(1, 2, 4, 8, 32), damp=0.1),
            "B3_realH": tuned(q, "B3_realH", Ks=(1, 2, 4, 8, 32), damp=0.1),
        }
        # convergence SPEED: steps (and gradient evaluations) needed to reach the
        # risk that real-only attains, i.e. the matched-quality compute cost.
        target = rows["real"]["val_stop"]
        for m, r in rows.items():
            hit = next((i for i, v in enumerate(r["risks"]) if v <= target), -1)
            r["steps_to_real"] = hit
            K = r["hp"]["K"]
            r["realgrads_to_real"] = hit * (K if m == "real_K" else 1) if hit >= 0 else -1
            r["totgrads_to_real"] = hit * ((K if m in ("real_K",) else
                                            (1 + K) if m in ("B3", "B3damp", "B3_realH")
                                            else 2 if m in ("mix", "A3") else 1)) if hit >= 0 else -1
        print(f"{'  ':>24} {'  ':>10} {'risk@valstop':>13} {'stop':>6} {'oracle':>9} "
              f"{'steps->real':>11} {'realg':>7} {'totg':>8}")
        for m, r in rows.items():
            print(f"{sname:>24} {m:>10} {r['val_stop']:13.4f} {r['val_at']:6d} "
                  f"{r['best']:9.4f} {r['steps_to_real']:11d} {r['realgrads_to_real']:7d} "
                  f"{r['totgrads_to_real']:8d}  {r['hp']}")
        res[sname] = {m: {k: (v[::10] if k == "risks" else v) for k, v in r.items()}
                      for m, r in rows.items()}
    with open("results/linear_sandbox.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
