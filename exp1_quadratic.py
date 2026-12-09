"""Experiment 1: exact quadratic sandbox for synthetic-first T3.

    R(theta) = 1/2 (theta-tr)^T H_r (theta-tr)      g_r = H_r (theta - tr)
    S(theta) = 1/2 (theta-ts)^T H_s (theta-ts)      g_s = H_s (theta - ts)

with tr = (0,0) and ts = (0,b): coordinate 0 carries useful synthetic
knowledge, coordinate 1 carries synthetic bias.

For a quadratic the Taylor expansion of the T3 correction is EXACT -- the
Hessian is constant, so g_r(theta + d) = g_r(theta) + H_r d with no remainder.
Everything below is therefore exact algebra, verified numerically at the end.
"""
from __future__ import annotations
import itertools, json
import numpy as np

# ----------------------------------------------------------------- update --
# Each method returns the gradient actually committed, as A theta - c, so the
# stationary point is theta* = A^{-1} c and stability is governed by A.

def build(Hr, Hs, ts, lam, alpha, mode, normalized=False, unit=1.0):
    """Return (A, c) with g_update(theta) = A theta - c."""
    I = np.eye(len(ts))
    cs = Hs @ ts                      # g_s = Hs theta - cs
    if mode == "real_only":
        return (1 - 0) * Hr, np.zeros_like(ts)
    if mode == "mix":
        return (1 - lam) * Hr + lam * Hs, lam * cs
    if mode == "t3_synth":
        # phi = theta - delta,  delta = alpha g_s      (or alpha*unit*ghat_s)
        # g~_r = Hr(theta - delta) = g_r - Hr delta
        # g_T3 = (1-lam) g~_r + lam g_s
        if normalized:
            raise ValueError("normalized perturbation is state-dependent; "
                             "use simulate() for that case")
        M = lam * I - alpha * (1 - lam) * Hr
        return (1 - lam) * Hr + M @ Hs, M @ cs
    if mode == "t3_real":
        # phi = theta - alpha g_r ; g~_s = g_s - alpha Hs g_r
        N = (1 - lam) * I - alpha * lam * Hs
        return N @ Hr + lam * Hs, lam * cs
    raise KeyError(mode)


def fixed_point(Hr, Hs, ts, lam, alpha, mode):
    A, c = build(Hr, Hs, ts, lam, alpha, mode)
    return np.linalg.solve(A, c), A


def simulate(Hr, Hs, ts, lam, alpha, mode, lr=0.02, steps=200_000,
             normalized=False, unit=1.0, noise=0.0, seed=0, th0=None):
    """Plain gradient descent; handles the normalized-perturbation case."""
    rng = np.random.default_rng(seed)
    th = np.zeros_like(ts) if th0 is None else th0.copy()
    for _ in range(steps):
        gr = Hr @ th
        if noise:
            gr = gr + noise * rng.standard_normal(th.shape)
        gs = Hs @ (th - ts)
        if mode == "real_only":
            g = gr
        elif mode == "mix":
            g = (1 - lam) * gr + lam * gs
        elif mode == "t3_synth":
            d = alpha * (gs / (np.linalg.norm(gs) + 1e-30) * unit if normalized else gs)
            grt = Hr @ (th - d)
            if noise:
                grt = grt + noise * rng.standard_normal(th.shape)
            g = (1 - lam) * grt + lam * gs
        elif mode == "t3_real":
            d = alpha * (gr / (np.linalg.norm(gr) + 1e-30) * unit if normalized else gr)
            g = (1 - lam) * gr + lam * (Hs @ (th - d - ts))
        th = th - lr * g
        if not np.all(np.isfinite(th)):
            return th, False
    return th, True


def excess(th, Hr):
    return float(0.5 * th @ Hr @ th)


# ------------------------------------------------------------------ report --
def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def main():
    b = 1.0
    ts = np.array([0.0, b])
    lam = 0.5
    out = []
    print("=" * 104)
    print("EXPERIMENT 1: exact stationary points of the 2D quadratic sandbox "
          f"(bias b={b} on coordinate 1, lambda={lam})")
    print("=" * 104)

    cases = {
        "isotropic   Hr=I,        Hs=I":            (np.eye(2), np.eye(2)),
        "bias in HIGH real curv   Hr=d(1,10)":      (np.diag([1., 10.]), np.eye(2)),
        "bias in LOW  real curv   Hr=d(10,1)":      (np.diag([10., 1.]), np.eye(2)),
        "unequal Hs  Hr=d(1,10) Hs=d(5,1)":         (np.diag([1., 10.]), np.diag([5., 1.])),
        "rotated Hs 30deg Hr=d(1,10)":              (np.diag([1., 10.]),
                                                     rot(np.pi/6) @ np.diag([3., 1.]) @ rot(-np.pi/6)),
    }
    for name, (Hr, Hs) in cases.items():
        mu = np.diag(Hr)
        astar = lam / ((1 - lam) * mu[1])      # exact bias-cancelling alpha
        print(f"\n--- {name}   (alpha* = lam/((1-lam)mu_bias) = {astar:.4f})")
        print(f"{'method':22s}{'alpha':>7s}{'theta*_0':>11s}{'theta*_1 (bias)':>17s}"
              f"{'|bias|':>9s}{'excess R':>11s}{'stable':>8s}")
        rows = [("real_only", 0.0), ("mix", 0.0)]
        rows += [("t3_real", astar)] + [("t3_synth", a) for a in
                                        (0.0, 0.25 * astar, 0.5 * astar, astar, 2 * astar)]
        for mode, a in rows:
            try:
                th, A = fixed_point(Hr, Hs, ts, lam, a, mode)
                ev = np.linalg.eigvals(A)
                stable = bool(np.all(ev.real > 0))
                print(f"{mode:22s}{a:7.3f}{th[0]:11.4f}{th[1]:17.4f}"
                      f"{abs(th[1]):9.4f}{excess(th, Hr):11.5f}{str(stable):>8s}")
                out.append(dict(case=name, mode=mode, alpha=a, th0=th[0], th1=th[1],
                                excess=excess(th, Hr), stable=stable))
            except np.linalg.LinAlgError:
                print(f"{mode:22s}{a:7.3f}  singular")

    # ---- numeric verification of the exact algebra ----
    print("\n" + "=" * 104)
    print("NUMERIC VERIFICATION: gradient descent fixed point vs closed form")
    Hr, Hs = np.diag([1., 10.]), np.eye(2)
    astar = lam / ((1 - lam) * 10.)
    worst = 0.0
    for mode, a in [("mix", 0.0), ("t3_synth", astar), ("t3_synth", 0.5 * astar),
                    ("t3_real", astar)]:
        th_c, _ = fixed_point(Hr, Hs, ts, lam, a, mode)
        th_n, ok = simulate(Hr, Hs, ts, lam, a, mode, lr=0.01, steps=400_000)
        e = float(np.abs(th_c - th_n).max()); worst = max(worst, e)
        print(f"  {mode:10s} alpha={a:.4f}  closed form {th_c}  simulated {th_n}  max err {e:.3e}")
    print(f"  worst discrepancy {worst:.3e}")

    # ---- what cancelling the bias costs the useful direction ----
    print("\n" + "=" * 104)
    print("COST OF CANCELLATION: effective synthetic weight w_j = lam - alpha(1-lam)mu_j")
    print("at the bias-cancelling alpha* = lam/((1-lam)mu_bias)")
    print(f"{'mu_useful':>11s}{'mu_bias':>9s}{'alpha*':>9s}{'w_useful':>10s}{'w_bias':>9s}  interpretation")
    for mu0, mu1 in [(1, 1), (1, 2), (1, 10), (10, 1), (5, 10), (10, 10)]:
        a = lam / ((1 - lam) * mu1)
        w0 = lam - a * (1 - lam) * mu0
        w1 = lam - a * (1 - lam) * mu1
        tag = ("useful signal destroyed too" if abs(w0) < 1e-9 else
               "useful signal REVERSED" if w0 < 0 else "useful signal retained")
        print(f"{mu0:11.1f}{mu1:9.1f}{a:9.4f}{w0:10.4f}{w1:9.4f}  {tag}")

    json.dump(out, open("results/exp1_quadratic.json", "w"), indent=1)


if __name__ == "__main__":
    main()


def _vec_sim(Hr, Hs, ts, lam, alpha, mode, lr, steps, noise, nseed):
    """All seeds at once: theta is (nseed,2)."""
    rng = np.random.default_rng(0)
    th = np.zeros((nseed, 2))
    for _ in range(steps):
        gr = th @ Hr.T + noise * rng.standard_normal(th.shape)
        gs = (th - ts) @ Hs.T
        if mode == "real_only":
            g = gr
        elif mode == "mix":
            g = (1 - lam) * gr + lam * gs
        else:
            d = alpha * gs
            grt = (th - d) @ Hr.T + noise * rng.standard_normal(th.shape)
            g = (1 - lam) * grt + lam * gs
        th = th - lr * g
    return list(0.5 * np.einsum("ni,ij,nj->n", th, Hr, th))


def noisy_study(noise=2.0, nseed=200, steps=40_000, lr=0.01):
    """With a NOISY real gradient (the scarce-real-data analogue) synthetic data
    genuinely helps by reducing variance, so bias and variance actually trade."""
    print("\n" + "=" * 104)
    print("NOISY REAL GRADIENT: synthetic data reduces variance but adds bias.")
    print("Stationary E[excess risk], lam=0.5")
    lam, b = 0.5, 1.0
    ts = np.array([0.0, b])
    print(f"(noise={noise}, {nseed} seeds)")
    for label, Hr in [("bias in HIGH real curvature  Hr=diag(1,10)", np.diag([1., 10.])),
                      ("isotropic real curvature     Hr=diag(1,1)",  np.eye(2))]:
        Hs = np.eye(2)
        astar = lam / ((1 - lam) * np.diag(Hr)[1])
        print(f"\n--- {label}   alpha* = {astar:.3f}")
        print(f"{'method':24s}{'alpha':>8s}{'E[excess]':>12s}{'+-':>9s}{'vs mix':>10s}")
        base = None
        for mode, a in [("real_only", 0.0), ("mix", 0.0)] + \
                       [("t3_synth", f * astar) for f in (0.25, 0.5, 1.0, 1.5)]:
            vals = _vec_sim(Hr, Hs, ts, lam, a, mode, lr, steps, noise, nseed)
            m, s = float(np.mean(vals)), float(np.std(vals))
            if mode == "mix":
                base = m
            rel = "" if base is None else f"{(m-base)/base*100:+9.1f}%"
            print(f"{mode:24s}{a:8.3f}{m:12.5f}{s:9.5f}{rel:>10s}")


if __name__ == "__main__":
    noisy_study()
