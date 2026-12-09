"""Experiment 0: exact categorical sandbox for bilevel synthetic curation.

Student over C categories, trained by weighted maximum likelihood:

    L(theta, w) = (1-lam) * CE(p_train, theta) + lam * CE(m(w), theta)
    m_i(w)      = w_i q_i / sum_j w_j q_j

The population minimiser over the simplex is available in closed form,

    theta*(w) = (1-lam) p_train + lam m(w),                              (1)

so the outer objective J(w) = CE(p_val, theta*(w)) can be studied exactly and
the bilevel optimum solved analytically:

    lam m* = p_val - (1-lam) p_train     (projected onto the simplex)      (2)

Equation (2) is the whole identifiability story: downstream optimisation steers
the student to the VALIDATION distribution, not to the true p -- and it will
happily spend synthetic weight cancelling the TRAINING set's sampling error.
"""
from __future__ import annotations
import json
import numpy as np

EPS = 1e-12


def theta_star(p_train, m, lam):
    return (1 - lam) * np.asarray(p_train) + lam * np.asarray(m)


def m_of_w(w, q):
    wq = np.asarray(w) * np.asarray(q)
    s = wq.sum()
    return wq / s if s > EPS else np.full_like(wq, 1.0 / len(wq))


def J(w, q, p_train, p_val, lam):
    th = theta_star(p_train, m_of_w(w, q), lam)
    return float(-(np.asarray(p_val) * np.log(np.clip(th, EPS, None))).sum())


def grad_J(w, q, p_train, p_val, lam):
    """dJ/dw_i, exact (chain rule through the normalised weighted mean)."""
    w, q, p_val = map(np.asarray, (w, q, p_val))
    wq = w * q; s = wq.sum()
    m = wq / s
    th = theta_star(p_train, m, lam)
    dJ_dth = -p_val / np.clip(th, EPS, None)
    dJ_dm = lam * dJ_dth
    # dm_j/dw_i = q_i (delta_ij - m_j) / s
    return np.array([(q[i] * (dJ_dm[i] - (dJ_dm * m).sum())) / s
                     for i in range(len(w))])


def simplex_proj(v):
    """Euclidean projection onto the probability simplex."""
    v = np.asarray(v, float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    r = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    return np.maximum(v - (css[r] - 1) / (r + 1), 0)


def bilevel_optimum(q, p_train, p_val, lam):
    """Closed-form optimal m (eq. 2), projected, plus the weights realising it."""
    m_ideal = (np.asarray(p_val) - (1 - lam) * np.asarray(p_train)) / lam
    m = simplex_proj(m_ideal)
    w = np.where(np.asarray(q) > EPS, m / np.clip(q, EPS, None), 0.0)
    w = w / max(w.max(), EPS)
    return m, w, m_ideal


def optimise(q, p_train, p_val, lam, steps=20000, lr=0.5, seed=0):
    """Gradient descent on log-weights, as the neural method will do."""
    a = np.zeros(len(q))
    for _ in range(steps):
        w = np.log1p(np.exp(a))                      # softplus
        g = grad_J(w, q, p_train, p_val, lam)
        a = a - lr * g * (1 - 1 / (1 + np.exp(a)))   # chain through softplus
    return np.log1p(np.exp(a))


def tv(a, b):
    return float(0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum())


def report(name, q, p_train, p_val, p_true, lam=0.5, bad=(2,), verbose=True):
    C = len(q)
    w_u = np.ones(C)
    m_u = m_of_w(w_u, q)
    th_u = theta_star(p_train, m_u, lam)
    m_o, w_o, m_ideal = bilevel_optimum(q, p_train, p_val, lam)
    th_o = theta_star(p_train, m_o, lam)
    w_gd = optimise(q, p_train, p_val, lam)
    th_gd = theta_star(p_train, m_of_w(w_gd, q), lam)
    rho_u = float(m_u[list(bad)].sum())
    rho_o = float(m_of_w(w_gd, q)[list(bad)].sum())
    if verbose:
        print(f"\n=== {name}")
        print(f"  q        {np.round(q,4)}")
        print(f"  p_train  {np.round(p_train,4)}   p_val {np.round(p_val,4)}"
              f"   p_true {np.round(p_true,4)}")
        print(f"  ideal lam*m (pre-projection) {np.round(m_ideal,4)}"
              f"{'   <-- INFEASIBLE (negative)' if (m_ideal < -1e-9).any() else ''}")
        print(f"  {'':22s}{'TV to p_true':>14s}{'TV to p_val':>13s}{'eff. corruption':>17s}")
        print(f"  {'uniform weights':22s}{tv(th_u,p_true):14.5f}{tv(th_u,p_val):13.5f}{rho_u:17.4f}")
        print(f"  {'bilevel (gd on w)':22s}{tv(th_gd,p_true):14.5f}{tv(th_gd,p_val):13.5f}{rho_o:17.4f}")
        print(f"  {'bilevel (closed form)':22s}{tv(th_o,p_true):14.5f}{tv(th_o,p_val):13.5f}"
              f"{float(m_o[list(bad)].sum()):17.4f}")
        print(f"  learned w (normalised)  {np.round(w_gd/w_gd.max(),4)}")
    return dict(name=name, tv_uniform=tv(th_u, p_true), tv_bilevel=tv(th_gd, p_true),
                rho_uniform=rho_u, rho_bilevel=rho_o, w=list(w_gd / w_gd.max()))


def check_gradient():
    rng = np.random.default_rng(0)
    q = np.array([0.35, 0.35, 0.30]); pt = np.array([0.5, 0.5, 0.0])
    pv = np.array([0.5, 0.5, 0.0]); lam = 0.5
    w = rng.uniform(0.5, 1.5, 3)
    g = grad_J(w, q, pt, pv, lam)
    fd = np.zeros(3); h = 1e-6
    for i in range(3):
        wp = w.copy(); wm = w.copy(); wp[i] += h; wm[i] -= h
        fd[i] = (J(wp, q, pt, pv, lam) - J(wm, q, pt, pv, lam)) / (2 * h)
    err = float(np.abs(g - fd).max() / np.abs(fd).max())
    print(f"gradient check: analytic {np.round(g,6)}  finite-diff {np.round(fd,6)}"
          f"  rel err {err:.2e}")
    assert err < 1e-6
    return err


if __name__ == "__main__":
    print("=" * 96)
    print("EXPERIMENT 0: categorical sandbox -- when can downstream real loss clean a dataset?")
    print("=" * 96)
    check_gradient()
    lam = 0.5
    out = []
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.35, 0.35, 0.30])
    out.append(report("A. population limit: hallucinated category, exact p",
                      q, p, p, p, lam, bad=(2,)))

    # finite real samples
    rng = np.random.default_rng(0)
    for n in (64, 256):
        tr = rng.multinomial(n, p) / n
        va = rng.multinomial(n, p) / n
        out.append(report(f"B. finite real data, n_train=n_val={n}", q, tr, va, p, lam, bad=(2,)))

    # wrong synthetic frequencies, no hallucination
    out.append(report("C. wrong synthetic frequencies (no hallucinated category)",
                      np.array([0.8, 0.2, 0.0]) + np.array([0, 0, EPS]),
                      p, p, p, lam, bad=(2,)))

    # rare legitimate mode, present in validation
    p3 = np.array([0.5, 0.45, 0.05])
    q3 = np.array([0.35, 0.33, 0.02, 0.30])
    p3b = np.array([0.5, 0.45, 0.05, 0.0])
    out.append(report("D. rare legitimate mode (present in p_val) + hallucination",
                      q3, p3b, p3b, p3b, lam, bad=(3,)))

    # rare legitimate mode MISSING from the validation sample
    pv_missing = np.array([0.5263, 0.4737, 0.0, 0.0])
    out.append(report("E. rare legitimate mode ABSENT from p_val + hallucination",
                      q3, p3b, pv_missing, p3b, lam, bad=(3,)))
    json.dump(out, open("results/exp0_categorical.json", "w"), indent=1)
