"""Figures for REPORT_SYNTHETIC_VERIFICATION.md (spec section 13)."""
import json, math, sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

OUT = "results/figs_verif"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 8,
                     "axes.grid": True, "grid.alpha": .25})
GOOD, BAD = "#2b6cb0", "#c53030"


def fig_utility_hist(rho=0.5):
    d = json.load(open(f"results/graddiag_rho{rho}.json"))
    rows = [r for r in d["real_only_A"] if r["adapt"] == "theta"]
    fig, ax = plt.subplots(1, len(rows), figsize=(3.1*len(rows), 2.6), sharey=True)
    for a, r in zip(np.atleast_1d(ax), rows):
        u = np.array(r["u_sample"]); b = np.array(r["bad_sample"]).astype(bool)
        lo, hi = np.percentile(u, [1, 99])
        bins = np.linspace(lo, hi, 60)
        a.hist(u[~b], bins=bins, alpha=.6, color=GOOD, density=True, label="correct")
        a.hist(u[b],  bins=bins, alpha=.6, color=BAD,  density=True, label="hallucinated")
        a.axvline(0, color="k", lw=.8, ls=":")
        a.set_title(f"step {r['step']}   AUROC {r['auroc']:.3f}")
        a.set_xlabel(r"$u_i=g_v^\top\nabla L_i$")
    np.atleast_1d(ax)[0].set_ylabel("density"); np.atleast_1d(ax)[0].legend(fontsize=6)
    fig.suptitle(f"Per-sample gradient utility, correct vs hallucinated synthetic data "
                 f"(real-only checkpoints, rho={rho})", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/figA_utility_hist.png"); plt.close(fig)


def fig_adaptation(rho=0.5):
    d = json.load(open(f"results/graddiag_rho{rho}.json"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, src in zip(axes, ("real_only", "mix")):
        rows = d[f"{src}_A"]
        steps = sorted({r["step"] for r in rows})
        for mode, mk in [("real_first", "o-"), ("synth_first", "s-")]:
            for a in (0.3, 1.0, 3.0):
                y = [next(r["auroc"] for r in rows if r["step"] == st
                          and r["adapt"] == mode and r["alpha"] == a) for st in steps]
                ax.plot(range(len(steps)), y, mk, ms=3, lw=1,
                        alpha={0.3: .35, 1.0: .6, 3.0: 1.0}[a],
                        color=GOOD if mode == "real_first" else BAD,
                        label=f"{mode} a={a}")
        y0 = [next(r["auroc"] for r in rows if r["step"] == st and r["adapt"] == "theta")
              for st in steps]
        ax.plot(range(len(steps)), y0, "k^--", ms=4, lw=1.2, label=r"at $\theta$ ($\alpha$=0)")
        ax.axhline(.5, color="gray", lw=.8)
        ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps)
        ax.set_xlabel("checkpoint (step)"); ax.set_title(f"{src} trajectory")
    axes[0].set_ylabel("corruption-detection AUROC")
    axes[1].legend(fontsize=5, ncol=2, loc="upper right")
    fig.suptitle(f"Experiment B: does temporary adaptation improve verification?  "
                 f"(rho={rho}; 0.5 = chance)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/figB_adaptation.png"); plt.close(fig)


def fig_timestep(rho=0.5):
    d = json.load(open(f"results/graddiag_rho{rho}.json"))
    rows = d["real_only_D"]
    steps = sorted({r["step"] for r in rows})
    t = [(r["t_lo"]+r["t_hi"])/2 for r in rows if r["step"] == steps[0]]
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.7))
    bias = [r["bias_mag"] for r in rows if r["step"] == steps[0]]
    om = [r["omega"] for r in rows if r["step"] == steps[0]]
    ax[0].plot(t, bias, "o-", color=BAD, label=r"$\|v_q-v_p\|$")
    ax[0].plot(t, om, "s-", color=GOOD, label=r"$\omega_t$")
    ax[0].set_xlabel("flow-matching time $t$"); ax[0].legend(fontsize=6)
    ax[0].set_title("analytic population bias")
    for st in steps:
        rr = [r for r in rows if r["step"] == st]
        ax[1].plot(t, [r["auroc"] for r in rr], "o-", ms=3, lw=1, label=f"step {st}")
        ax[2].plot(t, [r["u_bad"]-r["u_good"] for r in rr], "o-", ms=3, lw=1)
    ax[1].axhline(.5, color="gray", lw=.8); ax[1].set_ylabel("AUROC")
    ax[1].set_xlabel("$t$"); ax[1].set_title("corruption detectability"); ax[1].legend(fontsize=6)
    ax[2].axhline(0, color="gray", lw=.8); ax[2].set_xlabel("$t$")
    ax[2].set_title(r"$\bar u_{bad}-\bar u_{good}$")
    fig.suptitle(f"Experiment D: the velocity-field bias concentrates at small $t$ "
                 f"(rho={rho})", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/figD_timestep.png"); plt.close(fig)


def fig_bias_field(rho=0.5):
    """Analytic v_q - v_p = omega_t(x)[v_bad - v_p] over the plane, at three t."""
    from datasets import build_data
    from gradient_diag import velocity_bias
    d = build_data(n_real_train=64, n_real_val=64, n_synth=10, n_test=10, rho=rho)
    p, q = d.real_gmm, d.synth_gmm; badm = q.mode_ids < 0
    ts = (0.15, 0.5, 0.9)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    gx = torch.linspace(-7, 7, 120)
    X, Y = torch.meshgrid(gx, gx, indexing="xy")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1)], -1)
    for ax, tv in zip(axes, ts):
        tt = torch.full((pts.shape[0],), tv)
        b, om = velocity_bias(p, q, badm, pts, tt)
        m = ax.pcolormesh(X, Y, b.norm(dim=-1).reshape(X.shape), cmap="magma",
                          shading="auto")
        plt.colorbar(m, ax=ax, fraction=.046)
        k = 8
        ax.quiver(X[::k, ::k], Y[::k, ::k],
                  b[:, 0].reshape(X.shape)[::k, ::k], b[:, 1].reshape(X.shape)[::k, ::k],
                  color="w", width=.004, scale=30)
        ax.scatter(*p.centers.T, s=14, c="#63b3ed", edgecolor="k", lw=.4, label="true")
        ax.scatter(*q.centers[badm].T, s=22, c="#fc8181", marker="X",
                   edgecolor="k", lw=.4, label="hallucinated")
        ax.set_title(f"$t$={tv}   mean $\\omega_t$={om.mean():.3f}")
        ax.set_aspect("equal")
    axes[0].legend(fontsize=6)
    fig.suptitle(r"Analytic synthetic velocity bias $v_q-v_p=\omega_t(x)[v_{bad}-v_p]$"
                 f"   (rho={rho})", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/figE_bias_field.png"); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["hist", "adapt", "time", "field"]
    for w in which:
        {"hist": fig_utility_hist, "adapt": fig_adaptation,
         "time": fig_timestep, "field": fig_bias_field}[w]()
        print("ok", w)
