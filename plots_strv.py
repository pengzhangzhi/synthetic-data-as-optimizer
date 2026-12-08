"""Required STRV figures."""
from __future__ import annotations
import glob, json, math, os, sys
from collections import defaultdict

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze import load
from analyze_strv import key, rho, agg_by_rho, verifier_stats
from datasets import build_data
from evaluate import heun_sample
from models import make_model

plt.rcParams.update({"figure.dpi": 130, "font.size": 8, "axes.grid": True,
                     "grid.alpha": .3, "savefig.bbox": "tight"})
C = plt.get_cmap("tab10")
ORDER = ["real_only", "real_cm_steps", "real_cm_batch", "real_pooled", "t3_real",
         "mix", "C2g", "STRV", "STRV_realreal", "STRV_normmatch",
         "oracle_clean", "synth_only"]


def _col(k):
    return C(ORDER.index(k) % 10) if k in ORDER else "0.5"


def _ls(k):
    return "--" if k.startswith("real") or k == "t3_real" else "-"


def fig_vs_rho(runs, out, metric, fname, ylabel, logy=False, hline=None):
    g = agg_by_rho(runs, metric)
    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    for k in [k for k in ORDER if k in g] + [k for k in sorted(g) if k not in ORDER]:
        xs = sorted(g[k])
        m = [np.mean(g[k][x]) for x in xs]
        s = [np.std(g[k][x]) for x in xs]
        ax.errorbar(xs, m, yerr=s, label=k, color=_col(k), ls=_ls(k),
                    marker="o", ms=3, lw=1.3)
    if hline is not None:
        ax.axhline(hline, color="k", lw=.8, ls=":", label="truth")
    ax.set_xlabel("synthetic corruption rate $\\rho$"); ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.legend(fontsize=5.5, ncol=2)
    fig.savefig(os.path.join(out, fname)); plt.close(fig)


def fig_risk_vs_flops(runs, out):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    rhos = sorted({rho(r) for r in runs})
    for i, x in enumerate(rhos[:3]):
        g = defaultdict(list)
        for r in runs:
            if rho(r) == x:
                g[key(r)].append((r["flops"], r["final"]["excess_risk"]))
        for k, v in g.items():
            f = np.mean([a for a, _ in v]); e = np.mean([b for _, b in v])
            s = np.std([b for _, b in v])
            ax[i].errorbar([f], [e], yerr=[s], marker="o", ms=5, color=_col(k), label=k)
            ax[i].annotate(k, (f, e), fontsize=5, xytext=(3, 3),
                           textcoords="offset points")
        ax[i].set_xscale("log"); ax[i].set_yscale("log")
        ax[i].set_xlabel("FLOPs"); ax[i].set_title(f"$\\rho$={x}", fontsize=8)
    ax[0].set_ylabel("excess risk")
    fig.savefig(os.path.join(out, "fig4_risk_vs_flops.png")); plt.close(fig)


def fig_acceptance(runs, out):
    """Acceptance rate through training, and vs minibatch corruption."""
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3), layout="constrained")
    g = defaultdict(list)
    for r in runs:
        e = r.get("extras") or {}
        if e.get("acc_trace"):
            g[(key(r), rho(r))].append(e["acc_trace"])
    for i, ((k, x), tr) in enumerate(sorted(g.items())):
        n = min(len(t) for t in tr)
        a = np.array([t[:n] for t in tr])
        xs = (np.arange(n) + 1) * (runs[0].get("extras", {}).get("acc_window") or 250)
        ax[0].plot(xs, a.mean(0), lw=1.2, color=C(i % 10), label=f"{k} $\\rho$={x}")
        ax[0].fill_between(xs, a.mean(0) - a.std(0), a.mean(0) + a.std(0),
                           color=C(i % 10), alpha=.15)
    ax[0].axhline(.5, color="k", ls=":", lw=.8)
    ax[0].set_xlabel("training step"); ax[0].set_ylabel("acceptance rate")
    ax[0].set_ylim(0, 1); ax[0].legend(fontsize=5, ncol=2)

    gb = defaultdict(lambda: np.zeros((11, 2)))
    for r in runs:
        e = r.get("extras") or {}
        if e.get("bad_bins"):
            gb[(key(r), rho(r))] += np.array(e["bad_bins"], dtype=float)
    for i, ((k, x), b) in enumerate(sorted(gb.items())):
        tot = b[:, 1]
        m = tot >= 50
        if not m.any():
            continue
        p = b[m, 0] / tot[m]
        se = np.sqrt(np.clip(p * (1 - p), 0, None) / tot[m])
        ax[1].errorbar(np.arange(11)[m] / 10, p, yerr=se, marker="o", ms=3, lw=1.1,
                       color=C(i % 10), label=f"{k} $\\rho$={x}")
    ax[1].axhline(.5, color="k", ls=":", lw=.8)
    ax[1].set_xlabel("corrupted fraction of the synthetic minibatch")
    ax[1].set_ylabel("P(accept)"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=5, ncol=2)
    fig.savefig(os.path.join(out, "fig7_8_acceptance.png")); plt.close(fig)


def fig_uval_upop(runs, out):
    g = defaultdict(list)
    for r in runs:
        for p in r.get("probes", []):
            g[(key(r), rho(r))].append((p["U_val"], p["U_pop"]))
    ks = sorted(g)
    if not ks:
        return
    n = len(ks); cols = min(4, n); rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.9 * rows),
                             squeeze=False, layout="constrained")
    for i, k in enumerate(ks):
        a = np.array(g[k]); ax = axes[i // cols][i % cols]
        acc = a[:, 0] > 0
        ax.scatter(a[acc, 0], a[acc, 1], s=4, alpha=.5, c="tab:green", label="accepted")
        ax.scatter(a[~acc, 0], a[~acc, 1], s=4, alpha=.5, c="tab:red", label="rejected")
        ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
        if a[:, 0].std() > 0 and a[:, 1].std() > 0:
            r_ = np.corrcoef(a[:, 0], a[:, 1])[0, 1]
            agree = ((a[:, 0] > 0) == (a[:, 1] > 0)).mean()
            ax.set_title(f"{k[0]} $\\rho$={k[1]}\nr={r_:.2f}, sign agree={100*agree:.0f}%",
                         fontsize=7)
        ax.set_xlabel("$U_{val}$"); ax.set_ylabel("$U_{pop}$")
        if i == 0:
            ax.legend(fontsize=5, markerscale=2)
    fig.savefig(os.path.join(out, "fig9_uval_vs_upop.png")); plt.close(fig)


def fig_samples(resdir, out, n=6000, rho_show=0.5):
    files = [f for f in sorted(glob.glob(os.path.join(resdir, "*_s0.pt")))
             if f"rho{rho_show}" in f]
    if not files:
        return
    cols = min(6, len(files)); rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.2 * rows),
                             squeeze=False, layout="constrained")
    fm = make_model(device="cpu")
    d = build_data(n_real_train=64, n_synth=10, n_test=10, rho=rho_show)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(n, 2, generator=g)
    for i, f in enumerate(files):
        ck = torch.load(f, map_location="cpu")
        x = heun_sample(fm, ck["theta"], n, 50, g, device="cpu", x0=x0)
        ax = axes[i // cols][i % cols]
        ax.scatter(*x.T, s=1, alpha=.25, c="tab:blue")
        ax.scatter(*d.real_gmm.centers.T, s=18, marker="+", c="k", lw=.8)
        ax.scatter(*d.halluc.T, s=18, marker="x", c="tab:red", lw=.8)
        ax.set_title(os.path.basename(f).split("__")[1], fontsize=6)
        ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(len(files), rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f"generated samples, $\\rho$={rho_show}  "
                 "(+ true modes, x hallucinated modes)", fontsize=8)
    fig.savefig(os.path.join(out, "fig2_samples.png")); plt.close(fig)


def fig_factor(resdir, out, factor, fname, xlabel, logx=False):
    runs = load(resdir)
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        g[key(r)][r["config"][factor]].append(r["final"])
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    for i, (k, byv) in enumerate(sorted(g.items())):
        xs = sorted(byv)
        for ax, q in zip(axs, ["excess_risk", "halluc_mass", "missing_mode_mass"]):
            m = [np.mean([f[q] for f in byv[x]]) for x in xs]
            s = [np.std([f[q] for f in byv[x]]) for x in xs]
            ax.errorbar(xs, m, yerr=s, label=k, color=_col(k), marker="o", ms=3, lw=1.2)
    for ax, q in zip(axs, ["excess_risk", "halluc_mass", "missing_mode_mass"]):
        ax.set_xlabel(xlabel); ax.set_ylabel(q)
        if logx:
            ax.set_xscale("log")
        if q == "excess_risk":
            ax.set_yscale("log")
    axs[0].legend(fontsize=5.5, ncol=2)
    fig.savefig(os.path.join(out, fname)); plt.close(fig)


if __name__ == "__main__":
    resdir, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    runs = load(resdir)
    fig_vs_rho(runs, out, "excess_risk", "fig3_risk_vs_rho.png", "excess risk", logy=True)
    fig_vs_rho(runs, out, "halluc_mass", "fig5_halluc_vs_rho.png",
               "hallucinated-mode mass", hline=0.0)
    fig_vs_rho(runs, out, "missing_mode_mass", "fig6_missing_vs_rho.png",
               "missing-mode mass", hline=0.375)
    fig_risk_vs_flops(runs, out)
    fig_acceptance(runs, out)
    fig_uval_upop(runs, out)
    fig_samples(resdir, out)
    for sub, fac, fn, xl, lg in [("results/strv_scarcity", "n_real_train",
                                  "fig10_vs_real_size.png", "real training samples", True),
                                 ("results/strv_synthbs", "synth_bs",
                                  "fig11_vs_synth_bs.png", "synthetic batch size", True)]:
        if os.path.isdir(sub):
            fig_factor(sub, out, fac, fn, xl, lg)
    print("figures ->", out)
