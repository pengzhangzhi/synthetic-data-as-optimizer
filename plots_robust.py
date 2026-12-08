"""The 11 required figures for REPORT_ROBUST_SYNTHETIC.md."""
from __future__ import annotations
import glob, math, os, sys
from collections import defaultdict

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze import load
from analyze_p1 import tagparts
from datasets import build_data
from evaluate import heun_sample
from models import make_model

plt.rcParams.update({"figure.dpi": 130, "font.size": 8, "axes.grid": True,
                     "grid.alpha": .3, "savefig.bbox": "tight"})
OUT = "results/figs_robust"
C = plt.get_cmap("tab10")


def _parse(r):
    p = tagparts(r)
    n = next((int(x[1:]) for x in p if x.startswith("n") and x[1:].isdigit()), None)
    rho = next((float(x[3:]) for x in p if x.startswith("rho")), None)
    return p[0], n, rho


# ---------------------------------------------------------------- fig 1 --- #
def fig1_scaling():
    runs = load("results/p1_scaling")
    g = defaultdict(list)
    for r in runs:
        t = tagparts(r)[0]
        if t == "real_pooled128":
            continue
        base = t.replace("real", "", 1)
        n = int(base.split("_")[0])
        cfg = base.split("_", 1)[1] if "_" in base else "bs64"
        g[cfg].append((n, r["final"]["excess_risk"]))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    best = defaultdict(list)
    for i, (cfg, v) in enumerate(sorted(g.items())):
        d = defaultdict(list)
        for n, e in v:
            d[n].append(e)
        xs = sorted(d)
        ax[0].errorbar(xs, [np.mean(d[x]) for x in xs], yerr=[np.std(d[x]) for x in xs],
                       marker="o", ms=3, lw=1.1, color=C(i % 10), label=cfg)
        for x in xs:
            best[x].append(np.mean(d[x]))
    xs = sorted(best)
    ax[1].plot(xs, [min(best[x]) for x in xs], "ko-", ms=4, lw=1.4,
               label="best control per size")
    for a in ax:
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("real training samples"); a.set_ylabel("excess risk")
        a.legend(fontsize=6)
    ax[0].set_title("compute controls", fontsize=8)
    ax[1].set_title("real-only reference (per-size minimum)", fontsize=8)
    fig.savefig(f"{OUT}/fig1_real_scaling.png"); plt.close(fig)


# ---------------------------------------------------------------- fig 2 --- #
def fig2_distributions():
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), layout="constrained")
    for i, rho in enumerate([None, 0.0, 0.25, 0.5]):
        d = build_data(n_real_train=64, n_real_val=64, n_synth=20000, n_test=20000,
                       rho=0.0 if rho is None else rho)
        if rho is None:
            ax[i].scatter(*d.test[:20000].T, s=1, alpha=.2, c="k")
            ax[i].scatter(*d.real_train.T, s=14, c="tab:orange", marker="o",
                          edgecolors="k", linewidths=.3, label="64 real train")
            ax[i].legend(fontsize=6); ax[i].set_title("real population + scarce sample",
                                                      fontsize=8)
        else:
            x, bad = d.synth_train[:20000], d.synth_train_bad[:20000]
            ax[i].scatter(*x[~bad].T, s=1, alpha=.2, c="tab:blue", label="good")
            if bad.any():
                ax[i].scatter(*x[bad].T, s=1, alpha=.2, c="tab:red", label="hallucinated")
            ax[i].legend(fontsize=6, markerscale=5)
            ax[i].set_title(f"synthetic $\\rho$={rho}", fontsize=8)
        ax[i].set_xlim(-6, 6); ax[i].set_ylim(-6, 6); ax[i].set_aspect("equal")
    fig.savefig(f"{OUT}/fig2_distributions.png"); plt.close(fig)


# ------------------------------------------------------------ figs 3,4,6 -- #
def _transfer():
    runs = load("results/p1_transfer")
    g = defaultdict(list)
    for r in runs:
        g[_parse(r)].append(r)
    return g


def fig3_6_vs_rho(g, n=64):
    for metric, fname, ylab, hl in [("excess_risk", "fig3_risk_vs_rho.png",
                                     "excess risk", None),
                                    ("halluc_mass", "fig6_halluc_vs_rho.png",
                                     "hallucinated-mode mass", 0.0104)]:
        fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
        meths = sorted({k[0] for k in g})
        for i, m in enumerate(meths):
            pts = sorted((k[2], np.mean([r["final"][metric] for r in v]),
                          np.std([r["final"][metric] for r in v]))
                         for k, v in g.items() if k[0] == m and k[1] in (n, None))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ax.errorbar(xs, [p[1] for p in pts], yerr=[p[2] for p in pts],
                        marker="o", ms=3, lw=1.1, color=C(i % 10), label=m)
        if hl is not None:
            ax.axhline(hl, color="k", ls=":", lw=.8, label="real-data floor")
        ax.set_xlabel("corruption rate $\\rho$"); ax.set_ylabel(ylab)
        if metric == "excess_risk":
            ax.set_yscale("log")
        ax.set_title(f"n_real = {n}", fontsize=8); ax.legend(fontsize=5.5, ncol=2)
        fig.savefig(f"{OUT}/{fname}"); plt.close(fig)


def fig4_vs_lambda(g, n=64):
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    for i, rho in enumerate([0.0, 0.25, 0.5]):
        pts = []
        for k, v in g.items():
            if not k[0].startswith("mix_lam") or k[1] != n or k[2] != rho:
                continue
            pts.append((float(k[0].replace("mix_lam", "")),
                        np.mean([r["final"]["excess_risk"] for r in v]),
                        np.std([r["final"]["excess_risk"] for r in v])))
        pts.sort()
        ref = [np.mean([r["final"]["excess_risk"] for r in v])
               for k, v in g.items() if k[0] == "real_only" and k[1] == n]
        # lambda = 0 is exactly real-only
        xs = [0.0] + [p[0] for p in pts]
        ys = [np.mean(ref)] + [p[1] for p in pts]
        es = [0] + [p[2] for p in pts]
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=4, lw=1.3, color=C(i),
                    label=f"$\\rho$={rho}")
    ax.axhline(np.mean(ref), color="k", ls="--", lw=.9, label="real-only")
    ax.set_xlabel("synthetic mixing weight $\\lambda$")
    ax.set_ylabel("excess risk"); ax.set_yscale("log")
    ax.set_title(f"n_real = {n}", fontsize=8); ax.legend(fontsize=6)
    fig.savefig(f"{OUT}/fig4_risk_vs_lambda.png"); plt.close(fig)


# ---------------------------------------------------------------- fig 7 --- #
def fig7_missing_vs_coverage():
    if not os.path.isdir("results/p1_bias"):
        return
    runs = load("results/p1_bias")
    g = defaultdict(list)
    for r in runs:
        p = tagparts(r)
        if len(p) < 3 or not p[1].startswith("cov"):
            continue
        g[(p[0], float(p[2][3:]))].append((r["config"]["coverage"], r["final"]))
    # include the coverage-8 ("clean") cells as the right-hand end point
    for r in runs:
        p = tagparts(r)
        if len(p) >= 3 and p[1] == "clean":
            g[(p[0], float(p[2][3:]))].append((8, r["final"]))
    if not g:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    for i, (k, v) in enumerate(sorted(g.items())):
        d = defaultdict(list)
        for cov, f in v:
            d[cov].append(f)
        xs = sorted(d)
        for a, q in zip(ax, ["missing_mode_mass", "excess_risk"]):
            a.errorbar(xs, [np.mean([f[q] for f in d[x]]) for x in xs],
                       yerr=[np.std([f[q] for f in d[x]]) for x in xs],
                       marker="o", ms=3, lw=1.1, color=C(i % 10),
                       label=f"{k[0]} $\\rho$={k[1]}")
    ax[0].set_ylabel("missing-mode mass"); ax[1].set_ylabel("excess risk")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("true modes covered by good synthetic"); a.legend(fontsize=5.5)
    fig.savefig(f"{OUT}/fig7_missing_vs_coverage.png"); plt.close(fig)


# ---------------------------------------------------------------- fig 8 --- #
def fig8_vs_compute(resdir="results/strv_stage1", rho=0.5):
    if not os.path.isdir(resdir):
        return
    runs = [r for r in load(resdir) if abs(r["config"]["rho"] - rho) < 1e-9]
    if not runs:
        return
    g = defaultdict(list)
    for r in runs:
        g[tagparts(r)[0]].append(r)
    fig, ax = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    for i, (k, v) in enumerate(sorted(g.items())):
        f = np.mean([x["flops"] for x in v])
        e = np.mean([x["final"]["excess_risk"] for x in v])
        s = np.std([x["final"]["excess_risk"] for x in v])
        ax.errorbar([f], [e], yerr=[s], marker="o", ms=5, color=C(i % 10))
        ax.annotate(k, (f, e), fontsize=5.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("total training FLOPs"); ax.set_ylabel("excess risk")
    ax.set_title(f"n_real=64, $\\rho$={rho}", fontsize=8)
    fig.savefig(f"{OUT}/fig8_risk_vs_compute.png"); plt.close(fig)


# ------------------------------------------------------------- figs 9-11 -- #
def figs_strv(resdir="results/strv_stage1"):
    if not os.path.isdir(resdir):
        return
    runs = load(resdir)
    # fig 9: acceptance rate vs corruption rate
    g = defaultdict(list)
    for r in runs:
        sc = r.get("selection_counts") or {}
        if "accept" in sc:
            n = sc["accept"] + sc["reject"]
            g[tagparts(r)[0]].append((r["config"]["rho"], sc["accept"] / max(1, n)))
    if g:
        fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
        for i, (k, v) in enumerate(sorted(g.items())):
            d = defaultdict(list)
            for rho, a in v:
                d[rho].append(a)
            xs = sorted(d)
            ax.errorbar(xs, [np.mean(d[x]) for x in xs], yerr=[np.std(d[x]) for x in xs],
                        marker="o", ms=4, lw=1.2, color=C(i % 10), label=k)
        ax.axhline(.5, color="k", ls=":", lw=.8, label="coin flip")
        ax.set_xlabel("corruption rate $\\rho$"); ax.set_ylabel("acceptance rate")
        ax.set_ylim(0, 1); ax.legend(fontsize=6)
        fig.savefig(f"{OUT}/fig9_acceptance_vs_rho.png"); plt.close(fig)

    # fig 10: verification utility vs population utility
    gp = defaultdict(list)
    for r in runs:
        for p in r.get("probes", []):
            gp[(tagparts(r)[0], r["config"]["rho"])].append((p["U_val"], p["U_pop"]))
    ks = sorted(gp)
    if ks:
        cols = min(4, len(ks)); rows = math.ceil(len(ks) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.9 * rows),
                                 squeeze=False, layout="constrained")
        for i, k in enumerate(ks):
            a = np.array(gp[k]); ax = axes[i // cols][i % cols]
            acc = a[:, 0] > 0
            ax.scatter(a[acc, 0], a[acc, 1], s=4, alpha=.5, c="tab:green")
            ax.scatter(a[~acc, 0], a[~acc, 1], s=4, alpha=.5, c="tab:red")
            ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
            if a[:, 0].std() > 0 and a[:, 1].std() > 0:
                rr = np.corrcoef(a[:, 0], a[:, 1])[0, 1]
                ag = ((a[:, 0] > 0) == (a[:, 1] > 0)).mean()
                ax.set_title(f"{k[0]} $\\rho$={k[1]}\nr={rr:.2f} sign={100*ag:.0f}%",
                             fontsize=7)
            ax.set_xlabel("$U_{val}$"); ax.set_ylabel("$U_{pop}$")
        for j in range(len(ks), rows * cols):
            axes[j // cols][j % cols].axis("off")
        fig.savefig(f"{OUT}/fig10_uval_vs_upop.png"); plt.close(fig)

    # fig 11: positive-transfer retention vs corruption
    byk = defaultdict(lambda: defaultdict(list))
    for r in runs:
        byk[tagparts(r)[0]][r["config"]["rho"]].append(r["final"]["excess_risk"])
    if "real_only" in byk and "oracle_clean" in byk:
        fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
        rhos = sorted(byk["real_only"])
        for i, k in enumerate(sorted(byk)):
            if k in ("real_only", "oracle_clean", "synth_only"):
                continue
            xs, ys = [], []
            for x in rhos:
                if x not in byk[k]:
                    continue
                R = np.mean(byk["real_only"][x]); O = np.mean(byk["oracle_clean"][x])
                if R - O <= 1e-6:
                    continue
                xs.append(x); ys.append((R - np.mean(byk[k][x])) / (R - O))
            if xs:
                ax.plot(xs, ys, marker="o", ms=4, lw=1.2, color=C(i % 10), label=k)
        ax.axhline(0, color="k", lw=.8); ax.axhline(1, color="k", ls=":", lw=.8)
        ax.set_xlabel("corruption rate $\\rho$")
        ax.set_ylabel("retention $(R_{real}-R_{ours})/(R_{real}-R_{oracle})$")
        ax.legend(fontsize=5.5, ncol=2)
        fig.savefig(f"{OUT}/fig11_retention.png"); plt.close(fig)


# ---------------------------------------------------------------- fig 5 --- #
def fig5_samples(resdir="results/p1_transfer", n=6000, rho=0.5, nreal=64):
    files = [f for f in sorted(glob.glob(os.path.join(resdir, "*_s0.pt")))
             if f"rho{rho}" in f and (f"n{nreal}__" in f or "synth_only" in f)]
    if not files:
        return
    cols = min(5, len(files)); rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.3 * rows),
                             squeeze=False, layout="constrained")
    fm = make_model(device="cpu")
    d = build_data(n_real_train=64, n_real_val=64, n_synth=10, n_test=10, rho=rho)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(n, 2, generator=g)
    for i, f in enumerate(files):
        ck = torch.load(f, map_location="cpu")
        x = heun_sample(fm, ck["theta"], n, 50, g, device="cpu", x0=x0)
        ax = axes[i // cols][i % cols]
        ax.scatter(*x.T, s=1, alpha=.25, c="tab:blue")
        ax.scatter(*d.real_gmm.centers.T, s=20, marker="+", c="k", lw=.9)
        ax.scatter(*d.halluc.T, s=20, marker="x", c="tab:red", lw=.9)
        ax.set_title(os.path.basename(f)[:-6].split("__", 1)[1][:28], fontsize=5.5)
        ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(len(files), rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f"generated samples, n_real={nreal}, $\\rho$={rho} "
                 "(+ true modes, x hallucinated)", fontsize=8)
    fig.savefig(f"{OUT}/fig5_samples.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["all"]
    A = "all" in which
    if A or "1" in which: fig1_scaling(); print(" fig1")
    if A or "2" in which: fig2_distributions(); print(" fig2")
    if A or "34" in which:
        g = _transfer(); fig3_6_vs_rho(g); fig4_vs_lambda(g); print(" fig3 fig4 fig6")
    if A or "5" in which: fig5_samples(); print(" fig5")
    if A or "7" in which: fig7_missing_vs_coverage(); print(" fig7")
    if A or "8" in which: fig8_vs_compute(); print(" fig8")
    if A or "9" in which: figs_strv(); print(" fig9 fig10 fig11")
    print("figures ->", OUT)
