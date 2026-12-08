"""All required figures."""
from __future__ import annotations
import glob, json, math, os, sys
from collections import defaultdict
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze import agg, load, family
from datasets import build_data
from evaluate import heun_sample
from models import make_model

plt.rcParams.update({"figure.dpi": 130, "font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.bbox": "tight"})
C = plt.get_cmap("tab20")


def _order(a: Dict) -> List[str]:
    return [k for k, _ in sorted(a.items(), key=lambda kv: kv[1]["excess_risk"])]


def fig_distributions(out, coverage=5, mean_shift=0.0, var_scale=1.0):
    d = build_data(n_synth=20000, n_test=20000, coverage=coverage,
                   mean_shift=mean_shift, var_scale=var_scale)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    ax[0].scatter(*d.test[:20000].T, s=1, alpha=.2, c="k"); ax[0].set_title("real (population)")
    ax[1].scatter(*d.real_train.T, s=6, c=d.real_train_mode, cmap="tab10")
    ax[1].set_title(f"real train (n={len(d.real_train)}, stratified)")
    ax[2].scatter(*d.synth_train[:20000].T, s=1, alpha=.2, c="tab:red")
    ax[2].set_title(f"synthetic (coverage={coverage})")
    for a in ax:
        a.set_xlim(-6, 6); a.set_ylim(-6, 6); a.set_aspect("equal")
    fig.savefig(os.path.join(out, "fig1_distributions.png")); plt.close(fig)


def fig_samples(resdir, out, keys=None, n=6000):
    files = sorted(glob.glob(os.path.join(resdir, "*.pt")))
    if keys:
        files = [f for f in files if any(k == os.path.basename(f)[:-3].rsplit("_s", 1)[0]
                                         for k in keys)]
    files = [f for f in files if f.endswith("_s0.pt")] or files
    if not files:
        return
    k = len(files)
    cols = min(6, k); rows = math.ceil(k / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.1 * rows), squeeze=False)
    dev = "cpu"
    fm = make_model(device=dev)
    data = build_data(n_synth=10, n_test=20000, device=dev)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(n, 2, generator=g)
    for i, f in enumerate(files):
        ck = torch.load(f, map_location=dev)
        x = heun_sample(fm, ck["theta"], n, 50, g, device=dev, x0=x0)
        a = axes[i // cols][i % cols]
        a.scatter(*x.T.numpy(), s=1, alpha=.25)
        a.scatter(*data.real_gmm.centers.T.numpy(), s=18, marker="x", c="r")
        a.set_title(os.path.basename(f)[:-3], fontsize=6)
        a.set_xlim(-6, 6); a.set_ylim(-6, 6); a.set_xticks([]); a.set_yticks([])
        a.set_aspect("equal")
    for j in range(k, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.savefig(os.path.join(out, "fig2_samples.png")); plt.close(fig)


def _curves(runs, xkey, ykey):
    g = defaultdict(list)
    for r in runs:
        key = r["config"]["method"] + r["config"]["tag"]
        h = [(x[xkey], x[ykey]) for x in r["history"] if ykey in x]
        g[key].append(h)
    out = {}
    for k, hs in g.items():
        m = min(len(h) for h in hs)
        xs = np.mean([[p[0] for p in h[:m]] for h in hs], 0)
        ys = np.array([[p[1] for p in h[:m]] for h in hs])
        out[k] = (xs, ys.mean(0), ys.std(0))
    return out


def fig_curves(resdir, out, keys=None, logy=True):
    runs = load(resdir)
    a = agg(runs)
    order = [k for k in _order(a) if (keys is None or k in keys)]
    for xkey, fname, xlabel in [("step", "fig3_risk_vs_steps", "outer step"),
                                ("wall", "fig4_risk_vs_wall", "wall-clock (s)"),
                                ("flops", "fig5_risk_vs_flops", "training FLOPs"),
                                ("real_exposure", "fig5b_risk_vs_real_exposure",
                                 "real sample-evaluations")]:
        fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained")
        for ykey, ax in zip(["excess_risk", "missing_mode_mass"], axs):
            c = _curves(runs, xkey, ykey)
            for i, k in enumerate(order):
                if k not in c:
                    continue
                xs, m, s = c[k]
                ax.plot(xs, m, label=k, color=C(i % 20), lw=1)
                ax.fill_between(xs, m - s, m + s, color=C(i % 20), alpha=.15)
            ax.set_xlabel(xlabel); ax.set_ylabel(ykey)
            if logy and ykey == "excess_risk":
                ax.set_yscale("log")
            if xkey in ("flops", "real_exposure"):
                ax.set_xscale("log")
            if ykey == "missing_mode_mass":
                ax.axhline(3 / 8, color="k", ls=":", lw=1)
        axs[1].legend(fontsize=5, ncol=2, loc="lower right")
        fig.savefig(os.path.join(out, fname + ".png")); plt.close(fig)


def fig_modes(resdir, out, keys=None):
    runs = load(resdir)
    g = defaultdict(list)
    for r in runs:
        g[r["config"]["method"] + r["config"]["tag"]].append(r["final"]["mode_probs"])
    ks = [k for k in sorted(g) if keys is None or k in keys]
    if not ks:
        return
    P = np.array([np.mean(g[k], 0) for k in ks])
    missing = runs[0]["missing"]
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * len(ks), 3.0))
    w = 0.1
    for m in range(8):
        ax.bar(np.arange(len(ks)) + (m - 3.5) * w, P[:, m], w,
               color=("tab:red" if m in missing else "tab:blue"), alpha=.85)
    ax.axhline(1 / 8, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, rotation=90, fontsize=6)
    ax.set_ylabel("mode probability")
    ax.set_title("per-mode probability (red = absent from synthetic data; dashed = 1/8)")
    fig.savefig(os.path.join(out, "fig6_mode_probs.png")); plt.close(fig)


def fig_missing_over_training(resdir, out, keys=None):
    runs = load(resdir)
    c = _curves(runs, "step", "missing_mode_mass")
    a = agg(runs)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, k in enumerate([k for k in _order(a) if keys is None or k in keys]):
        if k not in c:
            continue
        xs, m, s = c[k]
        ax.plot(xs, m, label=k, color=C(i % 20), lw=1)
    ax.axhline(3 / 8, color="k", ls=":", lw=1)
    ax.set_xlabel("step"); ax.set_ylabel("missing-mode mass")
    ax.legend(fontsize=5, ncol=2)
    fig.savefig(os.path.join(out, "fig7_missing_mode_over_training.png")); plt.close(fig)


DIAG = ["cos_real_pop", "cos_synth_pop", "cos_real_synth", "synth_pop_bias_rel",
        "real_mb_var", "real_noise_var", "synth_mb_var", "finite_data_err_rel",
        "cos_hvp_pop_synth", "hvp_rel_err_synth", "cos_fd_hvp_pop", "cos_fdreal_hvp_pop",
        "cos_delta_descent", "gpop_norm"]


def fig_diagnostics(resdir, out, keys=None):
    runs = load(resdir)
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        k = r["config"]["method"] + r["config"]["tag"]
        for d in r["diagnostics"]:
            for q in DIAG:
                if q in d:
                    g[k][q].append((d["step"], d[q]))
    ks = [k for k in sorted(g) if keys is None or k in keys]
    if not ks:
        return
    n = len(DIAG)
    cols = 4; rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.5 * rows),
                             squeeze=False, layout="constrained")
    for j, q in enumerate(DIAG):
        ax = axes[j // cols][j % cols]
        for i, k in enumerate(ks):
            pts = defaultdict(list)
            for s, v in g[k][q]:
                pts[s].append(v)
            xs = sorted(pts)
            ax.plot(xs, [np.mean(pts[s]) for s in xs], label=k, color=C(i % 20), lw=1,
                    marker="o", ms=2)
        ax.set_title(q, fontsize=7); ax.set_xlabel("step")
        if q in ("real_mb_var", "synth_mb_var", "real_noise_var", "gpop_norm",
                 "hvp_rel_err_synth", "finite_data_err_rel"):
            ax.set_yscale("log")
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    axes[0][0].legend(fontsize=5)
    fig.savefig(os.path.join(out, "fig8_diagnostics.png")); plt.close(fig)


def fig_factor(resdir, out, factor, fname, xlabel, logx=False):
    runs = load(resdir)
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        k = family(r["config"]["method"] + r["config"]["tag"], dict(
            method=r["config"]["method"], hp=r["config"]["hp"],
            pool_val=r["config"]["pool_val"], real_bs=r["config"]["real_bs"],
            steps=r["config"]["steps"]))
        parts = [q for q in r["config"]["tag"].split("__") if q]
        k = parts[0] if len(parts) > 1 else (parts[0] if parts else k)
        g[k][r["config"][factor]].append(r["final"])
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    for i, (k, byv) in enumerate(sorted(g.items())):
        xs = sorted(byv)
        for ax, q in zip(axs, ["excess_risk", "swd", "missing_mode_mass"]):
            m = [np.mean([f[q] for f in byv[x]]) for x in xs]
            s = [np.std([f[q] for f in byv[x]]) for x in xs]
            ax.errorbar(xs, m, yerr=s, label=k, color=C(i % 20), marker="o", ms=3, lw=1)
    for ax, q in zip(axs, ["excess_risk", "swd", "missing_mode_mass"]):
        ax.set_xlabel(xlabel); ax.set_ylabel(q)
        if logx:
            ax.set_xscale("log")
        if q == "excess_risk":
            ax.set_yscale("log")
    axs[0].legend(fontsize=5, ncol=2)
    fig.savefig(os.path.join(out, fname + ".png")); plt.close(fig)


def fig_selection(resdir, out):
    runs = load(resdir)
    rows = []
    for r in runs:
        if not r.get("selection_counts"):
            continue
        k = r["config"]["method"] + r["config"]["tag"]
        hist = [h for h in r["history"] if "sel" in h]
        cands = r["config"]["hp"].get("cands")
        rows.append((k, r["config"]["seed"], hist, cands, r["selection_counts"]))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    labs = sorted({k for k, *_ in rows})
    for i, k in enumerate(labs):
        rs = [r for r in rows if r[0] == k]
        tot = defaultdict(float)
        for _, _, _, _, sc in rs:
            n = sum(sc.values())
            for kk, vv in sc.items():
                tot[kk] += vv / n / len(rs)
        xs = sorted(tot)
        axes[0].bar(np.arange(len(xs)) + i * 0.12, [tot[x] for x in xs], 0.12,
                    label=k, color=C(i % 20))
        axes[0].set_xticks(range(len(xs))); axes[0].set_xticklabels(xs, rotation=45,
                                                                   fontsize=6)
        _, _, hist, cands, _ = rs[0]
        if cands and hist:
            st = [h["step"] for h in hist]
            sel = [h["sel"] for h in hist]
            axes[1].plot(st, sel, ".", ms=2, label=k, color=C(i % 20))
            axes[1].set_yticks(range(len(cands))); axes[1].set_yticklabels(cands, fontsize=6)
    axes[0].set_ylabel("selection frequency"); axes[0].legend(fontsize=5)
    axes[1].set_xlabel("step"); axes[1].set_title("selected candidate over training")
    fig.savefig(os.path.join(out, "fig11_selection.png")); plt.close(fig)


FACTORS = [("stage3_n_real_train", "n_real_train", "fig10_vs_real_size", "real train size", True),
           ("stage3_coverage", "coverage", "fig9_vs_coverage", "synthetic modes covered", False),
           ("stage3_mean_shift", "mean_shift", "fig12_vs_mean_shift", "synthetic mean shift", False),
           ("stage3_var_scale", "var_scale", "fig13_vs_var_scale", "synthetic variance scale", True),
           ("stage3_weight_skew", "weight_skew", "fig14_vs_weight_skew", "synthetic weight skew", False),
           ("stage3_synth_bs", "synth_bs", "fig15_vs_synth_bs", "synthetic batch size", True),
           ("stage3_n_real_val", "n_real_val", "fig16_vs_val_size", "optimization-validation size", True)]


def fig_all_factors(root, out):
    for sub, factor, fname, xlabel, logx in FACTORS:
        d = os.path.join(root, sub)
        if os.path.isdir(d):
            fig_factor(d, out, factor, fname, xlabel, logx)
            print("  ", fname)


if __name__ == "__main__":
    resdir, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    which = sys.argv[3:] or ["dist", "samples", "curves", "modes", "missing", "diag", "sel", "factors"]
    if "dist" in which: fig_distributions(out)
    if "samples" in which: fig_samples(resdir, out)
    if "curves" in which: fig_curves(resdir, out)
    if "modes" in which: fig_modes(resdir, out)
    if "missing" in which: fig_missing_over_training(resdir, out)
    if "diag" in which: fig_diagnostics(resdir, out)
    if "sel" in which: fig_selection(resdir, out)
    if "factors" in which: fig_all_factors("results", out)
    print("figures ->", out)
