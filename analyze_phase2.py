"""Phase II: STRV vs every required control, plus verifier diagnostics."""
from __future__ import annotations
import json, math, os, sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from analyze import load

RES = "results/strv_stage1"
ORDER = ["real_only", "real_pooled", "real_cm_steps", "real_cm_batch", "real_bs256",
         "real_30k", "real_lr_linesearch", "t3_real", "pretrain_ft",
         "mix", "mix_lam0.25", "mix_lam0.5", "C2g",
         "STRV", "STRV_normmatch", "STRV_realreal", "oracle_clean", "synth_only"]


def key(r):
    return r["config"]["tag"].lstrip("_").split("__rho")[0]


def rho(r):
    return float(r["config"]["rho"])


def split(runs, ds=0):
    return [r for r in runs if r["config"]["data_seed"] == ds]


def table(runs, metric="excess_risk"):
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        g[key(r)][rho(r)].append(r["final"][metric])
    rhos = sorted({rho(r) for r in runs})
    ks = [k for k in ORDER if k in g] + [k for k in sorted(g) if k not in ORDER]
    o = [f"{'method':20s}" + "".join(f"{('rho=' + str(x)):>16s}" for x in rhos)]
    for k in ks:
        line = f"{k[:20]:20s}"
        for x in rhos:
            v = g[k].get(x)
            line += f"{np.mean(v):10.4f}+-{np.std(v):.3f}" if v else f"{'-':>16s}"
        o.append(line)
    return "\n".join(o)


def paired(runs, ref="real_only", metric="excess_risk"):
    g = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        g[rho(r)][key(r)][r["config"]["seed"]] = r["final"][metric]
    o = [f"paired vs {ref} (negative = better); t over shared seeds",
         f"{'rho':>5s} {'method':20s} {'mean':>9s} {'sd':>8s} {'t':>7s} {'wins':>6s}"]
    rows = []
    for x in sorted(g):
        base = g[x].get(ref, {})
        for k in sorted(g[x]):
            if k == ref:
                continue
            c = [s for s in sorted(base) if s in g[x][k]]
            if len(c) < 2:
                continue
            d = np.array([g[x][k][s] - base[s] for s in c])
            sd = d.std(ddof=1)
            t = d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else float("nan")
            rows.append((x, k, d.mean(), sd, t, int((d < 0).sum()), len(d)))
    for x, k, m, sd, t, w, n in sorted(rows, key=lambda r: (r[0], r[2])):
        o.append(f"{x:5.2f} {k[:20]:20s} {m:9.4f} {sd:8.4f} {t:7.2f} {w:3d}/{n}")
    return "\n".join(o)


def retention(runs, metric="excess_risk"):
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        g[key(r)][rho(r)].append(r["final"][metric])
    rhos = sorted({rho(r) for r in runs})
    o = ["Retention = (R_real_only - R_method) / (R_real_only - R_oracle_clean).",
         "Only meaningful where the oracle actually beats real-only (gap > 0).",
         f"{'rho':>5s} {'R_real':>9s} {'R_oracle':>9s} {'gap':>8s}" +
         "".join(f"{m[:12]:>13s}" for m in ("STRV", "STRV_normmatch",
                                            "STRV_realreal", "mix", "C2g"))]
    for x in rhos:
        if "real_only" not in g or x not in g["real_only"]:
            continue
        R = np.mean(g["real_only"][x])
        O = np.mean(g["oracle_clean"][x]) if x in g.get("oracle_clean", {}) else None
        if O is None:
            continue
        gap = R - O
        line = f"{x:5.2f} {R:9.4f} {O:9.4f} {gap:8.4f}"
        for m in ("STRV", "STRV_normmatch", "STRV_realreal", "mix", "C2g"):
            if x in g.get(m, {}) and gap > 1e-6:
                line += f"{(R - np.mean(g[m][x])) / gap:13.3f}"
            else:
                line += f"{'-':>13s}"
        o.append(line)
    return "\n".join(o)


def verifier(runs):
    g = defaultdict(list)
    for r in runs:
        for p in r.get("probes", []):
            g[(key(r), rho(r))].append(p)
    o = ["Verifier reliability.  U_val = L_C(theta_r') - L_C(theta_s') is what STRV",
         "sees; U_pop = R(theta_r') - R(theta_s') is the truth.  oracle_gain is the",
         "mean population utility a perfect verifier would capture; strv_gain is what",
         "STRV captured.",
         f"{'method':16s}{'rho':>5s}{'n':>6s}{'pear':>7s}{'spear':>7s}{'sign%':>7s}"
         f"{'acc%':>6s}{'FA%':>6s}{'FR%':>6s}{'Up|acc':>10s}{'Up|rej':>10s}"
         f"{'oracle':>10s}{'strv':>10s}{'bad|a':>7s}{'bad|r':>7s}{'|ds|/|dr|':>10s}"]
    stats = {}
    for (k, x), ps in sorted(g.items()):
        uv = np.array([p["U_val"] for p in ps]); up = np.array([p["U_pop"] for p in ps])
        if len(uv) < 5:
            continue
        acc = uv > 0; good = up > 0
        fb = np.array([p["frac_bad"] for p in ps], dtype=float)
        s = dict(n=len(uv),
                 pearson=float(np.corrcoef(uv, up)[0, 1]) if uv.std() and up.std() else np.nan,
                 spearman=float(spearmanr(uv, up).statistic),
                 sign=float((acc == good).mean()), acc=float(acc.mean()),
                 fa=float(acc.sum() and (acc & ~good).sum() / acc.sum()),
                 fr=float((~acc).sum() and (~acc & good).sum() / (~acc).sum()),
                 upa=float(up[acc].mean()) if acc.any() else np.nan,
                 upr=float(up[~acc].mean()) if (~acc).any() else np.nan,
                 oracle=float(np.maximum(up, 0).mean()),
                 strv=float(up[acc].sum() / len(up)),
                 ba=float(np.nanmean(fb[acc])) if acc.any() else np.nan,
                 br=float(np.nanmean(fb[~acc])) if (~acc).any() else np.nan,
                 dr=float(np.mean([p["dnorm_s"] / max(p["dnorm_r"], 1e-12) for p in ps])))
        stats[(k, x)] = s
        o.append(f"{k[:16]:16s}{x:5.2f}{s['n']:6d}{s['pearson']:7.3f}{s['spearman']:7.3f}"
                 f"{100*s['sign']:7.1f}{100*s['acc']:6.1f}{100*s['fa']:6.1f}"
                 f"{100*s['fr']:6.1f}{s['upa']:10.2e}{s['upr']:10.2e}"
                 f"{s['oracle']:10.2e}{s['strv']:10.2e}{s['ba']:7.3f}{s['br']:7.3f}"
                 f"{s['dr']:10.3f}")
    return "\n".join(o), stats


def acceptance(runs):
    g = defaultdict(lambda: defaultdict(list))
    bins = defaultdict(lambda: np.zeros((11, 2)))
    for r in runs:
        sc = r.get("selection_counts") or {}
        if "accept" not in sc:
            continue
        n = sc["accept"] + sc["reject"]
        g[key(r)][rho(r)].append(sc["accept"] / max(1, n))
        e = r.get("extras") or {}
        if e.get("bad_bins"):
            bins[(key(r), rho(r))] += np.array(e["bad_bins"], dtype=float)
    o = ["acceptance rate (fraction of steps the synthetic-assisted candidate won)"]
    for k in sorted(g):
        o.append(f"  {k:18s} " + "  ".join(f"rho={x}: {np.mean(v):.3f}+-{np.std(v):.3f}"
                                           for x, v in sorted(g[k].items())))
    o.append("\nP(accept | corrupted fraction of the synthetic minibatch), "
             "bins with >=200 trials")
    for k in sorted(bins):
        b = bins[k]
        row = [f"{i/10:.1f}:{b[i,0]/b[i,1]:.3f}" for i in range(11) if b[i, 1] >= 200]
        if row:
            o.append(f"  {k[0]:16s} rho={k[1]:<5}" + "  ".join(row))
    return "\n".join(o)


if __name__ == "__main__":
    runs = load(RES)
    main = split(runs, 0)
    print(f"# {len(runs)} runs ({len(main)} at data_seed 0)\n")
    for m in ("excess_risk", "halluc_mass", "swd", "mode_tv", "modes_recovered"):
        print(f"## {m}"); print(table(main, m)); print()
    print("## " + paired(main)); print()
    print("## " + retention(main)); print()
    print("## " + acceptance(main)); print()
    v, _ = verifier(main)
    print("## " + v); print()
    other = [r for r in runs if r["config"]["data_seed"] != 0]
    if other:
        print("## independent real-data draws (data_seed 1,2)")
        print(table(other, "excess_risk"))
