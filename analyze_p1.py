"""Phase-I analysis: is there any headroom for synthetic data at all?

Experiment 1  real-data scaling (is scarce real data the bottleneck?)
Experiment 2  does clean synthetic data help?
Experiment 3  does corrupted synthetic data hurt?
Verdict       R_clean_mix < R_real_only < R_corrupted_mix ?
"""
from __future__ import annotations
import math, os, sys
from collections import defaultdict

import numpy as np

from analyze import load

M = ["excess_risk", "swd", "mode_tv", "modes_recovered", "halluc_mass",
     "missing_mode_mass", "off_rate"]


def tagparts(r):
    t = r["config"]["tag"].lstrip("_")
    return t.split("__")


def mean_sd(v):
    return float(np.mean(v)), float(np.std(v))


def exp1(runs):
    """Real-data scaling, each n at its best control configuration."""
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        p = tagparts(r)
        if not p or not p[0].startswith("real"):
            continue
        if p[0] == "real_pooled128":
            n, cfg = 128, "pooled(64+64)"
        else:
            base = p[0].replace("real", "", 1)
            n = int(base.split("_")[0])
            cfg = base.split("_", 1)[1] if "_" in base else "bs64"
        g[n][cfg].append(r)
    out = ["Experiment 1: real-data scaling (3 seeds; 'best' = lowest excess risk",
           "among the three compute controls, which is the fair real-only reference)",
           f"{'n_real':>8s} {'config':14s} {'excess_risk':>17s} {'SWD':>8s} "
           f"{'modeTV':>8s} {'modes':>6s} {'Tflops':>8s}"]
    best = {}
    for n in sorted(g):
        rows = []
        for cfg, rs in sorted(g[n].items()):
            e = [x["final"]["excess_risk"] for x in rs]
            rows.append((np.mean(e), cfg, rs, np.std(e)))
        rows.sort()
        for i, (m, cfg, rs, sd) in enumerate(rows):
            mark = "*" if i == 0 else " "
            out.append(f"{n:8d} {mark}{cfg:13s} {m:10.4f}+-{sd:.4f} "
                       f"{np.mean([x['final']['swd'] for x in rs]):8.4f} "
                       f"{np.mean([x['final']['mode_tv'] for x in rs]):8.4f} "
                       f"{np.mean([x['final']['modes_recovered'] for x in rs]):6.1f} "
                       f"{np.mean([x['flops'] for x in rs])/1e12:8.3f}")
        best[n] = rows[0]
    out.append("\n* = the real-only reference used in Experiments 2-3.")
    return "\n".join(out), {n: (b[0], b[3]) for n, b in best.items()}


def transfer(runs, ref):
    """Experiments 2-3: mixing and oracle filtering vs the real-only reference."""
    g = defaultdict(list)
    for r in runs:
        p = tagparts(r)
        if len(p) < 2:
            continue
        meth = p[0]
        n = next((int(x[1:]) for x in p if x.startswith("n") and x[1:].isdigit()), None)
        rho = next((float(x[3:]) for x in p if x.startswith("rho")), None)
        g[(meth, n, rho)].append(r)
    return g


def table_rho(g, ref, metric="excess_risk", ns=(16, 32, 64, 128)):
    rhos = sorted({k[2] for k in g if k[2] is not None})
    meths = sorted({k[0] for k in g})
    out = []
    for n in ns:
        out.append(f"\n--- n_real = {n}   (real-only reference "
                   f"{ref.get(n, (float('nan'),))[0]:.4f})")
        out.append(f"{'method':22s}" + "".join(f"{('rho=' + str(x)):>16s}" for x in rhos))
        rows = []
        for m in meths:
            vals = {}
            for x in rhos:
                v = g.get((m, n, x)) or g.get((m, None, x))
                if v:
                    vals[x] = mean_sd([r["final"][metric] for r in v])
            if vals:
                rows.append((np.mean([v[0] for v in vals.values()]), m, vals))
        for _, m, vals in sorted(rows):
            line = f"{m[:22]:22s}"
            for x in rhos:
                line += (f"{vals[x][0]:10.4f}+-{vals[x][1]:.3f}" if x in vals
                         else f"{'-':>16s}")
            out.append(line)
    return "\n".join(out)


def verdict(g, ref, ns=(16, 32, 64, 128)):
    """The Phase-I question: clean mix < real-only < corrupted mix?"""
    out = ["", "=" * 78,
           "PHASE-I VERDICT   is  R_clean_mix < R_real_only < R_corrupted_mix ?",
           "(best lambda per cell, chosen on these same runs -- i.e. generous to mixing)",
           "=" * 78,
           f"{'n':>5s} {'real_only':>12s} {'clean mix':>12s} {'corrupt mix':>12s} "
           f"{'oracle mix':>12s} {'H2 clean>real':>14s} {'H3 corrupt<real':>16s}"]
    rows = []
    for n in ns:
        if n not in ref:
            continue
        R = ref[n][0]
        def best(meth, rho):
            vs = [v for k, v in g.items()
                  if k[0].startswith(meth) and k[1] == n and k[2] == rho]
            if not vs:
                return None
            return min(np.mean([r["final"]["excess_risk"] for r in v]) for v in vs)
        clean = best("mix_lam", 0.0)
        corr = best("mix_lam", 0.5)
        orac = best("oracle_lam", 0.5)
        h2 = (clean is not None and clean < R)
        h3 = (corr is not None and corr > R)
        rows.append(dict(n=n, R=R, clean=clean, corr=corr, orac=orac, h2=h2, h3=h3))
        f = lambda v: f"{v:12.4f}" if v is not None else f"{'-':>12s}"
        out.append(f"{n:5d} {R:12.4f} {f(clean)} {f(corr)} {f(orac)} "
                   f"{('YES' if h2 else 'no'):>14s} {('YES' if h3 else 'no'):>16s}")
    out.append("")
    out.append("Headroom for any update-verification method is bounded by the oracle:")
    out.append(f"{'n':>5s} {'real_only':>12s} {'oracle mix':>12s} {'gain':>10s} {'gain %':>9s}")
    for r in rows:
        if r["orac"] is None:
            continue
        gain = r["R"] - r["orac"]
        out.append(f"{r['n']:5d} {r['R']:12.4f} {r['orac']:12.4f} {gain:10.4f} "
                   f"{100*gain/r['R']:8.1f}%")
    return "\n".join(out), rows


if __name__ == "__main__":
    sc = load("results/p1_scaling")
    tr = load("results/p1_transfer")
    print(f"# {len(sc)} scaling runs, {len(tr)} transfer runs\n")
    t1, ref = exp1(sc)
    print(t1)
    # the real-only reference per n also exists inside the transfer sweep
    g = transfer(tr, ref)
    for k in list(g):
        if k[0] == "real_only" and k[1] in ref:
            pass
    print("\n\nExperiments 2-3: excess risk by corruption rate")
    print(table_rho(g, ref, "excess_risk"))
    print("\n\nhallucinated-mode mass")
    print(table_rho(g, ref, "halluc_mass"))
    v, rows = verdict(g, ref)
    print(v)
