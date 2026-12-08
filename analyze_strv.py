"""STRV aggregation: main tables, verifier reliability, acceptance behaviour."""
from __future__ import annotations
import glob, json, math, os, sys
from collections import defaultdict
from typing import Dict, List

import numpy as np

from analyze import load


def key(r) -> str:
    t = r["config"]["tag"]
    return t.split("__rho")[0].lstrip("_") or r["config"]["method"]


def rho(r) -> float:
    return float(r["config"]["rho"])


def agg_by_rho(runs, metric="excess_risk"):
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        g[key(r)][rho(r)].append(r["final"][metric])
    return g


def table(runs, metric="excess_risk", order=None):
    g = agg_by_rho(runs, metric)
    rhos = sorted({rho(r) for r in runs})
    ks = order or sorted(g, key=lambda k: np.mean([np.mean(v) for v in g[k].values()]))
    w = max(len(k) for k in ks) + 1
    out = [f"{'method':{w}s}" + "".join(f"{('rho=' + str(x)):>16s}" for x in rhos)]
    for k in ks:
        row = f"{k:{w}s}"
        for x in rhos:
            v = g[k].get(x)
            row += f"{np.mean(v):10.4f}+-{np.std(v):.3f}" if v else f"{'-':>16s}"
        out.append(row)
    return "\n".join(out)


def paired(runs, ref="real_only", metric="excess_risk"):
    """Paired per-seed differences vs a reference method, within each rho."""
    g = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        g[rho(r)][key(r)][r["config"]["seed"]] = r["final"][metric]
    out = []
    for x in sorted(g):
        base = g[x].get(ref, {})
        seeds = sorted(base)
        if not seeds:
            continue
        for k in sorted(g[x]):
            if k == ref:
                continue
            common = [s for s in seeds if s in g[x][k]]
            if len(common) < 2:
                continue
            d = np.array([g[x][k][s] - base[s] for s in common])
            sd = d.std(ddof=1)
            t = d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else float("nan")
            out.append(dict(rho=x, method=k, n=len(d), mean=d.mean(), sd=sd, t=t,
                            wins=int((d < 0).sum())))
    return out


def fmt_paired(rows, ref="real_only"):
    o = [f"paired difference vs {ref} (negative = better), per corruption rate",
         f"{'rho':>5s} {'method':24s} {'mean':>9s} {'sd':>8s} {'t':>7s} {'wins':>6s}"]
    for r in sorted(rows, key=lambda r: (r["rho"], r["mean"])):
        o.append(f"{r['rho']:5.2f} {r['method'][:24]:24s} {r['mean']:9.4f} "
                 f"{r['sd']:8.4f} {r['t']:7.2f} {r['wins']:3d}/{r['n']}")
    return "\n".join(o)


# ----------------------------------------------------------- verifier ----- #
def verifier_stats(runs) -> Dict:
    """Does validation utility predict population utility?"""
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for p in r.get("probes", []):
            g[key(r)][rho(r)].append(p)
    out = {}
    for k, byr in g.items():
        for x, ps in byr.items():
            uv = np.array([p["U_val"] for p in ps])
            up = np.array([p["U_pop"] for p in ps])
            if len(uv) < 5:
                continue
            acc = uv > 0                      # the decision STRV actually makes
            good = up > 0                     # whether it was right
            pear = float(np.corrcoef(uv, up)[0, 1]) if uv.std() > 0 and up.std() > 0 else float("nan")
            from scipy.stats import spearmanr  # noqa
            sp = float(spearmanr(uv, up).statistic)
            out[(k, x)] = dict(
                n=len(uv), pearson=pear, spearman=sp,
                sign_agree=float((acc == good).mean()),
                accept_rate=float(acc.mean()),
                false_accept=float((acc & ~good).sum() / max(1, acc.sum())),
                false_reject=float((~acc & good).sum() / max(1, (~acc).sum())),
                Upop_accepted=float(up[acc].mean()) if acc.any() else float("nan"),
                Upop_rejected=float(up[~acc].mean()) if (~acc).any() else float("nan"),
                Upop_mean=float(up.mean()),
                oracle_gain=float(np.maximum(up, 0).mean()),   # if we could pick by truth
                strv_gain=float(up[acc].sum() / len(up)),      # what STRV actually got
                frac_bad_accept=float(np.mean([p["frac_bad"] for p, a in zip(ps, acc) if a])
                                      ) if acc.any() else float("nan"),
                frac_bad_reject=float(np.mean([p["frac_bad"] for p, a in zip(ps, acc) if not a])
                                      ) if (~acc).any() else float("nan"),
                dnorm_ratio=float(np.mean([p["dnorm_s"] / max(p["dnorm_r"], 1e-12)
                                           for p in ps])))
    return out


def fmt_verifier(v) -> str:
    o = ["verifier reliability: does U_val predict U_pop?  (U_pop>0 = synthetic-assisted",
         "candidate really is better; oracle_gain = mean(max(U_pop,0)) = value of a perfect",
         "verifier; strv_gain = mean population utility STRV actually captured)",
         f"{'method':18s} {'rho':>5s} {'n':>5s} {'pear':>7s} {'spear':>7s} {'sign%':>7s} "
         f"{'acc%':>6s} {'FA%':>6s} {'FR%':>6s} {'Up|acc':>9s} {'Up|rej':>9s} "
         f"{'oracle':>9s} {'strv':>9s} {'bad|a':>6s} {'bad|r':>6s} {'|ds|/|dr|':>9s}"]
    for (k, x), s in sorted(v.items()):
        o.append(f"{k[:18]:18s} {x:5.2f} {s['n']:5d} {s['pearson']:7.3f} {s['spearman']:7.3f} "
                 f"{100*s['sign_agree']:7.1f} {100*s['accept_rate']:6.1f} "
                 f"{100*s['false_accept']:6.1f} {100*s['false_reject']:6.1f} "
                 f"{s['Upop_accepted']:9.2e} {s['Upop_rejected']:9.2e} "
                 f"{s['oracle_gain']:9.2e} {s['strv_gain']:9.2e} "
                 f"{s['frac_bad_accept']:6.3f} {s['frac_bad_reject']:6.3f} "
                 f"{s['dnorm_ratio']:9.3f}")
    return "\n".join(o)


def acceptance_curve(runs):
    """Acceptance rate over training, from the per-step history."""
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        sc = r.get("selection_counts") or {}
        if "accept" not in sc:
            continue
        n = sc["accept"] + sc["reject"]
        g[key(r)][rho(r)].append(sc["accept"] / max(1, n))
    return {k: {x: (float(np.mean(v)), float(np.std(v))) for x, v in b.items()}
            for k, b in g.items()}


if __name__ == "__main__":
    d = sys.argv[1]
    runs = load(d)
    print(f"# {len(runs)} runs in {d}\n")
    for m in ("excess_risk", "halluc_mass", "missing_mode_mass", "swd", "mode_tv"):
        print(f"## {m}")
        print(table(runs, m)); print()
    print("## paired vs real_only")
    print(fmt_paired(paired(runs))); print()
    print("## acceptance rate (fraction of steps the synthetic candidate won)")
    for k, b in sorted(acceptance_curve(runs).items()):
        print(f"  {k:24s} " + "  ".join(f"rho={x}: {m:.3f}+-{s:.3f}"
                                        for x, (m, s) in sorted(b.items())))
    print()
    v = verifier_stats(runs)
    if v:
        print("## " + fmt_verifier(v))
