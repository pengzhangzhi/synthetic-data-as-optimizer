"""Section-9 main tables: paired per-seed statistics against both real baselines."""
import numpy as np, sys
from collections import defaultdict
from scipy.stats import ttest_rel
from analyze import load

RHOS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
ORDER = ["real_only", "real_pooled", "mix", "mix_lam0.5", "pretrain_ft", "synth_only",
         "STRV", "STRV_t3synth", "STRV_t3real", "STRV_thi0.2", "grad_filter",
         "STRV_normmatch", "STRV_realreal", "t3_realreal", "oracle_clean_mix"]


def key(r):
    c = r["config"]
    return (c["tag"].lstrip("_").split("__")[0], c["rho"], c["n_real_train"],
            c["data_seed"], c["seed"])


def collect(d="results/p3_final"):
    out = {}
    for r in load(d):
        out[key(r)] = r["final"]
    return out


def table(F, metric, n=64, ds=0, rhos=RHOS, methods=ORDER, title=""):
    print(f"\n{title or metric}  (n_real={n}, data_seed={ds})")
    print(f"{'method':18s}" + "".join(f"{'rho='+str(r):>15s}" for r in rhos))
    for m in methods:
        line = f"{m:18s}"
        for rho in rhos:
            v = [F[k][metric] for k in F if k[:4] == (m, rho, n, ds)]
            line += f"{np.mean(v):10.4f}+-{np.std(v):.3f}" if v else f"{'-':>15s}"
        print(line)


def paired(F, base, n=64, ds=0, metric="excess_risk"):
    print(f"\npaired per-seed difference vs {base}  (negative = better; n={n})")
    print(f"{'method':18s}" + "".join(f"{'rho='+str(r):>19s}" for r in RHOS))
    for m in ORDER:
        if m == base: continue
        line = f"{m:18s}"
        for rho in RHOS:
            seeds = sorted({k[4] for k in F if k[:4] == (m, rho, n, ds)})
            a = [F[(m, rho, n, ds, s)][metric] for s in seeds
                 if (base, rho, n, ds, s) in F]
            b = [F[(base, rho, n, ds, s)][metric] for s in seeds
                 if (base, rho, n, ds, s) in F]
            if len(a) < 2:
                line += f"{'-':>19s}"; continue
            d = np.array(a) - np.array(b)
            t, p = ttest_rel(a, b)
            star = "*" if p < 0.05 else " "
            line += f"{d.mean():+9.4f} t{t:+5.1f}{star}{int((d<0).sum())}/{len(d)}"
        print(line)


def retention(F, base, n=64, ds=0):
    print(f"\nretention = (R_{base} - R_method) / (R_{base} - R_oracle)")
    print(f"{'method':18s}" + "".join(f"{'rho='+str(r):>10s}" for r in RHOS))
    for m in ORDER:
        if m in (base, "oracle_clean_mix"): continue
        line = f"{m:18s}"
        for rho in RHOS:
            g = lambda mm: [F[k]["excess_risk"] for k in F if k[:4] == (mm, rho, n, ds)]
            rb, ro, rm = g(base), g("oracle_clean_mix"), g(m)
            if not (rb and ro and rm):
                line += f"{'-':>10s}"; continue
            den = np.mean(rb) - np.mean(ro)
            line += f"{(np.mean(rb)-np.mean(rm))/den:10.3f}" if abs(den) > 1e-6 else f"{'-':>10s}"
        print(line)


if __name__ == "__main__":
    F = collect()
    print(f"{len(F)} runs loaded")
    for met, t in [("excess_risk", "ANALYTIC POPULATION EXCESS RISK"),
                   ("swd", "SLICED WASSERSTEIN"),
                   ("halluc_mass", "HALLUCINATED-MODE PROBABILITY MASS"),
                   ("mode_tv", "MODE TV"),
                   ("off_rate", "OFF-MANIFOLD RATE")]:
        if any(met in v for v in F.values()):
            table(F, met, title=t)
    paired(F, "real_only")
    paired(F, "real_pooled")
    retention(F, "real_only")
    retention(F, "real_pooled")
    for n in (32, 128):
        table(F, "excess_risk", n=n, rhos=[0.0, 0.25, 0.5],
              methods=["real_only","real_pooled","mix","STRV","STRV_t3synth","oracle_clean_mix"],
              title=f"REAL-DATA SIZE SCALING n={n}")
    for ds in (1, 2):
        table(F, "excess_risk", ds=ds, rhos=[0.0, 0.25, 0.5],
              methods=["real_only","real_pooled","mix","STRV","STRV_t3synth","oracle_clean_mix"],
              title=f"INDEPENDENT REAL-DATA DRAW data_seed={ds}")
