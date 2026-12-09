"""Analysis for the T3 gradient-correction sub-project (REPORT_T3_GRADIENT_CORRECTION.md).

Reads results/t3_screen (the 2x2 {T3} x {verification} factorial plus controls) and
results/t3diag_*.json (checkpoint gradient diagnostics), and writes plain-text tables
to results/t3_tables/.

Nothing here trains anything; it only aggregates finished runs.
"""
from __future__ import annotations
import glob, json, math, os, sys
from collections import defaultdict

import numpy as np
from scipy import stats

from analyze import load

P_PARAMS = 33794          # model parameter count (asserted against r["n_params"])
RHOS = [0.0, 0.25, 0.5]
SEEDS = [0, 1, 2]
OUT = "results/t3_tables"


# --------------------------------------------------------------------- load --
def index(dirs=("results/t3_screen", "results/t3_smallalpha")):
    """runs[name][rho][seed] = record.  `name` is the tag stripped of __rho..."""
    runs = defaultdict(lambda: defaultdict(dict))
    paths = {}
    files = [f for d in dirs for f in sorted(glob.glob(os.path.join(d, "*.json")))]
    for f in files:
        r = json.load(open(f))
        c = r["config"]
        tag = c["tag"]
        assert tag.startswith("__"), tag
        name, _, rhos = tag[2:].rpartition("__rho")
        rho, seed = float(rhos), int(c["seed"])
        assert abs(rho - c["rho"]) < 1e-9, (tag, c["rho"])
        # output-path collision guard: method+tag+n_real_train+data_seed+seed must be unique
        key = (c["method"], tag, c["n_real_train"], c["data_seed"], seed)
        assert key not in paths, f"COLLISION {key}: {paths.get(key)} and {f}"
        paths[key] = f
        assert seed not in runs[name][rho], f"duplicate {name} rho={rho} seed={seed}"
        runs[name][rho][seed] = r
    return runs


def completeness(runs):
    lines = []
    miss = 0
    for name in sorted(runs):
        for rho in RHOS:
            got = sorted(runs[name].get(rho, {}))
            if got != SEEDS:
                lines.append(f"  INCOMPLETE {name:28s} rho={rho:<5g} seeds={got}")
                miss += len(SEEDS) - len(got)
    n = sum(len(v) for d in runs.values() for v in d.values())
    lines.insert(0, f"{n} runs, {len(runs)} tags, {miss} missing seed-cells")
    return "\n".join(lines)


# ------------------------------------------------------------------ helpers --
def vals(runs, name, rho, metric="excess_risk"):
    d = runs.get(name, {}).get(rho, {})
    return np.array([d[s]["final"][metric] for s in sorted(d)]), sorted(d)


def msd(v):
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))


def paired(runs, a, b, rho, metric="excess_risk"):
    """Paired per-seed difference a - b (negative = a better).  Returns dict."""
    da, db = runs.get(a, {}).get(rho, {}), runs.get(b, {}).get(rho, {})
    common = sorted(set(da) & set(db))
    if len(common) < 2:
        return dict(n=len(common), diff=float("nan"), sd=float("nan"),
                    t=float("nan"), p=float("nan"))
    x = np.array([da[s]["final"][metric] for s in common])
    y = np.array([db[s]["final"][metric] for s in common])
    t, p = stats.ttest_rel(x, y)
    return dict(n=len(common), diff=float(np.mean(x - y)),
                sd=float(np.std(x - y, ddof=1)), t=float(t), p=float(p))


def fmt_pair(d):
    if not np.isfinite(d["diff"]):
        return f"n={d['n']} (insufficient)"
    return f"{d['diff']:+.4f} (t={d['t']:+.2f}, p={d['p']:.3f}, n={d['n']})"


def cell(runs, name, rho, metric="excess_risk"):
    v, _ = vals(runs, name, rho, metric)
    if len(v) == 0:
        return "       --     "
    m, s = msd(v)
    return f"{m:.4f}+-{s:.4f}" if np.isfinite(s) else f"{m:.4f}  (n=1)  "


# ------------------------------------------------------------------- tables --
def flops_of(r):
    c = r["counters"]
    assert r["n_params"] == P_PARAMS, (r["n_params"], P_PARAMS)
    grads = c["real_grad"] + c["synth_grad"] + c["val_grad"]
    fwds = c["real_fwd"] + c["synth_fwd"] + c["val_fwd"]
    return P_PARAMS * (6 * grads + 2 * fwds), grads, fwds


def table_factorial(runs, lam, alpha, metric="excess_risk"):
    """The 2x2: {direct mixing, T3} x {no verification, STRV verification}."""
    cells = {
        ("no-T3", "no-verif"): f"mix_lam{lam}",
        ("no-T3", "STRV"): f"STRV_lam{lam}",
        ("T3", "no-verif"): f"T3_lam{lam}_a{alpha}",
        ("T3", "STRV"): f"T3STRV_lam{lam}_a{alpha}",
    }
    L = [f"### 2x2 factorial, lam={lam}, alpha={alpha}  (metric={metric}, "
         f"mean +- sd over 3 seeds, lower is better)", "",
         f"{'':>10}{'':>4}" + "".join(f"{'rho=' + str(r):>20}" for r in RHOS)]
    for (t3, ver), nm in cells.items():
        L.append(f"{t3:>6} {ver:<10}" + "".join(f"{cell(runs, nm, r, metric):>20}"
                                                for r in RHOS))
    L.append("")
    L.append("paired per-seed differences (negative = first better)")
    for a, b, lab in [(cells[("T3", "no-verif")], cells[("no-T3", "no-verif")],
                       "T3 effect, no verification   (T3 - mix)"),
                      (cells[("T3", "STRV")], cells[("no-T3", "STRV")],
                       "T3 effect, with verification (T3STRV - STRV)"),
                      (cells[("no-T3", "STRV")], cells[("no-T3", "no-verif")],
                       "verif effect, no T3          (STRV - mix)"),
                      (cells[("T3", "STRV")], cells[("T3", "no-verif")],
                       "verif effect, with T3        (T3STRV - T3)")]:
        L.append(f"  {lab:<46}" + "".join(f"{fmt_pair(paired(runs, a, b, r, metric)):>34}"
                                          for r in RHOS))
    # interaction: (T3STRV - STRV) - (T3 - mix), per seed
    L.append("")
    for rho in RHOS:
        ds = []
        for s in SEEDS:
            try:
                q = [runs[cells[k]][rho][s]["final"][metric] for k in
                     [("T3", "STRV"), ("no-T3", "STRV"), ("T3", "no-verif"),
                      ("no-T3", "no-verif")]]
            except KeyError:
                continue
            ds.append((q[0] - q[1]) - (q[2] - q[3]))
        if len(ds) >= 2:
            t, p = stats.ttest_1samp(ds, 0.0)
            L.append(f"  interaction rho={rho:<5g} {np.mean(ds):+.4f} "
                     f"(t={t:+.2f}, p={p:.3f}, n={len(ds)})")
    return "\n".join(L)


def table_grid(runs, names, metric="excess_risk", title=""):
    L = [f"### {title}  (metric={metric})", "",
         f"{'run':<26}" + "".join(f"{'rho=' + str(r):>20}" for r in RHOS)]
    for nm in names:
        if nm not in runs:
            continue
        L.append(f"{nm:<26}" + "".join(f"{cell(runs, nm, r, metric):>20}" for r in RHOS))
    return "\n".join(L)


def table_cost(runs, names):
    L = ["### compute per run, P=33794, cost = P*(6*grads + 2*fwds)", "",
         f"{'run':<26}{'real_grad':>11}{'synth_grad':>11}{'val_grad':>10}"
         f"{'val_fwd':>9}{'GFLOPs':>11}{'rel':>7}{'real_pts':>10}"]
    base = None
    rows = []
    for nm in names:
        d = runs.get(nm, {}).get(0.25) or runs.get(nm, {}).get(0.0)
        if not d:
            continue
        r = d[sorted(d)[0]]
        fl, grads, fwds = flops_of(r)
        c = r["counters"]
        rows.append((nm, c, fl))
        if nm == "real_only":
            base = fl
    base = base or rows[0][2]
    for nm, c, fl in rows:
        L.append(f"{nm:<26}{c['real_grad']:>11d}{c['synth_grad']:>11d}"
                 f"{c['val_grad']:>10d}{c['val_fwd']:>9d}{fl / 1e9:>11.1f}"
                 f"{fl / base:>7.2f}{c['real_grad'] + c['val_grad'] + c['val_fwd']:>10d}")
    return "\n".join(L)


def table_disp(runs, names):
    L = ["### actual trial displacement and correction norm (from extras, "
         "mean over 10k steps, averaged over seeds)", "",
         f"{'run':<26}" + "".join(f"{'rho=' + str(r) + ' disp':>16}"
                                  f"{'|c|':>10}" for r in RHOS)]
    for nm in names:
        if nm not in runs:
            continue
        s = f"{nm:<26}"
        for rho in RHOS:
            d = runs[nm].get(rho, {})
            ex = [v.get("extras") or {} for v in d.values()]
            dd = [e.get("trial_disp_mean") for e in ex if e.get("trial_disp_mean")]
            cc = [e.get("corr_norm_mean") for e in ex if e.get("corr_norm_mean")]
            s += f"{(np.mean(dd) if dd else float('nan')):>16.4f}"
            s += f"{(np.mean(cc) if cc else float('nan')):>10.3f}"
        L.append(s)
    return "\n".join(L)


# --------------------------------------------------------------- diagnostics --
def diag_tables(path):
    d = json.load(open(path))
    cfg = d["config"]
    L = [f"### {os.path.basename(path)}  (rho={cfg['rho']}, lam={cfg['lam']}, "
         f"alpha={cfg['alpha']})", ""]
    ck = [k for k in d if k != "config"]
    L.append("-- population quantities and estimator bias/variance --")
    L.append(f"{'checkpoint':<18}{'|g*|':>8}{'|gs_pop|':>10}{'|b|':>8}{'|b|/|g*|':>10}"
             f"{'cos(gs,g*)':>12}{'bias_mix':>10}{'bias_t3':>9}{'t3/mix':>8}"
             f"{'var_mix':>10}{'var_t3':>10}{'mse_mix':>10}{'mse_t3':>10}")
    for k in ck:
        p, e = d[k]["pop"], d[k]["estimators"]
        L.append(f"{k:<18}{p['gstar_norm']:>8.3f}{p['gs_pop_norm']:>10.3f}"
                 f"{p['bias_norm']:>8.3f}{p['bias_rel']:>10.3f}{p['cos_gs_gstar']:>12.3f}"
                 f"{e['mix']['bias']:>10.3f}{e['t3']['bias']:>9.3f}"
                 f"{e['t3']['bias'] / e['mix']['bias']:>8.2f}"
                 f"{e['mix']['var']:>10.1f}{e['t3']['var']:>10.1f}"
                 f"{e['mix']['mse']:>10.1f}{e['t3']['mse']:>10.1f}")
    L += ["", "-- THE CENTRAL TEST: does the correction c = g_T3 - g_mix oppose "
          "the synthetic bias b? --"]
    L.append(f"{'checkpoint':<18}{'cos(c,-b)':>11}{'cos_mb':>9}{'|c|':>8}{'|b|':>8}"
             f"{'|c|/|b|':>9}{'bias_removed':>14}{'resid/mix':>11}{'disp':>8}")
    for k in ck:
        c = d[k]["correction"]
        L.append(f"{k:<18}{c['cos_c_negb']:>+11.4f}{c['cos_c_negb_mb']:>+9.4f}"
                 f"{c['corr_norm']:>8.3f}{c['bias_norm']:>8.3f}"
                 f"{c['corr_norm'] / c['bias_norm']:>9.2f}"
                 f"{c['bias_removed_frac']:>+14.4f}{c['resid_vs_mix']:>11.2f}"
                 f"{c['trial_disp']:>8.3f}")
    L += ["", "-- Taylor / HVP validity: exact correction vs -(1-lam) H_r delta --"]
    L.append(f"{'checkpoint':<18}" + "".join(f"{'a=' + str(a):>22}" for a in
                                             [x["alpha"] for x in d[ck[0]]["taylor"]]))
    L.append(f"{'':<18}" + "".join(f"{'disp':>7}{'cos':>7}{'relerr':>8}"
                                   for _ in d[ck[0]]["taylor"]))
    for k in ck:
        s = f"{k:<18}"
        for t in d[k]["taylor"]:
            s += f"{t['disp']:>7.3f}{t['cos']:>7.3f}{t['rel_err']:>8.3f}"
        L.append(s)
    L += ["", "-- exact correction norm vs bias norm, per alpha (is the step "
          "scale-matched to the bias?) --"]
    L.append(f"{'checkpoint':<18}{'|b|':>8}" + "".join(
        f"{'|c|a=' + str(t['alpha']):>12}" for t in d[ck[0]]["taylor"]))
    for k in ck:
        L.append(f"{k:<18}{d[k]['pop']['bias_norm']:>8.3f}" +
                 "".join(f"{t['exact_norm']:>12.3f}" for t in d[k]["taylor"]))
    L += ["", "-- is the REAL Hessian responsible?  alternative directions, "
          "norm-matched to the exact T3 correction --"]
    alts = list(d[ck[0]]["alternatives"])
    L.append(f"{'checkpoint':<18}" + "".join(f"{a[:17]:>19}" for a in alts))
    L.append(f"{'':<18}" + "".join(f"{'cos(-b)':>9}{'removed':>10}" for _ in alts))
    for k in ck:
        s = f"{k:<18}"
        for a in alts:
            v = d[k]["alternatives"][a]
            s += f"{v['cos_negb']:>+9.3f}{v['bias_removed']:>+10.3f}"
        L.append(s)
    L += ["", "-- good/bad decomposition of the synthetic gradient under the "
          "curvature transform --"]
    L.append(f"{'checkpoint':<18}{'|g_good|':>9}{'|g_bad|':>9}{'cos(gd,g*)':>11}"
             f"{'cos(gb,g*)':>11}{'gain_good':>10}{'gain_bad':>9}{'suppr.ratio':>12}"
             f"{'retain_good':>12}{'retain_bad':>11}{'cos(gd,gb)':>11}")
    for k in ck:
        dc = d[k].get("decompose")
        if not dc:
            L.append(f"{k:<18}  (rho=0: no corrupted subset)")
            continue
        g, b = dc["good"], dc["bad"]
        L.append(f"{k:<18}{g['norm']:>9.3f}{b['norm']:>9.3f}"
                 f"{g['cos_with_gstar']:>+11.3f}{b['cos_with_gstar']:>+11.3f}"
                 f"{g['gain']:>10.3f}{b['gain']:>9.3f}{dc['suppression_ratio']:>12.3f}"
                 f"{g['proj_retained']:>+12.3f}{b['proj_retained']:>+11.3f}"
                 f"{dc['cos_good_bad']:>+11.3f}")
    L += ["", "-- is the real curvature ANISOTROPIC between the useful and the "
          "hallucinated synthetic direction?",
          "   corr = -(1-lam) alpha unit H_r ghat, so |corr| is proportional to "
          "|H_r ghat|: the curvature",
          "   seen along that unit direction.  The theory needs mu_bad >> mu_good "
          "for selective cancellation.",
          "   NOTE suppression_ratio above = bad_gain/good_gain and gain divides by "
          "lam*|g|, so a ratio < 1",
          "   can be produced purely by |g_bad| > |g_good| with EQUAL curvature.",
          ""]
    L.append(f"{'checkpoint':<18}{'|Hr.ghat_good|*':>17}{'|Hr.ghat_bad|*':>16}"
             f"{'mu_bad/mu_good':>16}{'|g_bad|/|g_good|':>18}{'suppr.ratio':>12}")
    for k in ck:
        dc = d[k].get("decompose")
        if not dc:
            continue
        g, b = dc["good"], dc["bad"]
        r = b["corr_norm"] / g["corr_norm"]
        L.append(f"{k:<18}{g['corr_norm']:>17.3f}{b['corr_norm']:>16.3f}"
                 f"{r:>16.3f}{b['norm'] / g['norm']:>18.3f}"
                 f"{dc['suppression_ratio']:>12.3f}")
    L.append("   (* in units of (1-lam)*alpha*unit; what matters is the ratio)")
    return "\n".join(L)



# ------------------------------------------------------- derived / mechanism --
def table_best(runs, groups, metric="excess_risk"):
    """Best member of each family per rho.  Selection is on the TEST metric, so
    these are optimistic upper bounds, not honest estimates."""
    L = [f"### best-of-family ({metric}); SELECTED ON THE TEST METRIC -> optimistic",
         "", f"{'family':<22}" + "".join(f"{'rho=' + str(r):>30}" for r in RHOS)]
    for fam, names in groups.items():
        s = f"{fam:<22}"
        for rho in RHOS:
            cand = [(np.mean(vals(runs, n, rho, metric)[0]), n) for n in names
                    if runs.get(n, {}).get(rho)]
            if not cand:
                s += f"{'--':>30}"
                continue
            m, n = min(cand)
            s += f"{m:>12.4f}  {n[:16]:<16}"
        L.append(s)
    return "\n".join(L)


def table_selectivity(runs, lam, metric_pairs=(("excess_risk",), ("halluc_mass",))):
    """Q4/Q5: does raising alpha buy hallucination suppression at rho>0 without
    costing accuracy at rho=0 (where ALL synthetic signal is useful)?"""
    L = [f"### selectivity of the curvature transform, lam={lam}", "",
         f"{'run':<24}{'exc@rho0':>10}{'exc@rho.5':>11}{'hal@rho0':>10}"
         f"{'hal@rho.5':>11}{'d_hal@.5 %':>12}{'d_exc@0 %':>11}"]
    base = f"mix_lam{lam}"
    b = dict(e0=np.mean(vals(runs, base, 0.0)[0]),
             e5=np.mean(vals(runs, base, 0.5)[0]),
             h0=np.mean(vals(runs, base, 0.0, "halluc_mass")[0]),
             h5=np.mean(vals(runs, base, 0.5, "halluc_mass")[0]))
    rows = [base, f"STRV_lam{lam}"] + [f"T3_lam{lam}_a{a}" for a in
                                       ("0.1", "0.3", "1.0", "3.0", "6.0")]
    for nm in rows:
        if nm not in runs:
            continue
        e0 = np.mean(vals(runs, nm, 0.0)[0]); e5 = np.mean(vals(runs, nm, 0.5)[0])
        h0 = np.mean(vals(runs, nm, 0.0, "halluc_mass")[0])
        h5 = np.mean(vals(runs, nm, 0.5, "halluc_mass")[0])
        L.append(f"{nm:<24}{e0:>10.4f}{e5:>11.4f}{h0:>10.4f}{h5:>11.4f}"
                 f"{(h5 / b['h5'] - 1) * 100:>+12.1f}{(e0 / b['e0'] - 1) * 100:>+11.1f}")
    return "\n".join(L)


def table_eff_lam(runs, metric="excess_risk"):
    """Is T3 just an implicit reduction of lam?  Compare each T3 cell against the
    mixing run with the next lower lam, at the same compute-free budget."""
    L = ["### is synthetic-first T3 just a smaller effective lam?", "",
         "  T3 at lam, vs direct mixing at a LOWER lam (paired, negative = T3 better)"]
    pairs = [("T3_lam0.5_a3.0", "mix_lam0.25"), ("T3_lam0.5_a6.0", "mix_lam0.25"),
             ("T3_lam0.25_a3.0", "mix_lam0.1"), ("T3_lam0.25_a6.0", "mix_lam0.1"),
             ("T3POOL_lam0.5_a3.0", "mixPOOL_lam0.25"),
             ("T3POOL_lam0.25_a3.0", "mixPOOL_lam0.1")]
    for a, b in pairs:
        L.append(f"    {a:<22} vs {b:<18}" +
                 "".join(f"{fmt_pair(paired(runs, a, b, r, metric)):>34}" for r in RHOS))
    return "\n".join(L)


def table_alpha_sweep(runs, metric="excess_risk"):
    L = [f"### alpha sweep incl. the scale-matched regime alpha<1 ({metric})", "",
         f"{'run':<24}" + "".join(f"{'rho=' + str(r):>20}" for r in RHOS)]
    for pre in ("T3", "T3POOL"):
        for lam in ("0.1", "0.25", "0.5"):
            base = f"mix_lam{lam}" if pre == "T3" else f"mixPOOL_lam{lam}"
            L.append(f"{base + '  (alpha=0)':<24}" +
                     "".join(f"{cell(runs, base, r, metric):>20}" for r in RHOS))
            for a in ("0.1", "0.3", "1.0", "3.0", "6.0"):
                nm = f"{pre}_lam{lam}_a{a}"
                if nm in runs:
                    L.append(f"{nm:<24}" +
                             "".join(f"{cell(runs, nm, r, metric):>20}" for r in RHOS))
            L.append("")
    L.append("  paired T3(alpha) - mixing(alpha=0), small alpha only")
    for pre in ("T3", "T3POOL"):
        for lam in ("0.1", "0.25", "0.5"):
            base = f"mix_lam{lam}" if pre == "T3" else f"mixPOOL_lam{lam}"
            for a in ("0.1", "0.3", "1.0"):
                nm = f"{pre}_lam{lam}_a{a}"
                if nm in runs:
                    L.append(f"    {nm:<24} vs {base:<18}" +
                             "".join(f"{fmt_pair(paired(runs, nm, base, r, metric)):>34}"
                                     for r in RHOS))
    return "\n".join(L)


# ---------------------------------------------------------------------- main --
def main():
    os.makedirs(OUT, exist_ok=True)
    runs = index()
    chunks = [completeness(runs), ""]

    for lam in ["0.1", "0.25", "0.5"]:
        for alpha in ["1.0", "3.0", "6.0"]:
            chunks += [table_factorial(runs, lam, alpha), ""]

    # full grids
    t3 = [f"T3_lam{l}_a{a}" for l in ("0.1", "0.25", "0.5")
          for a in ("1.0", "3.0", "6.0")]
    t3p = [n.replace("T3_", "T3POOL_") for n in t3]
    base64 = ["real_only", "mix_lam0.1", "mix_lam0.25", "mix_lam0.5",
              "STRV_lam0.1", "STRV_lam0.25", "STRV_lam0.5"]
    basepool = ["real_pooled", "real_compute_matched", "mixPOOL_lam0.1",
                "mixPOOL_lam0.25", "mixPOOL_lam0.5"]
    ctrl = ["pretrain_ft", "oracle", "t3_realreal", "T3real_noverif", "T3_raw_a3"]
    t3strv = [n.replace("T3_", "T3STRV_") for n in t3]

    for metric in ("excess_risk", "halluc_mass", "mode_tv", "off_rate", "swd",
                   "missing_mode_mass"):
        chunks += [table_grid(runs, base64 + t3 + t3strv + basepool + t3p + ctrl,
                              metric, f"all runs, metric={metric}"), ""]

    # honest pooled-128 comparison
    chunks += ["### POOLED-128 comparison (no validation split needed)", "",
               table_grid(runs, basepool + t3p, "excess_risk", "pooled arm"), ""]
    for rho in RHOS:
        chunks.append(f"  paired vs real_pooled / mixPOOL_lam0.5, rho={rho}")
        for nm in t3p:
            chunks.append(f"    {nm:<24} vs real_pooled        "
                          f"{fmt_pair(paired(runs, nm, 'real_pooled', rho))}")
        for nm in t3p:
            lam = nm.split("_")[1]
            chunks.append(f"    {nm:<24} vs mixPOOL_{lam:<8} "
                          f"{fmt_pair(paired(runs, nm, f'mixPOOL_{lam}', rho))}")
        for nm in t3p:
            chunks.append(f"    {nm:<24} vs real_compute_match "
                          f"{fmt_pair(paired(runs, nm, 'real_compute_matched', rho))}")
        chunks.append("")

    chunks += [table_cost(runs, ["real_only", "real_pooled", "real_compute_matched",
                                 "mix_lam0.5", "mixPOOL_lam0.5", "STRV_lam0.5",
                                 "T3_lam0.5_a3.0", "T3POOL_lam0.5_a3.0",
                                 "T3STRV_lam0.5_a3.0", "pretrain_ft", "oracle"]), ""]
    chunks += [table_disp(runs, t3 + t3p + ["T3_raw_a3", "T3real_noverif"]), ""]
    chunks += [table_alpha_sweep(runs), ""]
    chunks += [table_alpha_sweep(runs, "halluc_mass"), ""]
    chunks += [table_best(runs, {
        "real only": ["real_only", "real_pooled"],
        "real, 2x compute": ["real_compute_matched"],
        "mixing (64)": [f"mix_lam{l}" for l in ("0.1", "0.25", "0.5")],
        "mixing (pooled)": [f"mixPOOL_lam{l}" for l in ("0.1", "0.25", "0.5")],
        "T3 no verif (64)": [f"T3_lam{l}_a{a}" for l in ("0.1", "0.25", "0.5")
                             for a in ("0.1", "0.3", "1.0", "3.0", "6.0")],
        "T3 no verif (pooled)": [f"T3POOL_lam{l}_a{a}" for l in ("0.1", "0.25", "0.5")
                                 for a in ("0.1", "0.3", "1.0", "3.0", "6.0")],
        "STRV": [f"STRV_lam{l}" for l in ("0.1", "0.25", "0.5")],
        "T3 + STRV": t3strv,
        "oracle (clean synth)": ["oracle"],
        "pretrain+ft": ["pretrain_ft"],
    }), ""]
    for lam in ("0.1", "0.25", "0.5"):
        chunks += [table_selectivity(runs, lam), ""]
    chunks += [table_eff_lam(runs), ""]

    for p in sorted(glob.glob("results/t3diag_*.json")):
        chunks += [diag_tables(p), ""]

    txt = "\n".join(chunks)
    open(os.path.join(OUT, "tables.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
