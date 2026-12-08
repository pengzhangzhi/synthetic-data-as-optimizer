"""Aggregate run JSONs into tables; select dev-tuned hyper-parameters."""
from __future__ import annotations
import glob, json, math, os, re, sys
from collections import defaultdict
from typing import Dict, List

KEYS = ["excess_risk", "test_fm", "swd", "mode_tv", "missing_mode_mass",
        "modes_recovered", "off_rate"]


def load(d: str) -> List[Dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        if _stale(r):
            raise RuntimeError(
                f"{f}: counters inconsistent with config (real_grad="
                f"{r['counters']['real_grad']}, expected {r['config']['steps'] * r['config']['real_bs']}). "
                "Stale result from older code -- delete and re-run.")
        out.append(r)
    return out


def _stale(r: Dict) -> bool:
    """real_only does exactly steps*real_bs gradient evaluations on real data.

    Catches results left over from before the BatchSampler fix, where a batch
    larger than the dataset silently collapsed to the full dataset."""
    c = r["config"]
    if c["method"] != "real_only" or c.get("hp"):
        return False
    return r["counters"]["real_grad"] != c["steps"] * c["real_bs"]


def key_of(r) -> str:
    return r["config"]["method"] + r["config"]["tag"]


def agg(runs: List[Dict]) -> Dict[str, Dict]:
    g = defaultdict(list)
    for r in runs:
        g[key_of(r)].append(r)
    out = {}
    for k, rs in g.items():
        d = dict(n=len(rs), method=rs[0]["config"]["method"],
                 lr=rs[0]["config"]["lr"], hp=rs[0]["config"]["hp"],
                 steps=rs[0]["config"]["steps"],
                 real_bs=rs[0]["config"]["real_bs"],
                 pool_val=rs[0]["config"]["pool_val"],
                 flops=sum(r["flops"] for r in rs) / len(rs),
                 wall=sum(r["wall"] for r in rs) / len(rs),
                 real_exposure=sum(r["counters"]["real_fwd"] + r["counters"]["real_grad"]
                                   + r["counters"]["val_fwd"] + r["counters"]["val_grad"]
                                   for r in rs) / len(rs))
        for key in KEYS:
            v = [r["final"][key] for r in rs]
            d[key] = sum(v) / len(v)
            d[key + "_sd"] = (sum((x - d[key]) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
        v = [r["best_excess"]["excess_risk"] for r in rs]
        d["best_excess"] = sum(v) / len(v)
        sc = [r.get("selection_counts") for r in rs if r.get("selection_counts")]
        if sc:
            tot = defaultdict(float)
            for s in sc:
                n = sum(s.values())
                for kk, vv in s.items():
                    tot[kk] += vv / n / len(sc)
            d["selection"] = dict(tot)
        out[k] = d
    return out


TAUS = [1.0, 0.5, 0.3, 0.2, 0.15]


def cost_to_target(runs: List[Dict], taus=TAUS) -> Dict[str, Dict]:
    """Compute (steps / FLOPs / wall / real-sample evaluations) needed to first
    reach a fixed excess-risk threshold.  Runs that never reach it count as inf
    and the group is reported as the fraction of seeds that reached it."""
    g = defaultdict(list)
    for r in runs:
        g[key_of(r)].append(r)
    out = {}
    for k, rs in g.items():
        d = {}
        for tau in taus:
            hits = []
            for r in rs:
                h = next((x for x in r["history"] if x["excess_risk"] <= tau), None)
                hits.append(h)
            frac = sum(h is not None for h in hits) / len(hits)
            d[f"frac_{tau}"] = frac
            for q in ("step", "flops", "wall", "real_exposure"):
                vals = [h[q] for h in hits if h is not None]
                d[f"{q}_{tau}"] = (sum(vals) / len(vals)) if vals else float("inf")
        out[k] = d
    return out


def table_cost(runs, taus=TAUS, sort_tau=0.2, top=None) -> str:
    c = cost_to_target(runs, taus)
    rows = sorted(c.items(), key=lambda kv: (-kv[1][f"frac_{sort_tau}"],
                                             kv[1][f"flops_{sort_tau}"]))
    if top:
        rows = rows[:top]
    w = max(len(k) for k in c) + 1
    head = (f"{'run':<{w}}" + "".join(f"{'tau=' + str(t):>26}" for t in taus))
    sub = (f"{'':<{w}}" + "".join(f"{'frac':>6}{'steps':>8}{'Gflops':>12}" for t in taus))
    lines = [head, sub, "-" * len(sub)]
    for k, d in rows:
        s = f"{k:<{w}}"
        for t in taus:
            fl = d[f"flops_{t}"]
            s += (f"{d[f'frac_{t}']:>6.2f}{d[f'step_{t}']:>8.0f}"
                  f"{(fl / 1e9 if fl < float('inf') else float('inf')):>12.1f}")
        lines.append(s)
    return "\n".join(lines)


def table(a: Dict[str, Dict], sort="excess_risk", top=None, cols=None) -> str:
    cols = cols or ["excess_risk", "test_fm", "swd", "mode_tv", "missing_mode_mass",
                    "modes_recovered", "flops", "wall"]
    rows = sorted(a.items(), key=lambda kv: kv[1][sort])
    if top:
        rows = rows[:top]
    w = max(len(k) for k in a) + 1
    head = f"{'run':<{w}}{'n':>3}" + "".join(f"{c[:13]:>15}" for c in cols)
    lines = [head, "-" * len(head)]
    for k, d in rows:
        s = f"{k:<{w}}{d['n']:>3}"
        for c in cols:
            v = d[c]
            if c in ("flops",):
                s += f"{v:>15.3e}"
            elif c in ("modes_recovered",):
                s += f"{v:>15.2f}"
            elif c in ("wall",):
                s += f"{v:>15.1f}"
            else:
                sd = d.get(c + "_sd", 0.0)
                s += f"{v:>9.4f}+-{sd:<4.3f}"
        lines.append(s)
    return "\n".join(lines)


def md_table(a: Dict[str, Dict], sort="excess_risk", names=None) -> str:
    rows = sorted(a.items(), key=lambda kv: kv[1][sort])
    hdr = ("| Method | Excess risk | Test FM loss | SWD | Mode TV | Missing-mode mass "
           "| Modes rec. | Wall (s) | FLOPs |")
    sep = "|---|---|---|---|---|---|---|---|---|"
    out = [hdr, sep]
    for k, d in rows:
        nm = (names or {}).get(k, k)
        out.append(
            f"| `{nm}` | {d['excess_risk']:.4f} ± {d['excess_risk_sd']:.4f} "
            f"| {d['test_fm']:.4f} ± {d['test_fm_sd']:.4f} "
            f"| {d['swd']:.4f} ± {d['swd_sd']:.4f} "
            f"| {d['mode_tv']:.4f} ± {d['mode_tv_sd']:.4f} "
            f"| {d['missing_mode_mass']:.4f} ± {d['missing_mode_mass_sd']:.4f} "
            f"| {d['modes_recovered']:.2f} | {d['wall']:.0f} | {d['flops']:.2e} |")
    return "\n".join(out)


FAMILY = re.compile(r"^([A-Za-z0-9_]+?)(__|$)")


def family(k: str, d: Dict) -> str:
    m = d["method"]
    if m == "real_only":
        if d["pool_val"]:
            return "real_pooled"
        if d["real_bs"] != 128:
            return f"real_bs{d['real_bs']}"
        if d["steps"] != 10000:
            return f"real_steps{d['steps']}"
        return "real_only"
    if m == "B3":
        return (f"B3_{d['hp'].get('outer','adam')}"
                + ("_realH" if d["hp"].get("inner_src", "synth") == "real" else ""))
    if m == "A3":
        cs = d["hp"].get("curv_src", "synth")
        return "A3" if cs == "synth" else f"A3_{cs}"
    if m == "B4":
        return "B4"
    if m == "C1":
        c = d["hp"].get("cands", [])
        if set(c) <= {"real", "lr_hi", "lr_lo", "none"}:
            return "C1_realonly_linesearch"
        return "C1"
    return m


def select(a: Dict[str, Dict], metric="excess_risk") -> Dict[str, Dict]:
    """Pick the best hyper-parameters per family on the development runs."""
    fam = defaultdict(list)
    for k, d in a.items():
        fam[family(k, d)].append((k, d))
    out = {}
    for f, items in fam.items():
        k, d = min(items, key=lambda kv: kv[1][metric])
        extra = {}
        if d["steps"] != 10000:
            extra["steps"] = d["steps"]
        if d["real_bs"] != 128:
            extra["real_bs"] = d["real_bs"]
        if d["pool_val"]:
            extra["pool_val"] = True
        out[f] = dict(method=d["method"], lr=d["lr"], hp=d["hp"], extra=extra,
                      dev_metric=d[metric], dev_key=k)
    return out


if __name__ == "__main__":
    d = sys.argv[1]
    runs = load(d)
    a = agg(runs)
    print(f"# {len(runs)} runs, {len(a)} configs in {d}\n")
    print(table(a))
    print("\n# compute needed to first reach an excess-risk threshold")
    print(table_cost(runs))
    if "--md" in sys.argv:
        print("\n" + md_table(a))
    if len(sys.argv) > 2 and sys.argv[2] == "--select":
        sel = select(a)
        print("\n# dev-selected per family")
        for f, s in sorted(sel.items(), key=lambda kv: kv[1]["dev_metric"]):
            print(f"  {f:<20} {s['dev_metric']:.4f}  lr={s['lr']:g} hp={s['hp']} "
                  f"extra={s['extra']}")
        json.dump(sel, open(sys.argv[3], "w"), indent=1)
