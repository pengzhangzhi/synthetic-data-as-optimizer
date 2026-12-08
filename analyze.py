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
        try:
            out.append(json.load(open(f)))
        except Exception as e:
            print(f"skip {f}: {e}", file=sys.stderr)
    return out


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
        return f"B3_{d['hp'].get('outer','adam')}"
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
    if len(sys.argv) > 2 and sys.argv[2] == "--select":
        sel = select(a)
        print("\n# dev-selected per family")
        for f, s in sorted(sel.items(), key=lambda kv: kv[1]["dev_metric"]):
            print(f"  {f:<20} {s['dev_metric']:.4f}  lr={s['lr']:g} hp={s['hp']} "
                  f"extra={s['extra']}")
        json.dump(sel, open(sys.argv[3], "w"), indent=1)
