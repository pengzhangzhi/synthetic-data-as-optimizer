"""Pick hyper-parameters on DEVELOPMENT seeds/data only, then emit Phase-II configs."""
from __future__ import annotations
import json, sys
from collections import defaultdict
import numpy as np
from analyze import load


def best(runs, method, extra_key=None):
    """Lowest mean dev excess risk, averaged over the corruption rates seen."""
    g = defaultdict(list)
    for r in runs:
        if r["config"]["method"] != method:
            continue
        k = (r["config"]["lr"],
             r["config"]["hp"].get(extra_key) if extra_key else None,
             bool(r["config"].get("pool_val")))
        g[k].append(r["final"]["excess_risk"])
    if not g:
        return None
    rows = sorted((float(np.mean(v)), k, len(v)) for k, v in g.items())
    return rows


if __name__ == "__main__":
    runs = load("results/strv_dev")
    print(f"# {len(runs)} development runs\n")
    out = {"lrs": {}, "mix_lam": 0.5, "oracle_lam": 0.5}
    for meth, key in [("real_only", None), ("mix", "lam"), ("STRV", "lam"),
                      ("C2", None), ("oracle_clean_mix", "lam")]:
        rows = best(runs, meth, key)
        if not rows:
            print(f"{meth}: no runs"); continue
        print(f"## {meth}  (lr, {key}, pooled) -> mean dev excess risk")
        for m, k, n in rows[:6]:
            print(f"   lr={k[0]:<7g} {key}={str(k[1]):<6s} pooled={int(k[2])}  "
                  f"{m:.4f}  (n={n})")
        m, k, n = rows[0]
        out["lrs"][meth] = k[0]
        if meth == "mix":
            out["mix_lam"] = k[1]
        if meth == "oracle_clean_mix":
            out["oracle_lam"] = k[1]
        if meth == "STRV":
            out["strv_lam"] = k[1]
        print()
    json.dump(out, open("configs/best_strv.json", "w"), indent=1)
    print("selected:", json.dumps(out))
