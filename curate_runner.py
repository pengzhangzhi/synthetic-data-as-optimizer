import json, os, sys, traceback
import curate
cfgs = [json.loads(l) for l in open(sys.argv[1])]
os.makedirs("results/curate", exist_ok=True)
for i, c in enumerate(cfgs):
    tag = (f"rho{c['rho']}_K{c['K']}_g{c['ngroups']}_lam{c['lam']}"
           f"_n{c['n_real_train']}_d{c['data_seed']}_s{c['seed']}"
           f"{'_free' if c.get('free_lambda') else ''}")
    p = f"results/curate/{tag}.json"
    if os.path.exists(p):
        print(f"[{i+1}/{len(cfgs)}] skip {tag}", flush=True); continue
    print(f"[{i+1}/{len(cfgs)}] {tag}", flush=True)
    try:
        res, ctx = curate.curate(**c)
        w, ga, data, fm, ev, dev, cfg = ctx
        print(f"  rho_eff {c['rho']} -> {res['stats']['rho_eff']:.4f}  "
              f"excess {res['final']['excess_risk']:.4f}", flush=True)
        res["fresh"] = []
        for mode in ("learned", "uniform", "random"):
            res["fresh"] += curate.retrain_fresh(w, ga, data, fm, ev, dev, cfg,
                                                 lam=c["lam"], mode=mode)
        json.dump(res, open(p, "w"), indent=1)
    except Exception:
        print("  ERROR", traceback.format_exc()[-600:], flush=True)
