"""Experiment definitions: emits JSONL config files for runner.py."""
from __future__ import annotations
import itertools, json, os, sys
from dataclasses import asdict
from typing import Dict, List

from train import Config

LRS = [3e-4, 1e-3, 3e-3]
DEV_SEEDS = [100, 101]           # development runs (hyperparameter selection)
DEV_DATA_SEED = 100
EVAL_SEEDS = [0, 1, 2]
EVAL_DATA_SEED = 0

BASE = dict(steps=10_000, real_bs=128, synth_bs=128, val_bs=128,
            eval_every=250, full_eval_every=1000, diag_every=2500,
            coverage=5, heun_steps=50)


def tag_of(method: str, lr: float, hp: Dict, extra: Dict) -> str:
    bits = [f"lr{lr:g}"]
    for k, v in sorted(hp.items()):
        if k in ("total_steps",):
            continue
        bits.append(f"{k}{v}")
    for k, v in sorted(extra.items()):
        if k in ("lr", "out", "tag", "seed", "data_seed"):
            continue
        bits.append(f"{k}{v}")
    return "__" + "_".join(str(b) for b in bits)


def cfgs(method, hps: List[Dict], lrs=LRS, seeds=EVAL_SEEDS, data_seed=EVAL_DATA_SEED,
         out="/work/zp70/synthetic_optimizer/results/stage1", **extra):
    o = []
    for lr, hp, s in itertools.product(lrs, hps, seeds):
        d = dict(BASE)
        d.update(extra)
        d.update(method=method, hp=hp, lr=lr, seed=s, data_seed=data_seed,
                 out=out, tag=tag_of(method, lr, hp, extra))
        o.append(d)
    return o


# --------------------------------------------------------------------------- #
def stage1_dev():
    """LR / hyper-parameter screening on development seeds."""
    o = []
    A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED, out="/work/zp70/synthetic_optimizer/results/stage1_dev")
    o += cfgs("real_only", [{}], **A)
    o += cfgs("synth_only", [{}], **A)
    o += cfgs("mix", [dict(lam=l) for l in (0.25, 0.5, 0.75)], **A)
    o += cfgs("pretrain_ft", [dict(frac=f) for f in (0.25, 0.5, 0.75)], **A)
    o += cfgs("t3_real", [dict(trial=t) for t in (0.5, 1.0, 2.0)], **A)
    o += cfgs("A1", [dict(trial=t) for t in (0.25, 0.5, 1.0, 2.0)], **A)
    o += cfgs("A3", [dict(beta=b, eta=e) for b in (0.03, 0.1, 0.3, 1.0)
                     for e in (0.5, 1.0)], **A)
    o += cfgs("B1", [dict(lam=l) for l in (0.25, 0.5, 0.75, 1.0)], **A)
    o += cfgs("B3", [dict(K=k, outer="adam") for k in (1, 2, 4, 8)], **A)
    o += cfgs("real_sgd", [dict(K=k) for k in (1, 4)], lrs=[1e-3, 3e-3, 1e-2], **A)
    o += cfgs("B3", [dict(K=k, outer="sgd") for k in (1, 4, 8)],
              lrs=[1e-3, 3e-3, 1e-2], **A)
    # Baseline 6 controls: extra compute spent on real data
    o += cfgs("real_only", [{}], real_bs=512, **A)
    o += cfgs("real_only", [{}], steps=20_000, **A)
    o += cfgs("real_only", [{}], steps=40_000, **A)
    # Baseline 7: pooled real data
    o += cfgs("real_only", [{}], pool_val=True, **A)
    return o


def stage1_eval(best: Dict[str, Dict]):
    """Final Stage-1 comparison at the dev-selected hyper-parameters."""
    o = []
    for name, sel in best.items():
        d = dict(BASE)
        d.update(sel.get("extra", {}))
        d.update(method=sel["method"], hp=sel["hp"], lr=sel["lr"],
                 data_seed=EVAL_DATA_SEED, out="/work/zp70/synthetic_optimizer/results/stage1")
        for s in EVAL_SEEDS:
            dd = dict(d, seed=s, tag="__" + name)
            o.append(dd)
    return o


# --------------------------------------------------------------------------- #
def stage1b_dev():
    """Re-screen A3 with a scale-aware beta, plus the new B4 control variate."""
    o = []
    A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED, out="/work/zp70/synthetic_optimizer/results/stage1_dev")
    o += cfgs("A3", [dict(beta=b, eta=1.0, beta_mode="abs")
                     for b in (1e-5, 3e-5, 1e-4, 3e-4)], **A)
    o += cfgs("A3", [dict(beta=b, eta=1.0, beta_mode="rel")
                     for b in (0.1, 0.3, 1.0)], **A)
    o += cfgs("B4", [dict(lam=l) for l in (0.25, 0.5, 1.0, "auto")], **A)
    o += cfgs("B4", [dict(lam=l, fresh_bs=1024) for l in (0.5, 1.0, "auto")], **A)
    return o


def stage1c_dev():
    """Compute-matched real-only frontier (Baseline 6, densely sampled)."""
    o = []
    A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED, out="/work/zp70/synthetic_optimizer/results/stage1_dev")
    for bs in (256, 384, 1024):
        o += cfgs("real_only", [{}], real_bs=bs, **A)
    for st in (5_000, 30_000):
        o += cfgs("real_only", [{}], steps=st, **A)
    o += cfgs("real_only", [{}], real_bs=384, steps=30_000, **A)
    return o


def stage1d_dev():
    """B3 with an inner step size large enough to actually build the quadratic
    model, plus the real-curvature control."""
    o = []
    A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED, out="/work/zp70/synthetic_optimizer/results/stage1_dev")
    for il in (3e-5, 1e-4, 3e-4):
        o += cfgs("B3", [dict(K=k, outer="adam", inner_lr=il) for k in (4, 16)],
                  lrs=[1e-3], **A)
        o += cfgs("B3", [dict(K=k, outer="adam", inner_lr=il, inner_src="real")
                         for k in (4, 16)], lrs=[1e-3], **A)
    return o


def stage1e_dev():
    """Baseline-6 control re-run after the batch-sampler fix: batches larger
    than the 256-point real set now give independent noise draws per copy."""
    o = []
    A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED,
             out="/work/zp70/synthetic_optimizer/results/stage1_dev")
    for bs in (256, 512, 1024, 2048):
        o += cfgs("real_only", [{}], real_bs=bs, **A)
    o += cfgs("real_only", [{}], real_bs=512, steps=30_000, **A)
    o += cfgs("B4", [dict(lam=0.5, fresh_bs=1024)], real_bs=512, **A)
    return o


def stage2_dev():
    """Mechanism investigation (dev seeds)."""
    o = []
    A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED, out="/work/zp70/synthetic_optimizer/results/stage2_dev")
    # real anchoring
    o += cfgs("A2", [dict(alpha=a, trial=t) for a in (0.25, 0.5, 1.0)
                     for t in (0.5, 1.0)], **A)
    # centred synthetic statistics
    o += cfgs("B2", [dict(lam=l, match_norm=m) for l in (0.5, 0.75, 1.0)
                     for m in (False, True)], **A)
    # A3 safety controls + exact HVP
    o += cfgs("A3", [dict(beta=b, eta=1.0, curv_src=c, beta_mode="rel")
                     for b in (0.1, 0.3) for c in ("real", "rand")], **A)
    o += cfgs("A3", [dict(beta=b, exact=True, beta_mode="rel")
                     for b in (0.1, 0.3)], **A)
    # sensitivity to synthetic influence / synthetic batch size
    for sb in (64, 256, 1024):
        o += cfgs("B1", [dict(lam=l) for l in (0.5, 1.0)], synth_bs=sb, **A)
        o += cfgs("A3", [dict(beta=0.1, eta=1.0, beta_mode="rel")], synth_bs=sb, **A)
        o += cfgs("mix", [dict(lam=0.5)], synth_bs=sb, **A)
    # validation-guided
    o += cfgs("B4", [dict(lam=l, fresh_bs=f) for l in (0.5, "auto")
                     for f in (128, 512)], **A)
    o += cfgs("C1", [dict(cands=c, match_norm=mn)
                     for c in (["real", "mix25", "mix50", "B1", "A1", "A3", "none"],
                               ["real", "B1", "A1", "A3", "none"],
                               ["real", "mix50", "none"])
                     for mn in (True, False)], **A)
    # real-only validation-guided line search (control for C1)
    o += cfgs("C1", [dict(cands=["real", "lr_hi", "lr_lo", "none"], match_norm=False)], **A)
    o += cfgs("C1", [dict(cands=["real", "B4", "B1", "none"], match_norm=True)], **A)
    o += cfgs("C2", [dict(lam_lr=l, lam0=0.5, mode=m) for l in (0.01, 0.05, 0.2)
                     for m in ("v", "g")], **A)
    o += cfgs("C3", [dict(tol=t, cands=["real", "mix25", "mix50", "B1", "A1", "A3", "none"])
                     for t in (0.02, 0.05, 0.2)], **A)
    return o


def stage3(best: Dict[str, Dict], seeds=(0, 1, 2)):
    """Robustness: one factor at a time, strongest methods + controls."""
    o = []
    FACTORS = [
        ("n_real_train", [64, 256, 1024, 4096]),
        ("coverage", [2, 4, 6, 8]),
        ("mean_shift", [0.0, 0.25, 0.5, 1.0]),
        ("var_scale", [0.5, 1.0, 2.0]),
        ("synth_bs", [64, 256, 1024]),
        ("n_real_val", [32, 128, 512]),
        ("weight_skew", [1.0, 1.5, 2.0]),
        ("stratified", [True, False]),
        ("synth_source", ["oracle", "teacher"]),
    ]
    for fac, vals in FACTORS:
        for v in vals:
            for name, sel in best.items():
                d = dict(BASE)
                d.update(sel.get("extra", {}))
                d[fac] = v
                d.update(method=sel["method"], hp=sel["hp"], lr=sel["lr"],
                         data_seed=EVAL_DATA_SEED, out=f"/work/zp70/synthetic_optimizer/results/stage3_{fac}")
                for s in seeds:
                    o.append(dict(d, seed=s, tag=f"__{name}__{fac}{v}"))
    return o


def write(path, cl):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for c in cl:
            f.write(json.dumps(c) + "\n")
    print(f"{path}: {len(cl)} runs")


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "stage1_dev":
        write("configs/stage1_dev.jsonl", stage1_dev())
    elif which == "stage1_eval":
        best = json.load(open(sys.argv[2]))
        write("configs/stage1_eval.jsonl", stage1_eval(best))
    elif which == "stage1b_dev":
        write("configs/stage1b_dev.jsonl", stage1b_dev())
    elif which == "stage1c_dev":
        write("configs/stage1c_dev.jsonl", stage1c_dev())
    elif which == "stage1d_dev":
        write("configs/stage1d_dev.jsonl", stage1d_dev())
    elif which == "stage1e_dev":
        write("configs/stage1e_dev.jsonl", stage1e_dev())
    elif which == "stage2_dev":
        write("configs/stage2_dev.jsonl", stage2_dev())
    elif which == "stage2_eval":
        best = json.load(open(sys.argv[2]))
        write("configs/stage2_eval.jsonl", stage1_eval(best))
    elif which == "stage3":
        best = json.load(open(sys.argv[2]))
        write("configs/stage3.jsonl", stage3(best))
