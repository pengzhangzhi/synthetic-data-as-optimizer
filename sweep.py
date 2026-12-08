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



# ---------------------------------------------------------------- STRV ---- #
# Scarcity regime from the previous study's one positive window: 64 real points.
STRV_BASE = dict(steps=10_000, n_real_train=64, n_real_val=64,
                 real_bs=64, synth_bs=16, val_bs=64,
                 coverage=8, n_synth=100_000, n_test=100_000, stratified=True,
                 eval_every=250, full_eval_every=1000, diag_every=0,
                 strv_probe_every=500, device="cuda")

# per-step FLOPs in units of n_params, from Counters.flops:
#   real-only(bs)      = 6*bs
#   STRV(r,s,v)        = 6*r + 6*s + 2*(2*v)        [two validation forwards]
def _flops_unit(real_bs, synth_bs=0, val_bs=0, n_val_evals=0):
    return 6 * real_bs + 6 * synth_bs + 2 * n_val_evals * val_bs


def strv_dev():
    """Hyper-parameter selection on development seeds/data only."""
    o = []
    for rho in (0.0, 0.5):
        A = dict(seeds=DEV_SEEDS, data_seed=DEV_DATA_SEED,
                 out="/work/zp70/synthetic_optimizer/results/strv_dev")
        def add_(method, hps, lrs, extra=None, tagf=None):
            for hp in hps:
                for lr in lrs:
                    for sd in A["seeds"]:
                        d = dict(STRV_BASE); d.update(extra or {})
                        t = tagf(hp, lr) if tagf else ""
                        o.append(dict(d, method=method, hp=hp, lr=lr, seed=sd,
                                      data_seed=A["data_seed"], rho=rho,
                                      out=A["out"], tag=f"__rho{rho}_lr{lr:g}{t}"))
        add_("real_only", [dict(real_bs=64)], [3e-4, 1e-3, 3e-3])
        add_("real_only", [dict(real_bs=64)], [1e-3], extra=dict(pool_val=True),
             tagf=lambda h, l: "_pooled")
        add_("real_only", [dict(real_bs=128)], [3e-4, 1e-3, 3e-3],
             tagf=lambda h, l: "_rb128")
        add_("mix", [dict(lam=x) for x in (0.1, 0.25, 0.5, 0.75, 0.9)],
             [3e-4, 1e-3, 3e-3], tagf=lambda h, l: f"_lam{h['lam']}")
        add_("STRV", [dict(lam=0.5)], [3e-4, 1e-3, 3e-3],
             tagf=lambda h, l: "_lam0.5")
        add_("oracle_clean_mix", [dict(lam=x) for x in (0.25, 0.5, 0.75)],
             [3e-4, 1e-3, 3e-3], tagf=lambda h, l: f"_oracle_lam{h['lam']}")
        add_("C2", [dict(lam0=0.5, mode="grad")], [1e-3, 3e-3],
             tagf=lambda h, l: "_C2g")
    return o


def strv_stage1(lrs: Dict[str, float], mix_lam: float, oracle_lam: float = 0.5,
                strv_lam: float = 0.5, seeds=EVAL_SEEDS,
                rhos=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0), n_real=64,
                out="strv_stage1", data_seeds=(EVAL_DATA_SEED,), core_only=False):
    """Phase II: STRV against every control required by section 11.

    Regime chosen from Phase I: n_real=64, where clean synthetic data helps
    (-58%), corrupted synthetic data hurts (+9%), and oracle filtering recovers
    62% of the gap -- i.e. both positive and negative transfer are present and
    there is real headroom to compete for.
    """
    o = []
    # STRV costs 6*64 (real) + 6*16 (synth) + 2*2*64 (two verification forwards)
    # = 736 per step, against 384 for real-only at batch 64.
    u_strv = _flops_unit(64, 16, 64, 2)
    u_real = _flops_unit(64)
    ratio = u_strv / u_real                      # 1.917
    cm_steps = int(round(STRV_BASE["steps"] * ratio))
    cm_bs = int(round(64 * ratio))
    for rho in rhos:
      for ds in data_seeds:
        for s in seeds:
            def A(method, hp, tag, lr=None, **kw):
                d = dict(STRV_BASE); d.update(kw)
                o.append(dict(d, method=method, hp=hp,
                              lr=lr or lrs.get(method, 1e-3), seed=s,
                              data_seed=ds, rho=rho,
                              n_real_train=kw.pop("n_real_train", n_real),
                              out=f"/work/zp70/synthetic_optimizer/results/{out}",
                              tag=f"__{tag}__rho{rho}"
                                  + ("" if ds == EVAL_DATA_SEED else f"__d{ds}")))
            # --- the proposed method and its ablations -------------------- #
            A("STRV", dict(lam=strv_lam), "STRV")
            A("STRV", dict(lam=strv_lam, match_norm=True), "STRV_normmatch")
            A("STRV", dict(lam=strv_lam, src="real"), "STRV_realreal")
            # --- references ------------------------------------------------ #
            A("real_only", dict(real_bs=64), "real_only")
            A("mix", dict(lam=mix_lam), "mix")
            for L in (0.25, 0.5):
                A("mix", dict(lam=L), f"mix_lam{L}")
            A("oracle_clean_mix", dict(lam=oracle_lam), "oracle_clean")
            if core_only:
                continue
            A("pretrain_ft", dict(), "pretrain_ft")
            A("synth_only", dict(), "synth_only", synth_bs=128)
            A("t3_real", dict(), "t3_real")
            A("C2", dict(lam0=0.5, mode="grad"), "C2g")
            # --- compute- and data-matched real-only controls -------------- #
            A("real_only", dict(real_bs=64), "real_cm_steps", steps=cm_steps)
            A("real_only", dict(real_bs=cm_bs), "real_cm_batch", real_bs=cm_bs)
            A("real_only", dict(real_bs=256), "real_bs256", real_bs=256)
            A("real_only", dict(real_bs=64), "real_30k", steps=30_000)
            A("real_only", dict(real_bs=64), "real_pooled", pool_val=True)
            A("C1", dict(cands=["real", "lr_hi", "lr_lo"]), "real_lr_linesearch")
    return o


def strv_stage3(lrs, mix_lam, seeds=(0, 1, 2)):
    """Mechanism sweeps: one variable at a time."""
    o = []
    def A(sub, method, hp, tag, rho, s, **kw):
        d = dict(STRV_BASE); d.update(kw)
        o.append(dict(d, method=method, hp=hp, lr=lrs.get(method, 1e-3), seed=s,
                      data_seed=EVAL_DATA_SEED, rho=rho,
                      out=f"/work/zp70/synthetic_optimizer/results/strv_{sub}",
                      tag=f"__{tag}__rho{rho}"))
    for s in seeds:
        # (a) synthetic batch size: does batch-level verification get more
        #     selective when a minibatch can actually be mostly-good/mostly-bad?
        for bs in (1, 4, 8, 16, 32, 64):
            for rho in (0.25, 0.5):
                A("synthbs", "STRV", dict(lam=0.5), "STRV", rho, s, synth_bs=bs)
                A("synthbs", "mix", dict(lam=mix_lam), "mix", rho, s, synth_bs=bs)
                A("synthbs", "oracle_clean_mix", dict(lam=mix_lam), "oracle_clean",
                  rho, s, synth_bs=bs)
        # (b) mixing coefficient
        for lam in (0.1, 0.25, 0.5, 0.75):
            for rho in (0.25, 0.5):
                A("lam", "STRV", dict(lam=lam), f"STRV_lam{lam}", rho, s)
                A("lam", "mix", dict(lam=lam), f"mix_lam{lam}", rho, s)
        # (c) real-data scarcity
        for n in (16, 32, 64, 128, 256):
            for rho in (0.5,):
                A("scarcity", "real_only", dict(real_bs=64), "real_only", rho, s,
                  n_real_train=n)
                A("scarcity", "real_only", dict(real_bs=64), "real_pooled", rho, s,
                  n_real_train=n, pool_val=True)
                A("scarcity", "mix", dict(lam=mix_lam), "mix", rho, s, n_real_train=n)
                A("scarcity", "STRV", dict(lam=0.5), "STRV", rho, s, n_real_train=n)
                A("scarcity", "oracle_clean_mix", dict(lam=mix_lam), "oracle_clean",
                  rho, s, n_real_train=n)
        # (d) optimization-validation size
        for nv in (16, 32, 64, 128):
            A("valsize", "STRV", dict(lam=0.5), "STRV", 0.5, s, n_real_val=nv,
              val_bs=min(128, nv))
            A("valsize", "real_only", dict(real_bs=64), "real_pooled", 0.5, s,
              n_real_val=nv, pool_val=True)
        # (e) FIXED total real budget (192 points) split between training and
        #     verification -- the honest way to ask whether verification is a
        #     good use of real data.
        for ntr, nv in ((64, 128), (96, 96), (128, 64), (160, 32), (192, 0)):
            if nv > 0:
                A("budget", "STRV", dict(lam=0.5), f"STRV_{ntr}_{nv}", 0.5, s,
                  n_real_train=ntr, n_real_val=nv, val_bs=min(128, nv))
            A("budget", "real_only", dict(real_bs=64), f"real_only_{ntr}", 0.5, s,
              n_real_train=ntr, n_real_val=max(nv, 1))
    return o



# ======================= Phase I: establish the problem ==================== #
P1_BASE = dict(steps=10_000, n_real_train=64, n_real_val=64,
               real_bs=64, synth_bs=128, val_bs=64,
               coverage=8, n_synth=100_000, n_test=100_000, stratified=True,
               eval_every=250, full_eval_every=1000, diag_every=0,
               strv_probe_every=0, device="cuda")

P1_NS = (16, 32, 64, 128)          # scarcity ladder for the transfer experiments
P1_RHOS = (0.0, 0.25, 0.5)
P1_LAMS = (0.25, 0.5, 0.75)


def phase1(seeds=(0, 1, 2), data_seeds=(0,)):
    """Experiments 1-3: real-data scaling, synthetic benefit, synthetic corruption.

    Deliberately NOT a full Cartesian product: the corruption/lambda grid is run
    only on the scarcity ladder, and the real-only controls are run only where
    they are needed as references.
    """
    o = []
    def A(sub, method, hp, tag, s, ds, **kw):
        d = dict(P1_BASE); d.update(kw)
        o.append(dict(d, method=method, hp=hp, lr=kw.pop("lr", 1e-3), seed=s,
                      data_seed=ds,
                      out=f"/work/zp70/synthetic_optimizer/results/p1_{sub}",
                      tag=f"__{tag}"))
    for ds in data_seeds:
        for s in seeds:
            # --- Experiment 1: real-data scaling, with compute controls ------ #
            for n in (16, 32, 64, 128, 256, 100_000):
                A("scaling", "real_only", dict(real_bs=64), f"real{n}_bs64", s, ds,
                  n_real_train=n)
                A("scaling", "real_only", dict(real_bs=256), f"real{n}_bs256", s, ds,
                  n_real_train=n, real_bs=256)
                A("scaling", "real_only", dict(real_bs=64), f"real{n}_bs64_30k", s, ds,
                  n_real_train=n, steps=30_000)
            # pooled: the full 128-point real budget, as a like-for-like control
            A("scaling", "real_only", dict(real_bs=64), "real_pooled128", s, ds,
              n_real_train=64, n_real_val=64, pool_val=True)

            # --- Experiment 3: synthetic-only, clean and corrupted ----------- #
            for rho in P1_RHOS:
                A("transfer", "synth_only", dict(), f"synth_only__rho{rho}", s, ds,
                  rho=rho)

            # --- Experiments 2 and 3: mixing on the scarcity ladder ---------- #
            for n in P1_NS:
                for rho in P1_RHOS:
                    for lam in P1_LAMS:
                        A("transfer", "mix", dict(lam=lam),
                          f"mix_lam{lam}__n{n}__rho{rho}", s, ds,
                          n_real_train=n, rho=rho)
                        if rho > 0:      # at rho=0 oracle filtering == plain mixing
                            A("transfer", "oracle_clean_mix", dict(lam=lam),
                              f"oracle_lam{lam}__n{n}__rho{rho}", s, ds,
                              n_real_train=n, rho=rho)
                    A("transfer", "pretrain_ft", dict(),
                      f"pretrain_ft__n{n}__rho{rho}", s, ds, n_real_train=n, rho=rho)
                    A("transfer", "real_only", dict(real_bs=64),
                      f"real_only__n{n}__rho{rho}", s, ds, n_real_train=n, rho=rho)
    return o



def phase1_bias(seeds=(0, 1, 2)):
    """Experiment 3b: the GOOD synthetic component is itself imperfect.

    With coverage=8 and no shift/scale/skew, q_good is exactly the true
    distribution, so oracle-filtered mixing measures the LARGEST conceivable
    headroom (it is equivalent to abundant real data).  Here the good component
    carries realistic distributional bias, one defect at a time, so the headroom
    can be re-measured under conditions a real teacher would actually have.
    """
    o = []
    DEFECTS = [("clean", {}),
               ("shift0.25", dict(mean_shift=0.25)),
               ("shift0.5", dict(mean_shift=0.5)),
               ("var0.5", dict(var_scale=0.5)),
               ("var2.0", dict(var_scale=2.0)),
               ("skew1.5", dict(weight_skew=1.5)),
               ("skew2.0", dict(weight_skew=2.0)),
               ("cov6", dict(coverage=6)),
               ("cov4", dict(coverage=4))]
    for s in seeds:
        for name, kw in DEFECTS:
            for rho in (0.0, 0.5):
                for meth, hp, tag in [("mix", dict(lam=0.5), "mix"),
                                      ("oracle_clean_mix", dict(lam=0.5), "oracle"),
                                      ("synth_only", dict(), "synth_only")]:
                    if meth == "oracle_clean_mix" and rho == 0.0:
                        continue
                    d = dict(P1_BASE); d.update(kw)
                    o.append(dict(d, method=meth, hp=hp, lr=1e-3, seed=s, data_seed=0,
                                  rho=rho,
                                  out="/work/zp70/synthetic_optimizer/results/p1_bias",
                                  tag=f"__{tag}__{name}__rho{rho}"))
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
    elif which == "strv_dev":
        write("configs/strv_dev.jsonl", strv_dev())
    elif which == "strv_stage1":
        b = json.load(open(sys.argv[2]))
        write("configs/strv_stage1.jsonl",
              strv_stage1(b["lrs"], b["mix_lam"]))
    elif which == "phase1":
        write("configs/p1.jsonl", phase1())
    elif which == "phase1_bias":
        write("configs/p1_bias.jsonl", phase1_bias())
    elif which == "strv_stage2":
        b = json.load(open(sys.argv[2]))
        write("configs/strv_stage2.jsonl",
              strv_stage1(b["lrs"], b["mix_lam"], seeds=[0, 1, 2, 3, 4],
                          rhos=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0)))
    elif which == "strv_stage3":
        b = json.load(open(sys.argv[2]))
        write("configs/strv_stage3.jsonl", strv_stage3(b["lrs"], b["mix_lam"]))
    elif which == "stage3":
        best = json.load(open(sys.argv[2]))
        write("configs/stage3.jsonl", stage3(best))
