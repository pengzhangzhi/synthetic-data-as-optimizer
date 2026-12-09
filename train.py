"""Single-run training driver."""
from __future__ import annotations

import argparse, json, math, os, time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch

from datasets import build_data
from diagnostics import Diagnostics
from evaluate import Evaluator
from methods import REGISTRY, Ctx
from models import make_model
from objectives import BatchSampler


@dataclass
class Config:
    method: str = "real_only"
    hp: Dict = field(default_factory=dict)
    lr: float = 1e-3
    steps: int = 10_000
    real_bs: int = 128
    synth_bs: int = 128
    val_bs: int = 128
    seed: int = 0
    data_seed: int = 0
    hidden: int = 128
    depth: int = 3
    # data
    n_real_train: int = 64
    n_real_val: int = 64
    n_synth: int = 100_000
    n_test: int = 100_000
    stratified: bool = True
    coverage: int = 8
    mean_shift: float = 0.0
    var_scale: float = 1.0
    weight_skew: float = 1.0
    rho: float = 0.0                   # synthetic corruption rate
    gaps: tuple = (4, 5, 6)            # which inter-mode gaps hold hallucinated modes
    strv_probe_every: int = 500        # U_val vs U_pop diagnostic cadence (0 = off)
    n_probe: int = 20_000              # samples for the population-utility estimate
    synth_source: str = "oracle"       # or "teacher"
    teacher_ckpt: str = ""
    # eval
    eval_every: int = 250
    full_eval_every: int = 1000
    diag_every: int = 2000
    heun_steps: int = 50
    pool_val: bool = False             # Baseline 7: pool val into train
    device: str = "cuda"
    out: str = "results/dev"
    tag: str = ""


def make_run(cfg: Config):
    dev = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(cfg.seed)
    data = build_data(data_seed=cfg.data_seed, n_real_train=cfg.n_real_train,
                      n_real_val=cfg.n_real_val, n_synth=cfg.n_synth, n_test=cfg.n_test,
                      stratified=cfg.stratified, device=dev, coverage=cfg.coverage,
                      mean_shift=cfg.mean_shift, var_scale=cfg.var_scale,
                      weight_skew=cfg.weight_skew, rho=cfg.rho, gaps=tuple(cfg.gaps))
    if cfg.synth_source == "teacher":
        from teacher import teacher_synthetic
        data.synth_train = teacher_synthetic(cfg, data, dev)
    fm = make_model(cfg.hidden, cfg.depth, device=dev)
    theta0 = fm.init(cfg.seed)

    real_data = data.real_train
    real_mode = data.real_train_mode
    if cfg.pool_val:
        real_data = torch.cat([data.real_train, data.real_val], 0)
        real_mode = torch.cat([data.real_train_mode, data.real_val_mode], 0)

    # independent RNG streams per source, seeded identically across methods so
    # that methods see the same batch sequences wherever they consume the same
    # number of batches.
    rs = BatchSampler(real_data, cfg.real_bs, 1000 + cfg.seed, real_mode, dev)
    # the synthetic sampler carries the corruption label as its `mode` field so
    # that per-minibatch corruption can be READ for diagnostics; no method uses
    # it to decide anything (STRV only records it).
    ss = BatchSampler(data.synth_train, cfg.synth_bs, 2000 + cfg.seed,
                      data.synth_train_bad, dev)
    vs = BatchSampler(data.real_val, cfg.val_bs, 3000 + cfg.seed, data.real_val_mode, dev)
    clean = None
    if data.synth_train_bad is not None and bool((~data.synth_train_bad).any()):
        keep = ~data.synth_train_bad
        clean = BatchSampler(data.synth_train[keep], cfg.synth_bs, 2500 + cfg.seed,
                             data.synth_train_bad[keep], dev)
    ctx = Ctx(fm, rs, ss, vs, device=dev, synth_clean=clean)

    hp = dict(cfg.hp)
    if cfg.method == "pretrain_ft":
        hp.setdefault("total_steps", cfg.steps)
    method = REGISTRY[cfg.method](ctx, theta0, lr=cfg.lr, **hp)

    ev = Evaluator(fm, data.real_gmm, data.synth_gmm, data.test, data.missing_modes,
                   halluc=data.halluc, heun_steps=cfg.heun_steps, device=dev)
    dg = Diagnostics(fm, data, bs=cfg.real_bs, device=dev)
    return dev, data, fm, ctx, method, ev, dg


def run(cfg: Config, verbose: bool = True) -> Dict:
    dev, data, fm, ctx, method, ev, dg = make_run(cfg)
    hist: List[Dict] = []
    diag: List[Dict] = []
    probes: List[Dict] = []

    # STRV verifier diagnostic.  The population utility is computed OUTSIDE the
    # training decision (the probe is called after both candidates exist and
    # only records); it never reaches the method.  Counters are not incremented
    # because this is measurement, not training compute.
    def _probe(theta, dr, ds, U_val, accept, frac_bad):
        with torch.no_grad():
            Rr = ev.quick(theta + dr)["excess_risk"]
            Rs = ev.quick(theta + ds)["excess_risk"]
        probes.append(dict(step=ctx.c.steps + 1, U_val=U_val, U_pop=Rr - Rs,
                           accept=bool(accept), frac_bad=frac_bad,
                           dnorm_r=dr.norm().item(), dnorm_s=ds.norm().item(),
                           R_real=Rr, R_synth=Rs))
    t0 = time.time()
    prev = method.theta.clone()
    best = dict(excess_risk=float("inf"), step=-1)
    use_probe = hasattr(method, "probe") and cfg.strv_probe_every > 0
    for it in range(cfg.steps):
        if use_probe:
            method.probe = _probe if ((it + 1) % cfg.strv_probe_every == 0) else None
        log = method.step(it)
        ctx.c.steps = it + 1
        do_eval = (it + 1) % cfg.eval_every == 0 or it == 0
        do_full = (it + 1) % cfg.full_eval_every == 0 or it == cfg.steps - 1
        if do_eval or do_full:
            m = ev.full(method.theta) if do_full else ev.quick(method.theta)
            rec = dict(step=it + 1, wall=time.time() - t0,
                       flops=ctx.c.flops(fm.dim), real_exposure=ctx.c.real_exposure,
                       **{k: v for k, v in log.items() if isinstance(v, float)}, **m)
            hist.append(rec)
            if m["excess_risk"] < best["excess_risk"]:
                best = dict(excess_risk=m["excess_risk"], step=it + 1)
            if verbose and do_full:
                print(f"[{cfg.method}{cfg.tag} s{cfg.seed}] step {it+1} "
                      f"ex={m['excess_risk']:.4f} fm={m['test_fm']:.4f} "
                      f"swd={m.get('swd', float('nan')):.4f} "
                      f"tv={m.get('mode_tv', float('nan')):.3f} "
                      f"mm={m.get('missing_mode_mass', float('nan')):.4f}", flush=True)
        if cfg.diag_every and ((it + 1) % cfg.diag_every == 0 or it == 0):
            d = dg.report(method.theta, delta=method.theta - prev)
            d["step"] = it + 1
            d.update({f"pm_{k}": v for k, v in
                      dg.per_mode_loss(method.theta, data.real_val, data.real_val_mode).items()})
            diag.append(d)
        prev = method.theta.clone()

    final = ev.full(method.theta)
    final.update(ev.oracle_reference())
    final.update(ev.per_mode_test_loss(method.theta, data.test_mode))
    res = dict(config=asdict(cfg), final=final, history=hist, diagnostics=diag,
               probes=probes,
               counters=ctx.c.asdict(), flops=ctx.c.flops(fm.dim),
               wall=time.time() - t0, n_params=fm.dim,
               best_excess=best,
               selection_counts=getattr(method, "counts", None),
               extras=method.extras(),
               covered=data.covered_modes.tolist(), missing=data.missing_modes.tolist())
    os.makedirs(cfg.out, exist_ok=True)
    name = (f"{cfg.method}{cfg.tag}"
            f"_n{cfg.n_real_train}_d{cfg.data_seed}_s{cfg.seed}")
    with open(os.path.join(cfg.out, name + ".json"), "w") as f:
        json.dump(res, f)
    torch.save(dict(theta=method.theta.cpu(), config=asdict(cfg)),
               os.path.join(cfg.out, name + ".pt"))
    if verbose:
        print(f"DONE {name}: excess={final['excess_risk']:.4f} tv={final['mode_tv']:.3f} "
              f"mm={final['missing_mode_mass']:.4f} swd={final['swd']:.4f} "
              f"flops={res['flops']:.3e} wall={res['wall']:.1f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, default="", help="JSON dict of Config fields")
    for k, v in asdict(Config()).items():
        if k == "hp":
            ap.add_argument("--hp", type=str, default="{}")
        elif isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"),
                            default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    d = {k: v for k, v in vars(a).items() if k != "json"}
    d["hp"] = json.loads(d["hp"])
    if a.json:
        d.update(json.loads(a.json))
        if isinstance(d.get("hp"), str):
            d["hp"] = json.loads(d["hp"])
    run(Config(**d))


if __name__ == "__main__":
    main()
