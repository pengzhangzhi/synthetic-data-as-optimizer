"""Teacher-generated synthetic data (Stage-3 secondary experiment).

A flow-matching teacher is trained on the SAME real training set, then sampled
to produce the synthetic pool.  This distinguishes "access to external
distributional knowledge" (the hand-built oracle mixture, which knows the true
mode locations) from "self-generated data" (which cannot contain information
the real sample does not already carry).
"""
from __future__ import annotations
import hashlib, json, os
import torch

CACHE = "/work/zp70/synthetic_optimizer/results/_teacher_cache"


def teacher_synthetic(cfg, data, dev, steps=4000, lr=1e-3, bs=128, heun_steps=50,
                      teacher_seed=777):
    from evaluate import heun_sample
    from methods import Ctx, RealOnly
    from models import make_model
    from objectives import BatchSampler

    key = json.dumps(dict(ds=cfg.data_seed, n=cfg.n_real_train, strat=cfg.stratified,
                          steps=steps, lr=lr, bs=bs, ns=cfg.n_synth,
                          ts=teacher_seed, hidden=cfg.hidden, depth=cfg.depth),
                     sort_keys=True)
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"teacher_{h}.pt")
    if os.path.exists(path):
        return torch.load(path, map_location=dev)["x"].to(dev)

    fm = make_model(cfg.hidden, cfg.depth, device=dev)
    rs = BatchSampler(data.real_train, bs, 9000 + teacher_seed, data.real_train_mode, dev)
    ctx = Ctx(fm, rs, rs, rs, device=dev)
    m = RealOnly(ctx, fm.init(teacher_seed), lr=lr)
    for i in range(steps):
        m.step(i)
    g = torch.Generator(device=dev).manual_seed(teacher_seed + 1)
    x = heun_sample(fm, m.theta, cfg.n_synth, heun_steps, g, device=dev)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(dict(x=x.cpu(), key=key), tmp)
    os.replace(tmp, path)   # atomic: workers may race on the same cache entry
    return x
