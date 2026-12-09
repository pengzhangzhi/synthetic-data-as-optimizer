"""Parallel runner: executes a JSONL file of configs across GPUs/CPU workers."""
from __future__ import annotations
import json, os, sys, time, traceback
import multiprocessing as mp


def _init(ngpu, counter):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    if ngpu > 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank % ngpu)
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)


def _work(cfgd):
    import torch
    from train import Config, run
    try:
        t0 = time.time()
        cfg = Config(**cfgd)
        # n_real_train and data_seed MUST be in the path: without them a
        # size-scaling or independent-draw run silently collides with the main
        # grid and skip-if-exists drops it entirely.
        out = os.path.join(cfg.out, f"{cfg.method}{cfg.tag}"
                           f"_n{cfg.n_real_train}_d{cfg.data_seed}_s{cfg.seed}.json")
        if os.path.exists(out) and os.environ.get("SKIP_DONE", "1") == "1":
            return (cfg.method + cfg.tag, cfg.seed, "skipped", 0.0)
        r = run(cfg, verbose=False)
        return (cfg.method + cfg.tag, cfg.seed, f"ex={r['final']['excess_risk']:.4f}",
                time.time() - t0)
    except Exception as e:
        return (cfgd.get("method", "?") + cfgd.get("tag", ""), cfgd.get("seed", -1),
                "ERROR " + "".join(traceback.format_exception_only(type(e), e)).strip(), 0.0)


def main():
    path, nworkers = sys.argv[1], int(sys.argv[2])
    cfgs = [json.loads(l) for l in open(path) if l.strip()]
    try:
        import torch
        ngpu = torch.cuda.device_count()
    except Exception:
        ngpu = 0
    print(f"{len(cfgs)} runs, {nworkers} workers, {ngpu} gpus", flush=True)
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    t0 = time.time()
    done = 0
    with ctx.Pool(nworkers, initializer=_init, initargs=(ngpu, counter)) as pool:
        for name, seed, msg, dt in pool.imap_unordered(_work, cfgs, chunksize=1):
            done += 1
            print(f"[{done}/{len(cfgs)} {time.time()-t0:7.1f}s] {name} s{seed}: {msg} "
                  f"({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
