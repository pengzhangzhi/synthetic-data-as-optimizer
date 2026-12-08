"""Stage-0 checks for STRV.  Every check is bit-exact or a hard inequality."""
from __future__ import annotations
import json, math, os, sys
import torch

from datasets import build_data, halluc_centers
from evaluate import mode_stats, heun_sample
from methods import Ctx, REGISTRY
from models import make_model
from objectives import Adam, BatchSampler
from train import Config, make_run, run

OUT = "results/_sanity_strv"
ok = lambda b: "PASS" if b else "FAIL"
R = {}


def c1_distributions():
    """Visualise real / good-synthetic / corrupted-synthetic, and check geometry."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = torch.Generator().manual_seed(0)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), layout="constrained")
    for i, rho in enumerate([None, 0.0, 0.25, 1.0]):
        d = build_data(n_real_train=64, n_synth=20000, n_test=20000,
                       rho=0.0 if rho is None else rho)
        if rho is None:
            x = d.test[:20000]; ttl = "real population"
            ax[i].scatter(*x.T, s=1, alpha=.2, c="k")
        else:
            x = d.synth_train[:20000]
            bad = d.synth_train_bad[:20000]
            ax[i].scatter(*x[~bad].T, s=1, alpha=.2, c="tab:blue", label="good")
            if bad.any():
                ax[i].scatter(*x[bad].T, s=1, alpha=.2, c="tab:red", label="hallucinated")
            ttl = f"synthetic rho={rho}"
            ax[i].legend(fontsize=6, markerscale=4)
        ax[i].set_title(ttl, fontsize=8)
        ax[i].set_xlim(-6, 6); ax[i].set_ylim(-6, 6); ax[i].set_aspect("equal")
    os.makedirs("results/figs_strv", exist_ok=True)
    fig.savefig("results/figs_strv/figA_distributions.png", dpi=130); plt.close(fig)

    d = build_data(n_real_train=64, n_synth=200, n_test=200, rho=0.25)
    hc, tc = d.halluc, d.real_gmm.centers
    dmin = torch.cdist(hc, tc).min().item()
    dhh = torch.cdist(hc, hc).fill_diagonal_(9).min().item()
    # scored partition on real samples: hallucination floor must be tiny
    xr, _ = d.real_gmm.sample(40000, torch.Generator().manual_seed(1))
    m = mode_stats(xr, tc, hc)
    part = m["halluc_mass"] + m["off_rate"] + sum(m["mode_probs"])
    R["c1"] = dict(min_halluc_true=dmin, min_halluc_halluc=dhh,
                   halluc_floor_on_real=m["halluc_mass"], partition_sums_to=part)
    print(f"  halluc->true {dmin:.4f} ({dmin/0.3:.1f} sigma), halluc->halluc {dhh:.4f}")
    print(f"  hallucination floor on REAL samples {m['halluc_mass']:.5f}; "
          f"partition sums to {part:.6f}")
    return dmin > 1.5 and dhh > 3.0 and m["halluc_mass"] < 0.01 and abs(part - 1) < 1e-6


def c2_synth_only_hallucinates():
    """Synthetic-only training must put mass on the hallucinated modes."""
    out = {}
    for rho in (0.0, 0.5):
        r = run(Config(method="synth_only", hp=dict(), n_real_train=64, real_bs=64,
                       synth_bs=128, rho=rho, steps=3000, eval_every=3000,
                       full_eval_every=3000, diag_every=0, device=DEV, out=OUT,
                       tag=f"__c2_rho{rho}"), verbose=False)
        out[rho] = r["final"]["halluc_mass"]
    R["c2"] = out
    print(f"  synth-only hallucination mass: rho=0 {out[0.0]:.4f}  rho=0.5 {out[0.5]:.4f}")
    return out[0.5] > 0.2 and out[0.0] < 0.02


def c3_mixing_transfers():
    """Direct mixing must transfer hallucinated mass into the student."""
    out = {}
    for rho in (0.0, 0.5):
        r = run(Config(method="mix", hp=dict(lam=0.5), n_real_train=64, real_bs=64,
                       synth_bs=128, rho=rho, steps=3000, eval_every=3000,
                       full_eval_every=3000, diag_every=0, device=DEV, out=OUT,
                       tag=f"__c3_rho{rho}"), verbose=False)
        out[rho] = r["final"]["halluc_mass"]
    R["c3"] = out
    print(f"  mixing hallucination mass: rho=0 {out[0.0]:.4f}  rho=0.5 {out[0.5]:.4f}")
    return out[0.5] > out[0.0] + 0.05


def c4_virtual_adam():
    """propose()+commit() must equal an ordinary Adam trajectory, bit-exactly."""
    torch.manual_seed(0)
    dim = 97
    a1, a2 = Adam(dim, lr=1e-3), Adam(dim, lr=1e-3)
    th1 = torch.randn(dim); th2 = th1.clone()
    worst = 0.0
    for _ in range(50):
        g = torch.randn(dim)
        d1, s1 = a1.propose(g); a1.commit(s1); th1 = th1 + d1
        # a2: propose a decoy first, never commit it
        a2.propose(torch.randn(dim) * 7)
        d2, s2 = a2.propose(g); a2.commit(s2); th2 = th2 + d2
        worst = max(worst, (th1 - th2).abs().max().item())
    R["c4"] = dict(max_abs_diff=worst)
    print(f"  max |theta_ordinary - theta_after_decoy_proposals| = {worst:.3e}")
    return worst == 0.0


def c5_rejected_leaves_no_trace():
    """Forced rejection must be bit-identical to real-only; forced acceptance
    bit-identical to direct mixing.  Together these say the candidate machinery
    leaves no trace on parameters or optimiser state either way.

    The verdict is forced by stubbing the validation loss (alternating 0/1 or
    1/0), which is the only quantity STRV uses to decide.
    """
    import methods as M
    # DirectMix takes its batch sizes from the Config, not from hp, so the
    # comparison must set synth_bs at the Config level for both methods.
    base = dict(n_real_train=64, real_bs=64, synth_bs=16, val_bs=128, rho=0.5,
                steps=150, eval_every=150, full_eval_every=150, diag_every=0,
                strv_probe_every=0, device=DEV, out=OUT)
    real_l = M.Ctx.l

    def stub(verdict):
        box = {"i": 0}
        def l(self, theta, b, src):
            if src != "val":
                return real_l(self, theta, b, src)
            self.c.add(src, len(b), False)
            box["i"] += 1
            first = box["i"] % 2 == 1          # first call = real candidate
            # reject: L_real < L_synth ; accept: L_real > L_synth
            return torch.tensor(0.0 if (first == (verdict == "reject")) else 1.0,
                                device=theta.device)
        return l

    res = {}
    for verdict, ref_method, ref_hp in [("reject", "real_only", dict(real_bs=64)),
                                        ("accept", "mix", dict(lam=0.5))]:
        M.Ctx.l = stub(verdict)
        try:
            run(Config(method="STRV", hp=dict(lam=0.5),
                       tag=f"__c5_{verdict}", **base), verbose=False)
        finally:
            M.Ctx.l = real_l
        run(Config(method=ref_method, hp=ref_hp, tag=f"__c5_ref_{verdict}", **base),
            verbose=False)
        ta = torch.load(os.path.join(OUT, f"STRV__c5_{verdict}_s0.pt"))["theta"]
        tb = torch.load(os.path.join(OUT, f"{ref_method}__c5_ref_{verdict}_s0.pt"))["theta"]
        res[verdict] = (ta - tb).abs().max().item()
        print(f"  forced {verdict}: max |theta_STRV - theta_{ref_method}| = "
              f"{res[verdict]:.3e}")
    R["c5"] = res
    return res["reject"] == 0.0 and res["accept"] == 0.0


def c6_lam0_equals_real_only():
    """STRV with lam=0 must reproduce real-only Adam bit-exactly."""
    base = dict(n_real_train=64, real_bs=64, val_bs=128, rho=0.5, steps=200,
                eval_every=200, full_eval_every=200, diag_every=0,
                strv_probe_every=0, device=DEV, out=OUT)
    a = run(Config(method="STRV", hp=dict(lam=0.0, synth_bs=16), tag="__c6_strv",
                   **base), verbose=False)
    b = run(Config(method="real_only", hp=dict(real_bs=64), tag="__c6_real",
                   **base), verbose=False)
    ta = torch.load(os.path.join(OUT, "STRV__c6_strv_s0.pt"))["theta"]
    tb = torch.load(os.path.join(OUT, "real_only__c6_real_s0.pt"))["theta"]
    d = (ta - tb).abs().max().item()
    acc = a["selection_counts"]["accept"]
    R["c6"] = dict(max_abs_diff=d, accepts=acc,
                   excess_strv=a["final"]["excess_risk"],
                   excess_real=b["final"]["excess_risk"])
    print(f"  max |theta_STRV(lam=0) - theta_real_only| = {d:.3e}; accepts = {acc}")
    return d == 0.0 and acc == 0


def c7_validation_determinism():
    """Repeated evaluation of identical inputs must be bit-identical."""
    cfg = Config(method="STRV", hp=dict(lam=0.5, synth_bs=16), n_real_train=64,
                 real_bs=64, val_bs=128, rho=0.5, steps=1, device=DEV, out=OUT)
    dev, data, fm, ctx, method, ev, dg = make_run(cfg)
    bv = ctx.val(128)
    vals = [ctx.l(method.theta, bv, "val").item() for _ in range(10)]
    d = max(vals) - min(vals)
    R["c7"] = dict(spread=d)
    print(f"  spread over 10 identical validation evaluations = {d:.3e}")
    return d == 0.0


def c8_labels_never_used():
    """The update must not depend on the corruption labels.

    Run STRV twice from the same seed, once with the labels as generated and
    once with them randomly permuted.  The trajectory must be bit-identical;
    only the recorded `frac_bad` diagnostic may differ.
    """
    import datasets as D
    base = dict(n_real_train=64, real_bs=64, val_bs=128, rho=0.5, steps=200,
                eval_every=200, full_eval_every=200, diag_every=0,
                strv_probe_every=0, device=DEV, out=OUT)
    a = run(Config(method="STRV", hp=dict(lam=0.5, synth_bs=16), tag="__c8_a", **base),
            verbose=False)
    orig = D.build_data
    def scrambled(*args, **kw):
        d = orig(*args, **kw)
        if d.synth_train_bad is not None:
            g = torch.Generator(device=d.synth_train_bad.device).manual_seed(999)
            perm = torch.randperm(d.synth_train_bad.shape[0], generator=g,
                                  device=d.synth_train_bad.device)
            d.synth_train_bad = d.synth_train_bad[perm]
        return d
    import train as T
    T.build_data = scrambled
    try:
        b = run(Config(method="STRV", hp=dict(lam=0.5, synth_bs=16), tag="__c8_b", **base),
                verbose=False)
    finally:
        T.build_data = orig
    ta = torch.load(os.path.join(OUT, "STRV__c8_a_s0.pt"))["theta"]
    tb = torch.load(os.path.join(OUT, "STRV__c8_b_s0.pt"))["theta"]
    d = (ta - tb).abs().max().item()
    same_acc = a["selection_counts"] == b["selection_counts"]
    R["c8"] = dict(max_abs_diff=d, same_accept_counts=same_acc)
    print(f"  labels permuted: max |dtheta| = {d:.3e}, accept counts identical: {same_acc}")
    return d == 0.0 and same_acc


if __name__ == "__main__":
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    checks = [("c1 distributions + partition", c1_distributions),
              ("c2 synth-only hallucinates", c2_synth_only_hallucinates),
              ("c3 mixing transfers hallucination", c3_mixing_transfers),
              ("c4 virtual Adam == ordinary Adam", c4_virtual_adam),
              ("c5 rejected leaves no trace", c5_rejected_leaves_no_trace),
              ("c6 STRV(lam=0) == real-only", c6_lam0_equals_real_only),
              ("c7 validation determinism", c7_validation_determinism),
              ("c8 labels never used", c8_labels_never_used)]
    allok = True
    for name, fn in checks:
        print(f"[{name}]")
        try:
            good = bool(fn())
        except Exception as e:
            import traceback; traceback.print_exc(); good = False
        print(f"  -> {ok(good)}\n")
        allok &= good
    json.dump(R, open(os.path.join(OUT, "sanity.json"), "w"), indent=1, default=str)
    print("ALL CHECKS", ok(allok))
    sys.exit(0 if allok else 1)
