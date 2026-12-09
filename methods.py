"""Training methods: baselines and proposed synthetic-as-optimizer methods.

Every method owns its optimiser state and exposes `step()`.  All parameter
perturbations are functional (no in-place mutation), and every forward/backward
pass is counted by source (real / synthetic / validation) so that comparisons
can be reported at matched compute and matched real-data exposure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from models import FlatModel
from objectives import Adam, BatchSampler, FMBatch, fm_loss, grad_of, loss_and_grad


# --------------------------------------------------------------------------- #
@dataclass
class Counters:
    real_fwd: int = 0
    real_grad: int = 0
    synth_fwd: int = 0
    synth_grad: int = 0
    val_fwd: int = 0
    val_grad: int = 0
    steps: int = 0

    def add(self, src: str, n: int, grad: bool):
        setattr(self, f"{src}_{'grad' if grad else 'fwd'}",
                getattr(self, f"{src}_{'grad' if grad else 'fwd'}") + n)

    @property
    def real_exposure(self) -> int:
        return self.real_fwd + self.real_grad + self.val_fwd + self.val_grad

    def flops(self, n_params: int) -> float:
        fwd = self.real_fwd + self.synth_fwd + self.val_fwd
        gr = self.real_grad + self.synth_grad + self.val_grad
        return float(n_params) * (2.0 * fwd + 6.0 * gr)

    def asdict(self):
        return dict(self.__dict__)


class Ctx:
    """Shared training context."""

    def __init__(self, fm: FlatModel, real: BatchSampler, synth: BatchSampler,
                 val: BatchSampler, device="cpu", synth_clean: Optional[BatchSampler] = None):
        self.fm, self.real, self.synth, self.val = fm, real, synth, val
        # diagnostic-only sampler over synthetic points known to be uncorrupted;
        # used ONLY by the oracle_clean_mix reference baseline.
        self.synth_clean = synth_clean
        self.c = Counters()
        self.device = device

    # counted primitives -------------------------------------------------- #
    def g(self, theta: Tensor, b: FMBatch, src: str) -> Tensor:
        self.c.add(src, len(b), True)
        return grad_of(self.fm, theta, b)

    def lg(self, theta: Tensor, b: FMBatch, src: str) -> Tuple[Tensor, Tensor]:
        self.c.add(src, len(b), True)
        return loss_and_grad(self.fm, theta, b)

    def l(self, theta: Tensor, b: FMBatch, src: str) -> Tensor:
        self.c.add(src, len(b), False)
        with torch.no_grad():
            return fm_loss(self.fm, theta, b)


def _nrm(v: Tensor, eps=1e-12) -> Tensor:
    return v / (v.norm() + eps)



def _restrict_t(sampler: BatchSampler, t_hi: float) -> BatchSampler:
    """A sibling sampler over the same data drawing t ~ U(0, t_hi)."""
    if t_hi >= 1.0:
        return sampler
    s = BatchSampler(sampler.data, sampler.bs, 0, sampler.mode, sampler.device,
                     t_lo=0.0, t_hi=t_hi)
    s.gen = sampler.gen          # share the RNG stream: no extra randomness
    return s


def weighted_grad(fm, theta: Tensor, b: FMBatch, w: Tensor) -> Tensor:
    """grad of the w-weighted mean per-sample loss, with w treated as constant.

    This equals sum_i w_i g_i / sum_i w_i without ever materialising per-sample
    gradients, so filtering costs one ordinary backward pass."""
    th = theta.detach().requires_grad_(True)
    per = fm_loss(fm, th, b, reduce="none")
    loss = (w.detach() * per).sum() / (w.sum().detach() + 1e-12)
    (g,) = torch.autograd.grad(loss, th)
    return g


def per_sample_utility(fm, theta: Tensor, b: FMBatch, direction: Tensor) -> Tensor:
    """u_i = direction . grad_theta L_i(theta), all i in ONE jvp (exact)."""
    f = lambda th: fm_loss(fm, th, b, reduce="none")
    _, u = torch.func.jvp(f, (theta,), (direction,))
    return u.detach()


# --------------------------------------------------------------------------- #
class Method:
    name = "base"
    hp: Dict = {}

    def __init__(self, ctx: Ctx, theta0: Tensor, lr: float = 1e-3, **hp):
        self.ctx = ctx
        self.theta = theta0.clone()
        self.lr = lr
        self.hp = dict(hp)
        self.opt = Adam(ctx.fm.dim, lr=lr, device=ctx.device)
        # typical Adam update norm, used as the unit for normalised trial steps
        self.unit = lr * math.sqrt(ctx.fm.dim)

    def step(self, it: int) -> Dict[str, float]:
        raise NotImplementedError

    def extras(self) -> Dict:
        """Per-run aggregates persisted alongside the history (default: none)."""
        return {}

    # convenience
    def _adam(self, g: Tensor, g2: Optional[Tensor] = None, lr=None) -> Tensor:
        d, st = self.opt.propose(g, g2, lr=lr)
        self.opt.commit(st)
        self.theta = self.theta + d
        return d


class RealOnly(Method):
    """Baseline 1 / 6 / 7: plain Adam on real gradients (batch size configurable)."""
    name = "real_only"

    def __init__(self, ctx, theta0, lr=1e-3, real_bs=None, **hp):
        super().__init__(ctx, theta0, lr, real_bs=real_bs, **hp)
        self.real_bs = real_bs

    def step(self, it):
        b = self.ctx.real(self.real_bs)
        loss, g = self.ctx.lg(self.theta, b, "real")
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(), dnorm=d.norm().item())


class SynthOnly(Method):
    """Baseline 2: diagnostic negative control."""
    name = "synth_only"

    def step(self, it):
        b = self.ctx.synth()
        loss, g = self.ctx.lg(self.theta, b, "synth")
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(), dnorm=d.norm().item())


class DirectMix(Method):
    """Baseline 3: g = (1-lam) g_r + lam g_s."""
    name = "mix"

    def step(self, it):
        lam = self.hp["lam"]
        br, bs = self.ctx.real(), self.ctx.synth()
        lr_, gr = self.ctx.lg(self.theta, br, "real")
        gs = self.ctx.g(self.theta, bs, "synth")
        g = (1 - lam) * gr + lam * gs
        d = self._adam(g)
        return dict(train_loss=lr_.item(), gnorm=g.norm().item(), dnorm=d.norm().item(),
                    cos_rs=torch.nn.functional.cosine_similarity(gr, gs, dim=0).item())


class PretrainFinetune(Method):
    """Baseline 4: synthetic pretraining then real fine-tuning."""
    name = "pretrain_ft"

    def __init__(self, ctx, theta0, lr=1e-3, frac=0.5, total_steps=10000,
                 reset_opt=True, **hp):
        super().__init__(ctx, theta0, lr, frac=frac, reset_opt=reset_opt, **hp)
        self.switch = int(frac * total_steps)
        self.reset_opt = reset_opt

    def step(self, it):
        if it < self.switch:
            b = self.ctx.synth(); src = "synth"
        else:
            if it == self.switch and self.reset_opt:
                self.opt = Adam(self.ctx.fm.dim, lr=self.lr, device=self.ctx.device)
            b = self.ctx.real(); src = "real"
        loss, g = self.ctx.lg(self.theta, b, src)
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(), dnorm=d.norm().item(),
                    phase=0.0 if src == "synth" else 1.0)


class T3Real(Method):
    """Baseline 5: real-real T^3 (trial step on half A, gradient on half Q)."""
    name = "t3_real"

    def step(self, it):
        trial = self.hp.get("trial", 1.0) * self.unit
        b = self.ctx.real()
        n = len(b) // 2
        A, Q = b.sub(slice(0, n)), b.sub(slice(n, 2 * n))
        lA, gA = self.ctx.lg(self.theta, A, "real")
        phi = self.theta - trial * _nrm(gA)
        gQ = self.ctx.g(phi, Q, "real")
        g = 0.5 * (gA + gQ)
        d = self._adam(g)
        return dict(train_loss=lA.item(), gnorm=g.norm().item(), dnorm=d.norm().item(),
                    cos_AQ=torch.nn.functional.cosine_similarity(gA, gQ, dim=0).item(),
                    restore_err=(self.theta - (phi + trial * _nrm(gA)) - d).abs().max().item())


class A1SynthTrial(Method):
    """Method A1: synthetic trial step, real gradient at the trial point."""
    name = "A1"

    def step(self, it):
        trial = self.hp.get("trial", 1.0) * self.unit
        bs, br = self.ctx.synth(), self.ctx.real()
        gs = self.ctx.g(self.theta, bs, "synth")
        phi = self.theta - trial * _nrm(gs)
        lr_, gtrial = self.ctx.lg(phi, br, "real")
        d = self._adam(gtrial)
        return dict(train_loss=lr_.item(), gnorm=gtrial.norm().item(), dnorm=d.norm().item())


class A2RealAnchored(Method):
    """Method A2: g = (1-a) g_r(theta) + a g_r(theta - eta*normalize(g_s))."""
    name = "A2"

    def step(self, it):
        a = self.hp.get("alpha", 0.5)
        trial = self.hp.get("trial", 1.0) * self.unit
        same_batch = self.hp.get("same_batch", True)
        bs, br = self.ctx.synth(), self.ctx.real()
        gs = self.ctx.g(self.theta, bs, "synth")
        loss, gr = self.ctx.lg(self.theta, br, "real")
        b2 = br if same_batch else self.ctx.real()
        phi = self.theta - trial * _nrm(gs)
        gr_phi = self.ctx.g(phi, b2, "real")
        g = (1 - a) * gr + a * gr_phi
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(), dnorm=d.norm().item(),
                    cos_grphi=torch.nn.functional.cosine_similarity(gr, gr_phi, dim=0).item())


class A3Curvature(Method):
    """Method A3: synthetic curvature extraction, g = g_r - beta * H_s g_r.

    curv_src: 'synth' (proposed), 'real' (safety control, curvature from a
    second real batch), 'rand' (control: finite difference along a random
    direction, which carries no curvature information about g_r).
    exact: use a true Hessian-vector product instead of the finite difference.
    """
    name = "A3"

    def step(self, it):
        beta = self.hp.get("beta", 0.1)
        eta_scale = self.hp.get("eta", 1.0)
        clip = self.hp.get("clip", 1.0)         # ||beta*c|| <= clip * ||g_r||
        src = self.hp.get("curv_src", "synth")
        exact = self.hp.get("exact", False)
        br = self.ctx.real()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        vec = gr if src != "rand" else torch.randn_like(gr) * gr.norm() / math.sqrt(gr.numel())
        cb = self.ctx.synth() if src == "synth" else self.ctx.real()
        csrc = "synth" if src == "synth" else "real"
        if exact:
            th = self.theta.detach().requires_grad_(True)
            self.ctx.c.add(csrc, 2 * len(cb), True)
            l2 = fm_loss(self.ctx.fm, th, cb)
            (g1,) = torch.autograd.grad(l2, th, create_graph=True)
            (c,) = torch.autograd.grad((g1 * vec.detach()).sum(), th)
            eta_abs = 0.0
        else:
            # displacement norm fixed to eta_scale * unit, identical batch+noise
            eta_abs = eta_scale * self.unit / (vec.norm() + 1e-12)
            g_s0 = self.ctx.g(self.theta, cb, csrc)
            g_s1 = self.ctx.g(self.theta - eta_abs * vec, cb, csrc)
            c = (g_s0 - g_s1) / eta_abs
        if self.hp.get("beta_mode", "abs") == "rel":
            # correction rescaled to have norm beta*||g_r||: isolates the
            # curvature DIRECTION from its (very large) scale
            corr = beta * gr.norm() * c / (c.norm() + 1e-12)
        else:
            corr = beta * c
        cn, gn = corr.norm(), gr.norm()
        if clip is not None and cn > clip * gn:
            corr = corr * (clip * gn / cn)
        g = gr - corr if src != "rand" else gr - corr
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(), dnorm=d.norm().item(),
                    curv_norm=c.norm().item(), corr_ratio=(cn / gn).item(),
                    cos_curv_gr=torch.nn.functional.cosine_similarity(c, gr, dim=0).item(),
                    eta_abs=float(eta_abs))


class B1SynthAdam(Method):
    """Method B1: real first moments, mixed second moments."""
    name = "B1"

    def step(self, it):
        lam = self.hp.get("lam", 0.5)
        br = self.ctx.real()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        if lam > 0:
            bs = self.ctx.synth()
            gs = self.ctx.g(self.theta, bs, "synth")
            g2 = (1 - lam) * gr * gr + lam * gs * gs
        else:
            g2 = None
        d = self._adam(gr, g2)
        return dict(train_loss=loss.item(), gnorm=gr.norm().item(), dnorm=d.norm().item())


class B2CenteredSynth(Method):
    """Method B2: centred synthetic gradient statistics as a preconditioner.

    Maintains EMA mean mu_s and centred second moment var_s of synthetic
    gradients; uses (1-lam) g_r^2 + lam * var_s as the Adam denominator while
    keeping real-only first moments.  Difference from B1 is exactly the removal
    of the squared synthetic *mean* gradient (which carries the distributional
    bias).
    """
    name = "B2"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, beta_s=0.999, match_norm=False, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, beta_s=beta_s, match_norm=match_norm, **hp)
        self.mu = torch.zeros(ctx.fm.dim, device=ctx.device)
        self.var = torch.zeros(ctx.fm.dim, device=ctx.device)
        self.bs_ = beta_s
        self.ns = 0

    def step(self, it):
        lam, mn = self.hp["lam"], self.hp["match_norm"]
        br, bsy = self.ctx.real(), self.ctx.synth()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        gs = self.ctx.g(self.theta, bsy, "synth")
        self.mu = self.bs_ * self.mu + (1 - self.bs_) * gs
        self.ns += 1
        muh = self.mu / (1 - self.bs_ ** self.ns)
        self.var = self.bs_ * self.var + (1 - self.bs_) * (gs - muh).pow(2)
        varh = self.var / (1 - self.bs_ ** self.ns)
        g2 = (1 - lam) * gr * gr + lam * varh
        d, st = self.opt.propose(gr, g2)
        if mn:
            d0, _ = self.opt.propose(gr)
            d = d * (d0.norm() / (d.norm() + 1e-12))
        self.opt.commit(st)
        self.theta = self.theta + d
        return dict(train_loss=loss.item(), gnorm=gr.norm().item(), dnorm=d.norm().item(),
                    var_ratio=(varh.mean() / (gs.pow(2).mean() + 1e-12)).item())


class B3Surrogate(Method):
    """Method B3: gradient-corrected synthetic surrogate with K inner SGD steps.

    b = g_s(theta) - g_r(theta) on the anchor batches; inner objective
    Ls~(phi) = Ls(phi) - b'(phi - theta) with the SAME synthetic batch/noise
    throughout, so the correction is exact at phi = theta and K=1 reproduces
    real SGD exactly.
    """
    name = "B3"

    def __init__(self, ctx, theta0, lr=1e-3, K=4, inner_lr=None, outer="adam",
                 inner_src="synth", **hp):
        super().__init__(ctx, theta0, lr, K=K, inner_lr=inner_lr, outer=outer,
                         inner_src=inner_src, **hp)
        self.K = K
        self.inner_lr = lr if inner_lr is None else inner_lr
        self.outer = outer
        self.isrc = inner_src

    def step(self, it):
        br = self.ctx.real()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        # the inner quadratic model is built from synthetic data (proposed) or
        # from a second real minibatch (control: is it the SYNTHETIC curvature
        # that matters, or just the inner quadratic-model loop?)
        bs = self.ctx.synth() if self.isrc == "synth" else self.ctx.real()
        gs0 = self.ctx.g(self.theta, bs, self.isrc if self.isrc == "synth" else "real")
        b = gs0 - gr
        phi = self.theta
        drift = []
        for k in range(self.K):
            gk = gs0 if k == 0 else self.ctx.g(phi, bs,
                                               "synth" if self.isrc == "synth" else "real")
            gcorr = gk - b
            drift.append(gcorr.norm().item())
            phi = phi - self.inner_lr * gcorr
        if self.outer == "sgd":
            d = phi - self.theta
            self.theta = phi
        else:  # feed the accumulated displacement to Adam as a pseudo-gradient
            pseudo = (self.theta - phi) / (self.K * self.inner_lr)
            d = self._adam(pseudo)
        return dict(train_loss=loss.item(), gnorm=gr.norm().item(), dnorm=d.norm().item(),
                    inner_g0=drift[0], inner_gK=drift[-1],
                    bias_norm=b.norm().item())


class B4ControlVariate(Method):
    """Method B4 (ours): synthetic data as a VARIANCE control variate.

        g = g_r(D_r, z) - lam * [ g_s(D_s, z) - g_s(D_s', z') ]

    where z = (x_0, t) is the flow-matching noise SHARED with the real batch and
    z' is an independent draw.  Both bracket terms are unbiased estimates of the
    same synthetic population gradient, so E[bracket] = 0 EXACTLY for any
    synthetic distribution, however biased: the update is unbiased for the real
    objective by construction.  The variance reduction comes from the fact
    (measured in diagnostics) that most of the real gradient variance is
    generated by the shared noise z rather than by the data sample, so the two
    gradients fluctuate together.

    lam: float, or "auto" for the online optimal lam = cov/var (EMA-estimated).
    """
    name = "B4"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, cv_bs=None, fresh_bs=None,
                 beta_ema=0.99, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, cv_bs=cv_bs, fresh_bs=fresh_bs,
                         beta_ema=beta_ema, **hp)
        self.cov = 0.0
        self.var = 0.0
        self.be = beta_ema
        self.n = 0

    def step(self, it):
        lam = self.hp["lam"]
        cv_bs = self.hp.get("cv_bs") or self.ctx.synth.bs
        br = self.ctx.real()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        # synthetic batch carrying the SAME noise and timesteps as the real batch
        bs_shared = self.ctx.synth(cv_bs)
        k = min(len(br), len(bs_shared))
        shared = FMBatch(bs_shared.x1[:k], br.x0[:k], br.t[:k])
        gs_shared = self.ctx.g(self.theta, shared, "synth")
        fresh_bs = self.hp.get("fresh_bs") or cv_bs
        gs_fresh = self.ctx.g(self.theta, self.ctx.synth(fresh_bs), "synth")
        cv = gs_shared - gs_fresh
        if lam == "auto":
            self.n += 1
            self.cov = self.be * self.cov + (1 - self.be) * (gr * cv).sum().item()
            self.var = self.be * self.var + (1 - self.be) * (cv * cv).sum().item()
            lam_use = max(0.0, min(2.0, self.cov / (self.var + 1e-12)))
        else:
            lam_use = float(lam)
        g = gr - lam_use * cv
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(), dnorm=d.norm().item(),
                    lam=lam_use, cv_norm=cv.norm().item(),
                    cos_gr_cv=torch.nn.functional.cosine_similarity(gr, cv, dim=0).item())


class RealSGD(Method):
    """Matched real-only SGD control for B3."""
    name = "real_sgd"

    def step(self, it):
        K = self.hp.get("K", 1)
        d_tot = torch.zeros_like(self.theta)
        loss0 = None
        for k in range(K):
            br = self.ctx.real()
            loss, gr = self.ctx.lg(self.theta, br, "real")
            if loss0 is None:
                loss0 = loss
            self.theta = self.theta - self.lr * gr
        return dict(train_loss=loss0.item(), gnorm=gr.norm().item(),
                    dnorm=(self.lr * gr).norm().item())


# --------------------------------------------------------------------------- #
#  C-family: validation-guided
# --------------------------------------------------------------------------- #
class C1Select(Method):
    """Method C1: validation-guided candidate selection.

    Candidates are built from a configurable list; each yields (delta, adam
    state).  All are scored on the SAME validation batch (identical noise and
    timesteps).  Only the winner's parameters and optimiser state are
    committed; rejected candidates leave no trace.
    """
    name = "C1"

    CANDS = ["real", "mix25", "mix50", "B1", "A1", "A3", "none"]
    # candidates needing a synthetic gradient
    SYNTH_CANDS = ("mix25", "mix50", "mix75", "B1", "A1", "A3", "B4")

    def __init__(self, ctx, theta0, lr=1e-3, cands=None, match_norm=True,
                 trial=1.0, beta=0.1, lam=0.5, **hp):
        super().__init__(ctx, theta0, lr, cands=cands or self.CANDS,
                         match_norm=match_norm, trial=trial, beta=beta, lam=lam, **hp)
        self.counts = {c: 0 for c in self.hp["cands"]}

    def _build(self):
        trial = self.hp["trial"] * self.unit
        br = self.ctx.real()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        need_s = any(c in self.SYNTH_CANDS for c in self.hp["cands"])
        gs = self.ctx.g(self.theta, self.ctx.synth(), "synth") if need_s else None
        out = {}
        for c in self.hp["cands"]:
            if c == "none":
                out[c] = (torch.zeros_like(self.theta), None)
            elif c == "real":
                out[c] = self.opt.propose(gr)
            elif c == "lr_hi":
                out[c] = self.opt.propose(gr, lr=self.lr * 2)
            elif c == "lr_lo":
                out[c] = self.opt.propose(gr, lr=self.lr * 0.5)
            elif c.startswith("mix"):
                lam = int(c[3:]) / 100.0
                out[c] = self.opt.propose((1 - lam) * gr + lam * gs)
            elif c == "B1":
                lam = self.hp["lam"]
                out[c] = self.opt.propose(gr, (1 - lam) * gr * gr + lam * gs * gs)
            elif c == "B4":
                shared = FMBatch(self.ctx.synth().x1[:len(br)], br.x0, br.t)
                g_sh = self.ctx.g(self.theta, shared, "synth")
                out[c] = self.opt.propose(gr - 0.5 * (g_sh - gs))
            elif c == "A1":
                phi = self.theta - trial * _nrm(gs)
                gt = self.ctx.g(phi, br, "real")
                out[c] = self.opt.propose(gt)
            elif c == "A3":
                eta_abs = self.unit / (gr.norm() + 1e-12)
                bsy = self.ctx.synth()
                g0 = self.ctx.g(self.theta, bsy, "synth")
                g1 = self.ctx.g(self.theta - eta_abs * gr, bsy, "synth")
                cs = (g0 - g1) / eta_abs
                # scale-aware: correction norm = beta * ||g_r|| (the raw
                # curvature action is ~1e4 times larger than the gradient)
                corr = self.hp["beta"] * gr.norm() * cs / (cs.norm() + 1e-12)
                out[c] = self.opt.propose(gr - corr)
            else:
                raise ValueError(c)
        return out, loss, gr

    def step(self, it):
        cands, loss, gr = self._build()
        if self.hp["match_norm"]:
            ref = cands["real"][0].norm() if "real" in cands else None
            if ref is not None:
                cands = {k: ((v[0] * (ref / (v[0].norm() + 1e-12))) if k != "none" else v[0], v[1])
                         for k, v in cands.items()}
        bval = self.ctx.val()
        scores = {}
        for k, (d, _) in cands.items():
            scores[k] = self.ctx.l(self.theta + d, bval, "val").item()
        best = min(scores, key=scores.get)
        self.counts[best] += 1
        d, st = cands[best]
        if st is not None:
            self.opt.commit(st)
        self.theta = self.theta + d
        out = dict(train_loss=loss.item(), dnorm=d.norm().item(), gnorm=gr.norm().item(),
                   sel=float(list(self.hp["cands"]).index(best)))
        for k, v in scores.items():
            out[f"vl_{k}"] = v
        return out


class C2AdaptiveTrust(Method):
    """Method C2: learnable synthetic trust lambda optimised on validation loss.

    lambda = sigmoid(ell); the Adam denominator mixes real and synthetic second
    moments; the virtual parameter update delta(lambda) is differentiable, so
    d L_val(theta + delta(lambda)) / d ell is available by backprop.
    """
    name = "C2"

    def __init__(self, ctx, theta0, lr=1e-3, lam_lr=0.05, lam0=0.5, mode="v", **hp):
        super().__init__(ctx, theta0, lr, lam_lr=lam_lr, lam0=lam0, mode=mode, **hp)
        self.ell = torch.tensor(math.log(lam0 / (1 - lam0)), device=ctx.device)
        self.mlam, self.vlam, self.tlam = 0.0, 0.0, 0

    def _delta(self, gr, gs, lam):
        o = self.opt
        m = o.b1 * o.m + (1 - o.b1) * gr
        if self.hp["mode"] == "v":
            sq = (1 - lam) * gr * gr + lam * gs * gs
            gfirst = m
        else:  # 'g': mix the first moment too (closer to direct mixing)
            sq = gr * gr
            gfirst = o.b1 * o.m + (1 - o.b1) * ((1 - lam) * gr + lam * gs)
        v = o.b2 * o.v + (1 - o.b2) * sq
        t = o.t + 1
        mh = gfirst / (1 - o.b1 ** t)
        vh = v / (1 - o.b2 ** t)
        return -o.lr * mh / (vh.sqrt() + o.eps), dict(m=m, v=v, t=t)

    def step(self, it):
        br, bsy = self.ctx.real(), self.ctx.synth()
        loss, gr = self.ctx.lg(self.theta, br, "real")
        gs = self.ctx.g(self.theta, bsy, "synth")
        ell = self.ell.detach().requires_grad_(True)
        lam = torch.sigmoid(ell)
        d, _ = self._delta(gr, gs, lam)
        bval = self.ctx.val()
        self.ctx.c.add("val", len(bval), True)
        vl = fm_loss(self.ctx.fm, self.theta.detach() + d, bval)
        (gell,) = torch.autograd.grad(vl, ell)
        # Adam on the scalar
        self.tlam += 1
        self.mlam = 0.9 * self.mlam + 0.1 * gell.item()
        self.vlam = 0.999 * self.vlam + 0.001 * gell.item() ** 2
        mh = self.mlam / (1 - 0.9 ** self.tlam)
        vh = self.vlam / (1 - 0.999 ** self.tlam)
        self.ell = self.ell - self.hp["lam_lr"] * mh / (vh ** 0.5 + 1e-8)
        lam_now = torch.sigmoid(self.ell)
        d2, st = self._delta(gr, gs, lam_now.detach())
        self.opt.commit(st)
        self.theta = self.theta + d2.detach()
        return dict(train_loss=loss.item(), dnorm=d2.norm().item(), gnorm=gr.norm().item(),
                    lam=lam_now.item(), val_loss=vl.item(), g_ell=gell.item())


class C3ModeAware(C1Select):
    """Method C3: C1 with a per-mode validation veto (oracle ablation).

    Rejects any synthetic-assisted candidate whose loss on ANY validation mode
    exceeds the real-only candidate's loss on that mode by more than `tol`
    (relative).  Uses mode labels; no other method sees them.
    """
    name = "C3"

    def __init__(self, ctx, theta0, lr=1e-3, tol=0.05, **hp):
        super().__init__(ctx, theta0, lr, tol=tol, **hp)

    def step(self, it):
        cands, loss, gr = self._build()
        if self.hp["match_norm"]:
            ref = cands["real"][0].norm()
            cands = {k: ((v[0] * (ref / (v[0].norm() + 1e-12))) if k != "none" else v[0], v[1])
                     for k, v in cands.items()}
        bval = self.ctx.val()
        assert bval.mode is not None, "C3 needs mode labels on the validation sampler"
        modes = torch.unique(bval.mode)
        per = {}
        for k, (d, _) in cands.items():
            self.ctx.c.add("val", len(bval), False)
            with torch.no_grad():
                pl = fm_loss(self.ctx.fm, self.theta + d, bval, reduce="none")
            per[k] = torch.stack([pl[bval.mode == m].mean() for m in modes])
        tol = self.hp["tol"]
        base = per["real"]
        allowed = []
        for k in cands:
            if k in ("real", "none"):
                allowed.append(k); continue
            if bool((per[k] <= base * (1 + tol) + 1e-8).all()):
                allowed.append(k)
        scores = {k: per[k].mean().item() for k in allowed}
        best = min(scores, key=scores.get)
        self.counts[best] += 1
        d, st = cands[best]
        if st is not None:
            self.opt.commit(st)
        self.theta = self.theta + d
        out = dict(train_loss=loss.item(), dnorm=d.norm().item(), gnorm=gr.norm().item(),
                   sel=float(list(self.hp["cands"]).index(best)),
                   n_allowed=float(len(allowed)))
        for k in cands:
            out[f"vl_{k}"] = per[k].mean().item()
        return out



# --------------------------------------------------------------------------- #
class STRV(Method):
    """Synthetic Trial, Real Verification.

    Two candidates are built from the SAME parameters and the SAME Adam state:

        theta_r' = AdamStep(theta, s, g_r)                     (real-only)
        theta_s' = AdamStep(theta, s, (1-lam) g_r + lam g_s)   (synthetic-assisted)

    Both are scored on ONE real optimization-validation batch (identical
    examples, flow-matching noise and timesteps).  The synthetic-assisted
    candidate is committed iff it wins:

        U = L_C(theta_r') - L_C(theta_s') > 0

    There is deliberately NO "no update" candidate: in the earlier C1
    experiments that option won 53-100% of steps and stalled learning.
    Rejected candidates never touch the persistent optimiser state.

    hp:
      lam        mixing weight for the synthetic gradient (0.5)
      src        'synth' (STRV) or 'real' (Control 2: real-real STRV)
      match_norm scale the synthetic-assisted displacement to the real-only
                 displacement norm, to separate "better direction" from
                 "implicit learning-rate search"
      clean      draw the trial batch from the uncorrupted synthetic subset
                 (oracle reference, not deployable)
    """
    name = "STRV"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, src="synth", match_norm=False,
                 clean=False, real_bs=None, synth_bs=None, val_bs=None,
                 t3="none", alpha=0.0, filt=False, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, src=src, match_norm=match_norm,
                         clean=clean, real_bs=real_bs, synth_bs=synth_bs,
                         val_bs=val_bs, t3=t3, alpha=alpha, filt=filt, **hp)
        self.t3, self.alpha, self.filt = t3, alpha, filt
        self.lam, self.src = lam, src
        self.match_norm, self.clean = match_norm, clean
        self.real_bs, self.synth_bs, self.val_bs = real_bs, synth_bs, val_bs
        self.counts = {"accept": 0, "reject": 0}
        self.probe = None          # set by the driver at diagnostic steps only
        self.val_t_hi = float(self.hp.get("val_t_hi", 1.0))
        self._val = _restrict_t(ctx.val, self.val_t_hi)
        # exact acceptance statistics over EVERY step (not just eval steps)
        self.win = 250
        self.acc_trace: List[float] = []
        self._win_n = self._win_a = 0
        self.NB = 11               # bins of synthetic-minibatch corruption fraction
        self.bad_bins = [[0, 0] for _ in range(self.NB)]   # [accepted, total]
        self.u_hist: List[float] = []

    def _trial_batch(self):
        """Returns (batch, source_tag, bad_fraction).  bad_fraction is a
        DIAGNOSTIC read of the corruption labels; it never affects the update."""
        if self.src == "real":
            return self.ctx.real(self.synth_bs), "real", 0.0
        sampler = self.ctx.synth_clean if self.clean else self.ctx.synth
        b = sampler(self.synth_bs)
        frac = float(b.mode.float().mean()) if b.mode is not None else float("nan")
        return b, "synth", frac

    def step(self, it):
        br = self.ctx.real(self.real_bs)
        loss, gr = self.ctx.lg(self.theta, br, "real")
        bt, src, frac_bad = self._trial_batch()

        # --- T3-style temporary adaptation (alpha=0 reduces to plain STRV) --
        trial = self.alpha * self.unit
        if self.t3 == "real_first" and trial > 0:
            # phi = theta - alpha g_r ; synthetic gradient at the adapted point
            phi = self.theta - trial * _nrm(gr)
            gs = self.ctx.g(phi, bt, src)
            gm = (1 - self.lam) * gr + self.lam * gs
        elif self.t3 == "synth_first" and trial > 0:
            # phi = theta - alpha g_s ; real gradient at the adapted point
            gs = self.ctx.g(self.theta, bt, src)
            phi = self.theta - trial * _nrm(gs)
            gr_t = self.ctx.g(phi, br, "real")
            gm = (1 - self.lam) * gr_t + self.lam * gs
        else:
            gs = self.ctx.g(self.theta, bt, src)
            gm = (1 - self.lam) * gr + self.lam * gs

        if self.filt:
            # per-sample filtering of the synthetic batch against a real
            # verification gradient, before forming the candidate
            bvf = self.ctx.val(self.val_bs)
            gvf = self.ctx.g(self.theta, bvf, "val")
            u = per_sample_utility(self.ctx.fm, self.theta, bt, gvf)
            w = u.clamp_min(0.0)
            if float(w.sum()) <= 0:
                gm = gr
            else:
                self.ctx.c.add(src, len(bt), True)
                gf = weighted_grad(self.ctx.fm, self.theta, bt, w)
                gm = (1 - self.lam) * gr + self.lam * gf

        dr, sr = self.opt.propose(gr)
        ds, ss = self.opt.propose(gm)
        if self.match_norm:
            ds = ds * (dr.norm() / (ds.norm() + 1e-12))

        # ONE validation batch, scored for both candidates: identical examples,
        # identical x0 noise, identical timesteps.
        bv = self._val(self.val_bs)
        Lr = self.ctx.l(self.theta + dr, bv, "val")
        Ls = self.ctx.l(self.theta + ds, bv, "val")
        U = (Lr - Ls).item()
        accept = U > 0

        if self.probe is not None:
            self.probe(self.theta, dr, ds, U, accept, frac_bad)

        self._win_n += 1
        self._win_a += int(accept)
        if self._win_n == self.win:
            self.acc_trace.append(self._win_a / self._win_n)
            self._win_n = self._win_a = 0
        if frac_bad == frac_bad:            # not NaN
            b = min(self.NB - 1, int(round(frac_bad * (self.NB - 1))))
            self.bad_bins[b][0] += int(accept)
            self.bad_bins[b][1] += 1
        self.u_hist.append(U)

        if accept:
            self.counts["accept"] += 1
            self.opt.commit(ss)
            self.theta = self.theta + ds
            d = ds
        else:
            self.counts["reject"] += 1
            self.opt.commit(sr)
            self.theta = self.theta + dr
            d = dr
        return dict(train_loss=loss.item(), gnorm=gr.norm().item(), dnorm=d.norm().item(),
                    U_val=U, accept=float(accept), frac_bad=frac_bad,
                    dnorm_r=dr.norm().item(), dnorm_s=ds.norm().item())

    def extras(self) -> Dict:
        u = torch.tensor(self.u_hist) if self.u_hist else torch.zeros(1)
        return dict(acc_trace=self.acc_trace, acc_window=self.win,
                    bad_bins=self.bad_bins,
                    U_mean=float(u.mean()), U_std=float(u.std()),
                    U_pos_frac=float((u > 0).float().mean()))


class OracleCleanMix(Method):
    """Direct mixing restricted to synthetic samples known to be uncorrupted.

    Diagnostic reference for "what perfect sample-level corruption detection
    would buy", not a deployable method.
    """
    name = "oracle_clean_mix"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, real_bs=None, synth_bs=None, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, real_bs=real_bs,
                         synth_bs=synth_bs, **hp)
        self.lam, self.real_bs, self.synth_bs = lam, real_bs, synth_bs

    def step(self, it):
        br = self.ctx.real(self.real_bs)
        loss, gr = self.ctx.lg(self.theta, br, "real")
        gs = self.ctx.g(self.theta, self.ctx.synth_clean(self.synth_bs), "synth")
        d = self._adam((1 - self.lam) * gr + self.lam * gs)
        return dict(train_loss=loss.item(), gnorm=gr.norm().item(), dnorm=d.norm().item())



class GradFilter(Method):
    """Selective synthetic gradient filtering (spec section 7).

        u_i = g_v . grad L_i(theta)        (one jvp, exact)
        w_i = max(0, u_i)
        g_f = sum_i w_i g_i / sum_i w_i    (one weighted backward)
        update with (1-lam) g_r + lam g_f

    If every weight is zero the real gradient is used unchanged, with no
    rescaling.  `alpha > 0` with `t3=real_first` computes the utilities and the
    filtered gradient at the temporarily adapted point phi = theta - alpha g_r,
    restoring theta before the update.
    """
    name = "grad_filter"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, alpha=0.0, t3="none",
                 real_bs=None, synth_bs=None, val_bs=None, hard=True, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, alpha=alpha, t3=t3,
                         real_bs=real_bs, synth_bs=synth_bs, val_bs=val_bs,
                         hard=hard, **hp)
        self.lam, self.alpha, self.t3 = lam, alpha, t3
        self.real_bs, self.synth_bs, self.val_bs = real_bs, synth_bs, val_bs
        self.hard = hard
        self.kept = []
        self.val_t_hi = float(self.hp.get("val_t_hi", 1.0))
        self._val = _restrict_t(ctx.val, self.val_t_hi)

    def step(self, it):
        br = self.ctx.real(self.real_bs)
        loss, gr = self.ctx.lg(self.theta, br, "real")
        bs = self.ctx.synth(self.synth_bs)
        bv = self._val(self.val_bs)
        gv = self.ctx.g(self.theta, bv, "val")

        phi = self.theta
        if self.t3 == "real_first" and self.alpha > 0:
            phi = self.theta - self.alpha * self.unit * _nrm(gr)

        u = per_sample_utility(self.ctx.fm, phi, bs, gv)
        w = u.clamp_min(0.0) if self.hard else torch.sigmoid(u / (u.std() + 1e-12))
        frac_kept = float((w > 0).float().mean())
        self.kept.append(frac_kept)

        if float(w.sum()) <= 0:
            g = gr                                   # no rescaling, per spec
        else:
            self.ctx.c.add("synth", len(bs), True)
            gf = weighted_grad(self.ctx.fm, phi, bs, w)
            g = (1 - self.lam) * gr + self.lam * gf
        d = self._adam(g)
        fb = float(bs.mode.float().mean()) if bs.mode is not None else float("nan")
        return dict(train_loss=loss.item(), gnorm=g.norm().item(),
                    dnorm=d.norm().item(), frac_kept=frac_kept, frac_bad=fb)

    def extras(self):
        k = torch.tensor(self.kept) if self.kept else torch.zeros(1)
        return dict(frac_kept_mean=float(k.mean()), frac_kept_final=float(k[-100:].mean()))



class T3Mix(Method):
    """Synthetic-first (or real-first) T3 WITHOUT any verification.

        phi   = theta - alpha * unit * ghat_s      (perturbation NORMALIZED,
        g~_r  = grad L_r(phi)                       matching this codebase's
        g_T3  = (1-lam) g~_r + lam g_s              convention; see report)

    The committed update is g_T3 -- no candidate is proposed, scored or
    rejected. alpha=0 reduces EXACTLY to direct mixing, which is the control
    that makes the factorial interpretable.

    `probe_bias=True` records, at diagnostic steps only, the T3 correction
    c = g_T3 - g_mix against the measured synthetic bias.  Diagnostics never
    influence the update.
    """
    name = "t3_mix"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, alpha=3.0, t3="synth_first",
                 real_bs=None, synth_bs=None, raw=False, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, alpha=alpha, t3=t3,
                         real_bs=real_bs, synth_bs=synth_bs, raw=raw, **hp)
        self.lam, self.alpha, self.t3, self.raw = lam, alpha, t3, raw
        self.real_bs, self.synth_bs = real_bs, synth_bs
        self.dnorms, self.cnorms = [], []

    def _delta(self, g):
        """Actual parameter displacement of the trial step."""
        if self.raw:                      # unnormalized: delta = alpha * g
            return self.alpha * g
        return self.alpha * self.unit * _nrm(g)

    def step(self, it):
        br = self.ctx.real(self.real_bs)
        loss, gr = self.ctx.lg(self.theta, br, "real")
        bs = self.ctx.synth(self.synth_bs)
        gs = self.ctx.g(self.theta, bs, "synth")

        if self.alpha == 0.0:
            g = (1 - self.lam) * gr + self.lam * gs          # == direct mixing
            cn = 0.0
        elif self.t3 == "synth_first":
            d = self._delta(gs)
            grt = self.ctx.g(self.theta - d, br, "real")
            g = (1 - self.lam) * grt + self.lam * gs
            cn = float(((1 - self.lam) * (grt - gr)).norm())
            self.dnorms.append(float(d.norm()))
        else:                                                 # real_first
            d = self._delta(gr)
            gst = self.ctx.g(self.theta - d, bs, "synth")
            g = (1 - self.lam) * gr + self.lam * gst
            cn = float((self.lam * (gst - gs)).norm())
            self.dnorms.append(float(d.norm()))
        self.cnorms.append(cn)
        dd = self._adam(g)
        fb = float(bs.mode.float().mean()) if bs.mode is not None else float("nan")
        return dict(train_loss=loss.item(), gnorm=g.norm().item(),
                    dnorm=dd.norm().item(), corr_norm=cn, frac_bad=fb)

    def extras(self):
        d = torch.tensor(self.dnorms) if self.dnorms else torch.zeros(1)
        c = torch.tensor(self.cnorms) if self.cnorms else torch.zeros(1)
        return dict(trial_disp_mean=float(d.mean()), trial_disp_final=float(d[-500:].mean()),
                    corr_norm_mean=float(c.mean()), corr_norm_final=float(c[-500:].mean()))


class DensityMix(Method):
    """Statistical density / distance filtering of the synthetic pool.

    The spec's simple-filtering baseline: score every synthetic sample by how
    close it is to the limited real sample (kNN distance, Gaussian KDE, or a
    fitted isotropic GMM), keep / down-weight the low-score tail, then do plain
    direct mixing against the surviving pool.  Same lambda convention as
    DirectMix: g = (1-lam) g_r + lam g_filtered.

    Scoring and selection see ONLY real_train (+ real_val when use_val), never
    the corruption labels or the true mode centres.  Labels are read once, in
    extras(), to report detection AUROC and the effective corruption rate of
    the kept set -- measurement, not training.

    min_keep_frac implements a rho-agnostic abstention: if a conformally
    calibrated filter rejects all but a tiny sliver of the synthetic pool, the
    pool itself is untrustworthy, so the synthetic term is dropped entirely
    (the method then equals real_only).  No label is needed to see this.
    """
    name = "density_mix"

    def __init__(self, ctx, theta0, lr=1e-3, lam=0.5, score="knn", k=5, h=0.5,
                 gmm_k=8, rule="conformal", tau=0.05, soft=False, temp=0.5,
                 use_val=True, min_keep_frac=0.0, real_bs=None, synth_bs=None, **hp):
        super().__init__(ctx, theta0, lr, lam=lam, score=score, k=k, h=h, gmm_k=gmm_k,
                         rule=rule, tau=tau, soft=soft, temp=temp, use_val=use_val,
                         min_keep_frac=min_keep_frac, real_bs=real_bs,
                         synth_bs=synth_bs, **hp)
        from density_filter import (DensityScorer, WeightedBatchSampler, auroc,
                                    kept_stats, select_weights)
        self.lam, self.real_bs, self.synth_bs = lam, real_bs, synth_bs
        seed = ctx.synth.gen.initial_seed() + 600

        real = ctx.real.data
        val = ctx.val.data if use_val else None
        syn = ctx.synth.data
        with torch.no_grad():
            sc = DensityScorer(real, score=score, k=k, h=h, gmm_k=gmm_k, seed=seed)
            s = sc(syn)
            calib = sc.calib(val) if rule == "conformal" else None
            w, thr = select_weights(s, rule=rule, tau=tau, calib=calib,
                                    soft=soft, temp=temp)

        self.info = dict(score=score, k=k, rule=rule, tau=tau, soft=bool(soft),
                         temp=temp, use_val=bool(use_val), thr=float(thr),
                         h_used=float(sc.h) if score == "kde" else float("nan"),
                         n_calib=0 if calib is None else int(calib.numel()))
        bad = ctx.synth.mode
        if bad is not None:
            self.info["auroc"] = auroc(s, bad)
            self.info.update(kept_stats(w, bad))
        frac_kept = float((w > 0).float().mean())
        self.info["frac_kept_hard"] = frac_kept

        # abstention + empty-set guard
        self.lam_eff = self.lam
        self.abstain = bool(float(w.sum()) <= 0 or frac_kept < min_keep_frac)
        if self.abstain:
            self.lam_eff = 0.0
            self.fsynth = None
        else:
            self.fsynth = WeightedBatchSampler(syn, w, ctx.synth.bs, seed,
                                               mode=bad, device=ctx.device)
        self.info["abstain"] = self.abstain
        self.info["lam_eff"] = self.lam_eff
        self.fbad: List[float] = []

    def step(self, it):
        br = self.ctx.real(self.real_bs)
        loss, gr = self.ctx.lg(self.theta, br, "real")
        if self.lam_eff <= 0.0:
            g = gr
            fb = float("nan")
        else:
            bs = self.fsynth(self.synth_bs)
            gs = self.ctx.g(self.theta, bs, "synth")
            g = (1 - self.lam_eff) * gr + self.lam_eff * gs
            fb = float(bs.mode.float().mean()) if bs.mode is not None else float("nan")
            self.fbad.append(fb)
        d = self._adam(g)
        return dict(train_loss=loss.item(), gnorm=g.norm().item(),
                    dnorm=d.norm().item(), frac_bad=fb)

    def extras(self):
        out = dict(self.info)
        if self.fbad:
            t = torch.tensor(self.fbad)
            out["batch_frac_bad_mean"] = float(t.mean())
        return out


REGISTRY: Dict[str, type] = {
    "real_only": RealOnly,
    "synth_only": SynthOnly,
    "mix": DirectMix,
    "pretrain_ft": PretrainFinetune,
    "t3_real": T3Real,
    "A1": A1SynthTrial,
    "A2": A2RealAnchored,
    "A3": A3Curvature,
    "B1": B1SynthAdam,
    "B2": B2CenteredSynth,
    "B3": B3Surrogate,
    "B4": B4ControlVariate,
    "real_sgd": RealSGD,
    "C1": C1Select,
    "C2": C2AdaptiveTrust,
    "C3": C3ModeAware,
    "STRV": STRV,
    "oracle_clean_mix": OracleCleanMix,
    "grad_filter": GradFilter,
    "t3_mix": T3Mix,
    "density_mix": DensityMix,
}
