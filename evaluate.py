"""Evaluation: Heun sampling and metrics.

Thresholds are fixed here, BEFORE any method ranking:
  * a generated sample is OFF-MANIFOLD if its distance to the nearest true mode
    centre exceeds 4 sigma = 1.2;
  * a mode counts as RECOVERED if its probability mass is at least half the
    uniform share, i.e. >= 0.5/8 = 0.0625.
Off-manifold samples are excluded from mode assignment and reported separately
so they cannot inflate mode coverage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor

from datasets import GMM
from models import FlatModel
from objectives import FMBatch, excess_risk, fm_loss, v_star

OFF_MANIFOLD_R = 1.2          # 4 * sigma
MODE_RECOVERED_FRAC = 0.5     # of the uniform share


@torch.no_grad()
def heun_sample(fm: FlatModel, theta: Tensor, n: int, steps: int,
                gen: torch.Generator, device="cpu", x0: Optional[Tensor] = None) -> Tensor:
    x = torch.randn(n, 2, generator=gen, device=device) if x0 is None else x0.clone()
    h = 1.0 / steps
    for k in range(steps):
        t0 = torch.full((x.shape[0],), k * h, device=device)
        t1 = torch.full((x.shape[0],), (k + 1) * h, device=device)
        v0 = fm.forward(theta, x, t0)
        xe = x + h * v0
        v1 = fm.forward(theta, xe, t1)
        x = x + 0.5 * h * (v0 + v1)
    return x


@torch.no_grad()
def sliced_wasserstein(a: Tensor, b: Tensor, n_proj: int = 256,
                       gen: Optional[torch.Generator] = None) -> float:
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    d = a.shape[1]
    th = torch.randn(d, n_proj, generator=gen, device=a.device)
    th = th / th.norm(dim=0, keepdim=True)
    pa = (a @ th).sort(dim=0).values
    pb = (b @ th).sort(dim=0).values
    return (pa - pb).abs().mean().item()


@torch.no_grad()
def mode_stats(x: Tensor, centers: Tensor,
               halluc: Optional[Tensor] = None) -> Dict:
    """Assign each generated sample to the nearest centre among the K true modes
    and (if given) the B hallucinated modes; samples farther than
    OFF_MANIFOLD_R from every centre are off-manifold.

    True-mode, hallucinated-mode and off-manifold assignments are therefore
    mutually exclusive and exhaustive by construction (nearest-centre Voronoi
    + one distance threshold), so the three masses sum to 1.
    """
    K = centers.shape[0]
    all_c = centers if halluc is None else torch.cat([centers, halluc], 0)
    d = (x[:, None, :] - all_c[None]).norm(dim=-1)       # (N, K+B)
    dmin, am = d.min(dim=1)
    off = dmin > OFF_MANIFOLD_R
    N = x.shape[0]
    counts = torch.zeros(all_c.shape[0], device=x.device)
    on = ~off
    if on.any():
        counts.scatter_add_(0, am[on], torch.ones(int(on.sum()), device=x.device))
    pa = counts / N
    p, ph = pa[:K], pa[K:]
    off_rate = off.float().mean().item()
    halluc_mass = ph.sum().item()
    unif = 1.0 / K
    # TV against the truth on the partition {8 true modes, hallucinated, off}:
    # the truth puts 1/8 on each true mode and 0 on the other two bins.
    tv = 0.5 * ((p - unif).abs().sum().item() + halluc_mass + off_rate)
    recovered = int((p >= MODE_RECOVERED_FRAC * unif).sum().item())
    return dict(mode_probs=p.tolist(), off_rate=off_rate, mode_tv=tv,
                modes_recovered=recovered, halluc_mass=halluc_mass,
                halluc_probs=ph.tolist())


class Evaluator:
    """Fixed evaluation batteries, identical across methods and checkpoints."""

    def __init__(self, fm: FlatModel, real: GMM, synth: GMM, test: Tensor,
                 missing_modes: Tensor, halluc: Optional[Tensor] = None, seed: int = 12345, n_excess: int = 50_000,
                 n_gen: int = 20_000, n_test_fm: int = 50_000, heun_steps: int = 50,
                 device="cpu"):
        self.fm, self.real, self.synth = fm, real, synth
        self.test = test
        self.missing = missing_modes
        self.halluc = halluc
        self.heun_steps = heun_steps
        self.device = device
        g = torch.Generator(device=device).manual_seed(seed)
        # fixed FM test batch (paired noise/timesteps across all methods)
        idx = torch.randint(test.shape[0], (n_test_fm,), generator=g, device=device)
        self.test_batch = FMBatch(test[idx],
                                  torch.randn(n_test_fm, 2, generator=g, device=device),
                                  torch.rand(n_test_fm, generator=g, device=device))
        # fixed (x_t, t) set from the TRUE marginal for the analytic excess risk
        x1, _ = real.sample(n_excess, g)
        x0 = torch.randn(n_excess, 2, generator=g, device=device)
        t = torch.rand(n_excess, generator=g, device=device)
        self.ex_xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        self.ex_t = t
        # same for the synthetic distribution (to quantify synthetic-objective fit)
        xs1, _ = synth.sample(n_excess, g)
        xs0 = torch.randn(n_excess, 2, generator=g, device=device)
        ts = torch.rand(n_excess, generator=g, device=device)
        self.sx_xt = (1 - ts[:, None]) * xs0 + ts[:, None] * xs1
        self.sx_t = ts
        # fixed sampling noise, so generated-sample metrics are paired too
        self.gen_x0 = torch.randn(n_gen, 2, generator=g, device=device)
        self.swd_gen = torch.Generator(device=device).manual_seed(seed + 1)
        self.swd_ref = test[torch.randint(test.shape[0], (n_gen,), generator=g,
                                         device=device)]
        self.floor = None

    @torch.no_grad()
    def quick(self, theta: Tensor) -> Dict:
        """Cheap metrics (no sampling): population excess risk + test FM loss."""
        ex = excess_risk(self.fm, theta, self.real, self.ex_xt, self.ex_t).item()
        exs = excess_risk(self.fm, theta, self.synth, self.sx_xt, self.sx_t).item()
        tfm = fm_loss(self.fm, theta, self.test_batch).item()
        return dict(excess_risk=ex, excess_risk_synth=exs, test_fm=tfm)

    @torch.no_grad()
    def full(self, theta: Tensor) -> Dict:
        out = self.quick(theta)
        x = heun_sample(self.fm, theta, self.gen_x0.shape[0], self.heun_steps,
                        self.swd_gen, device=self.device, x0=self.gen_x0)
        out["swd"] = sliced_wasserstein(x, self.swd_ref,
                                        gen=torch.Generator(device=self.device).manual_seed(7))
        ms = mode_stats(x, self.real.centers, self.halluc)
        out.update(ms)
        p = torch.tensor(ms["mode_probs"], device=self.device)
        out["missing_mode_mass"] = p[self.missing].sum().item() if len(self.missing) else 0.0
        out["nfe"] = 2 * self.heun_steps
        return out

    @torch.no_grad()
    def per_mode_test_loss(self, theta: Tensor, test_modes: Tensor) -> Dict:
        b = self.test_batch
        per = fm_loss(self.fm, theta, b, reduce="none")
        # recover modes for the fixed test batch
        d = (b.x1[:, None, :] - self.real.centers[None]).norm(dim=-1)
        am = d.argmin(1)
        return {f"test_fm_mode{int(m)}": per[am == m].mean().item()
                for m in range(self.real.K)}

    @torch.no_grad()
    def oracle_reference(self) -> Dict:
        """FM loss of the analytic optimum on the fixed test battery (the floor)."""
        b = self.test_batch
        v = v_star(self.real, b.xt, b.t)
        return dict(test_fm_floor=(v - b.u).pow(2).sum(-1).mean().item())
