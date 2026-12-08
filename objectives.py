"""Conditional flow-matching objective, analytic Bayes-optimal velocity, Adam."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

from datasets import GMM
from models import FlatModel


# --------------------------------------------------------------------------- #
#  Batches: an explicit container so the *same* randomness (noise x0 and
#  timesteps t) can be reused across candidate evaluations, finite differences
#  and paired method comparisons.
# --------------------------------------------------------------------------- #
@dataclass
class FMBatch:
    x1: Tensor      # (B,2) data endpoint
    x0: Tensor      # (B,2) noise endpoint
    t: Tensor       # (B,)
    mode: Optional[Tensor] = None  # (B,) true mode label, diagnostics only

    def __len__(self):
        return self.x1.shape[0]

    @property
    def xt(self) -> Tensor:
        return (1 - self.t[:, None]) * self.x0 + self.t[:, None] * self.x1

    @property
    def u(self) -> Tensor:
        return self.x1 - self.x0

    def sub(self, idx) -> "FMBatch":
        return FMBatch(self.x1[idx], self.x0[idx], self.t[idx],
                       None if self.mode is None else self.mode[idx])


class BatchSampler:
    """Draws minibatches from a fixed dataset with its own RNG stream."""

    def __init__(self, data: Tensor, batch_size: int, seed: int,
                 mode: Optional[Tensor] = None, device: str = "cpu",
                 t_lo: float = 0.0, t_hi: float = 1.0):
        self.data = data
        self.mode = mode
        self.bs = batch_size
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.device = device
        # restrict flow-matching times to [t_lo, t_hi); the analytic velocity
        # bias v_q - v_p = omega_t(x)(v_bad - v_p) concentrates at small t, so a
        # verifier can be pointed at the times where corruption is visible.
        self.t_lo, self.t_hi = t_lo, t_hi

    def __call__(self, bs: Optional[int] = None) -> FMBatch:
        bs = self.bs if bs is None else bs
        n = self.data.shape[0]
        if bs >= n:
            # dataset smaller than the batch: use every point ceil(bs/n) times and
            # draw INDEPENDENT flow-matching noise for each copy.  This is the
            # Baseline-6 control "spend extra compute on more real noise draws":
            # it is the cheapest way to cut the dominant variance component
            # without any new real data.
            reps = -(-bs // n)
            idx = torch.arange(n, device=self.device).repeat(reps)[:bs]
        else:
            idx = torch.randint(n, (bs,), generator=self.gen, device=self.device)
        x1 = self.data[idx]
        x0 = torch.randn(idx.shape[0], 2, generator=self.gen, device=self.device)
        t = torch.rand(idx.shape[0], generator=self.gen, device=self.device)
        if (self.t_lo, self.t_hi) != (0.0, 1.0):
            t = self.t_lo + (self.t_hi - self.t_lo) * t
        m = None if self.mode is None else self.mode[idx]
        return FMBatch(x1, x0, t, m)


def fm_loss(fm: FlatModel, theta: Tensor, b: FMBatch, reduce: str = "mean") -> Tensor:
    v = fm.forward(theta, b.xt, b.t)
    per = (v - b.u).pow(2).sum(-1)
    return per.mean() if reduce == "mean" else per


def grad_of(fm: FlatModel, theta: Tensor, b: FMBatch, create_graph: bool = False) -> Tensor:
    th = theta.detach().requires_grad_(True) if not theta.requires_grad else theta
    loss = fm_loss(fm, th, b)
    (g,) = torch.autograd.grad(loss, th, create_graph=create_graph)
    return g


def loss_and_grad(fm: FlatModel, theta: Tensor, b: FMBatch) -> Tuple[Tensor, Tensor]:
    th = theta.detach().requires_grad_(True)
    loss = fm_loss(fm, th, b)
    (g,) = torch.autograd.grad(loss, th)
    return loss.detach(), g


# --------------------------------------------------------------------------- #
#  Analytic Bayes-optimal velocity field for a Gaussian-mixture target with
#  N(0, I) source.  Used ONLY for evaluation / diagnostics, never for updates.
#
#  Given component i (mean m_i, iso std s_i): x_t = (1-t) x0 + t x1 with
#  x0 ~ N(0,I), x1 ~ N(m_i, s_i^2 I) independent, so (x_t, u) is jointly
#  Gaussian with
#     E x_t = t m_i,  Var x_t = ((1-t)^2 + t^2 s_i^2) =: a_i
#     E u   = m_i,    Cov(x_t, u) = t s_i^2 - (1-t)  =: c_i
#  hence E[u | x_t, i] = m_i + (c_i / a_i) (x_t - t m_i), and the posterior over
#  components is r_i prop. w_i N(x_t; t m_i, a_i I).
# --------------------------------------------------------------------------- #
def v_star(gmm: GMM, x: Tensor, t: Tensor) -> Tensor:
    if t.dim() == 1:
        t = t[:, None]
    m = gmm.centers[None]                    # (1,K,2)
    s2 = (gmm.stds ** 2)[None, :, None]      # (1,K,1)
    a = (1 - t)[:, None] ** 2 + (t[:, None] ** 2) * s2         # (N,K,1)
    c = t[:, None] * s2 - (1 - t)[:, None]                      # (N,K,1)
    d = x[:, None, :] - t[:, None] * m                          # (N,K,2)
    logr = (-0.5 * d.pow(2).sum(-1, keepdim=True) / a
            - torch.log(2 * math.pi * a)
            + torch.log(gmm.weights)[None, :, None])
    r = torch.softmax(logr.squeeze(-1), dim=-1)[..., None]      # (N,K,1)
    cond = m + (c / a) * d
    return (r * cond).sum(1)


def sample_marginal(gmm: GMM, n: int, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
    """Draw (x_t, t) from the true flow-matching marginal of `gmm`."""
    x1, _ = gmm.sample(n, gen)
    x0 = torch.randn(n, 2, generator=gen, device=x1.device)
    t = torch.rand(n, generator=gen, device=x1.device)
    return (1 - t[:, None]) * x0 + t[:, None] * x1, t


def excess_risk(fm: FlatModel, theta: Tensor, gmm: GMM, xt: Tensor, t: Tensor) -> Tensor:
    """E || v_theta(x_t,t) - v*(x_t,t) ||^2 = population FM risk minus its floor.

    Much lower variance than the raw FM loss (the conditional-target noise is
    integrated out analytically), so it is our primary optimisation metric.
    """
    with torch.no_grad():
        return (fm.forward(theta, xt, t) - v_star(gmm, xt, t)).pow(2).sum(-1).mean()


def oracle_grad(fm: FlatModel, theta: Tensor, gmm: GMM, xt: Tensor, t: Tensor) -> Tensor:
    """Gradient of the *population* FM risk (up to the additive constant floor)."""
    th = theta.detach().requires_grad_(True)
    loss = (fm.forward(th, xt, t) - v_star(gmm, xt, t).detach()).pow(2).sum(-1).mean()
    (g,) = torch.autograd.grad(loss, th)
    return g


# --------------------------------------------------------------------------- #
#  Adam with an explicit propose/commit split, so candidate updates can be
#  evaluated without touching persistent optimiser state.
# --------------------------------------------------------------------------- #
class Adam:
    def __init__(self, dim: int, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 device="cpu"):
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = torch.zeros(dim, device=device)
        self.v = torch.zeros(dim, device=device)
        self.t = 0

    def state_dict(self):
        return dict(m=self.m.clone(), v=self.v.clone(), t=self.t)

    def load_state_dict(self, s):
        self.m, self.v, self.t = s["m"].clone(), s["v"].clone(), s["t"]

    def propose(self, g: Tensor, g2: Optional[Tensor] = None, lr: Optional[float] = None):
        """Return (delta, new_state) without mutating state.

        g  : gradient used for the first moment
        g2 : squared-gradient surrogate for the second moment (defaults to g**2)
        """
        lr = self.lr if lr is None else lr
        m = self.b1 * self.m + (1 - self.b1) * g
        sq = g * g if g2 is None else g2
        v = self.b2 * self.v + (1 - self.b2) * sq
        t = self.t + 1
        mh = m / (1 - self.b1 ** t)
        vh = v / (1 - self.b2 ** t)
        delta = -lr * mh / (vh.sqrt() + self.eps)
        return delta, dict(m=m, v=v, t=t)

    def commit(self, state):
        self.m, self.v, self.t = state["m"], state["v"], state["t"]
