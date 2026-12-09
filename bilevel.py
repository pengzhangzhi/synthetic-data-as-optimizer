"""Bilevel synthetic-data curation: backprop held-out real loss to data weights.

    inner   L(theta,w) = (1-lam) L_r(theta) + lam * sum_i w_i l_i / sum_i w_i
    outer   J(w)       = L_val(theta_K(w))        after K differentiable steps

The synthetic term is a NORMALISED weighted mean, so the total synthetic
contribution stays at lam and only the RELATIVE weights move -- a global
rescaling of w is exactly a no-op, which rules out the degenerate "shrink
everything" solution by construction (spec section 8).

Groups come from K-means on the raw synthetic samples: unsupervised, never
using corruption labels or mode identities.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from objectives import FMBatch, fm_loss


# ------------------------------------------------------------------ groups --
def kmeans(x: Tensor, k: int, iters: int = 100, seed: int = 0) -> Tensor:
    """Plain Lloyd's algorithm; returns a cluster id per row of x."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(x.shape[0], generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
    return torch.cdist(x, c).argmin(1)


# ------------------------------------------------------- differentiable opt --
class DiffAdam:
    """Adam whose update is differentiable w.r.t. the loss's other inputs."""

    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8, state=None):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = (state if state else (None, None, 0))

    def step(self, theta: Tensor, g: Tensor):
        m = g * (1 - self.b1) if self.m is None else self.b1 * self.m + (1 - self.b1) * g
        v = (g * g) * (1 - self.b2) if self.v is None else self.b2 * self.v + (1 - self.b2) * g * g
        t = self.t + 1
        mh = m / (1 - self.b1 ** t)
        vh = v / (1 - self.b2 ** t)
        new = theta - self.lr * mh / (vh.sqrt() + self.eps)
        nxt = DiffAdam(self.lr, self.b1, self.b2, self.eps, (m, v, t))
        return new, nxt

    def detach(self):
        return DiffAdam(self.lr, self.b1, self.b2, self.eps,
                        (None if self.m is None else self.m.detach(),
                         None if self.v is None else self.v.detach(), self.t))


class DiffSGD:
    def __init__(self, lr, state=None):
        self.lr = lr

    def step(self, theta, g):
        return theta - self.lr * g, self

    def detach(self):
        return self


# ------------------------------------------------------------------- core ---
def weighted_synth_loss(fm, theta: Tensor, b: FMBatch, w_elem: Tensor) -> Tensor:
    """sum_i w_i l_i / sum_i w_i -- normalisation included so the hypergradient
    sees it (spec section 8)."""
    per = fm_loss(fm, theta, b, reduce="none")
    return (w_elem * per).sum() / (w_elem.sum() + 1e-12)


def unroll(fm, theta0: Tensor, opt, K: int, lam: float,
           real_batches, synth_batches, group_of, logits: Tensor,
           create_graph: bool = True):
    """K differentiable inner steps. Returns (theta_K, optimizer_state)."""
    # theta must carry grad even when we are only differentiating w.r.t. w
    theta = theta0 if theta0.requires_grad else theta0.detach().requires_grad_(True)
    for k in range(K):
        br, bs, ids = real_batches[k], synth_batches[k], group_of[k]
        w = torch.nn.functional.softplus(logits)[ids]
        loss = (1 - lam) * fm_loss(fm, theta, br) + \
               lam * weighted_synth_loss(fm, theta, bs, w)
        (g,) = torch.autograd.grad(loss, theta, create_graph=create_graph)
        theta, opt = opt.step(theta, g)
    return theta, opt


def hypergrad(fm, theta0, opt, K, lam, real_batches, synth_batches, group_of,
              logits, val_batch):
    """dJ/d(logits) with J = L_val(theta_K(w))."""
    lg = logits.detach().requires_grad_(True)
    th = theta0.detach().requires_grad_(True)
    thK, _ = unroll(fm, th, opt, K, lam, real_batches, synth_batches, group_of, lg)
    J = fm_loss(fm, thK, val_batch)
    (gw,) = torch.autograd.grad(J, lg)
    return gw, float(J.detach())


# --------------------------------------------------------------- diagnostics -
def ess(w: Tensor) -> float:
    return float(w.sum() ** 2 / (w * w).sum())


def weight_stats(w: Tensor, bad_mask: Tensor, group_of_all: Tensor = None):
    """Effective corruption rate and weight-distribution health."""
    if group_of_all is not None:
        w = w[group_of_all]
    s = w.sum()
    p = w / s
    out = dict(ess=ess(w), ess_frac=ess(w) / len(w),
               entropy=float(-(p * (p + 1e-30).log()).sum()),
               max_entropy=float(math.log(len(w))),
               frac_negligible=float((w < 0.01 * w.mean()).float().mean()),
               w_good=float(w[~bad_mask].mean()),
               w_bad=float(w[bad_mask].mean()) if bad_mask.any() else float("nan"))
    out["rho_eff"] = float(w[bad_mask].sum() / s) if bad_mask.any() else 0.0
    out["w_ratio"] = out["w_bad"] / out["w_good"] if out["w_good"] > 0 else float("nan")
    return out
