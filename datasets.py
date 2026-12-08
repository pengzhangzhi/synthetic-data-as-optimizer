"""Datasets: 2D Gaussian-mixture real / synthetic distributions and fixed sample sets."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
from torch import Tensor


def mode_centers(n_modes: int = 8, radius: float = 4.0) -> Tensor:
    ang = torch.arange(n_modes, dtype=torch.float64) * (2.0 * math.pi / n_modes)
    return torch.stack([radius * torch.cos(ang), radius * torch.sin(ang)], dim=-1).float()


@dataclass
class GMM:
    """Isotropic 2D Gaussian mixture."""

    centers: Tensor  # (K, 2)
    stds: Tensor     # (K,) per-coordinate std
    weights: Tensor  # (K,)
    mode_ids: Tensor  # (K,) index into the *true* 8 modes (for bookkeeping)

    def __post_init__(self):
        self.weights = self.weights / self.weights.sum()

    @property
    def K(self) -> int:
        return self.centers.shape[0]

    def to(self, device) -> "GMM":
        return GMM(self.centers.to(device), self.stds.to(device),
                   self.weights.to(device), self.mode_ids.to(device))

    def sample(self, n: int, gen: torch.Generator, stratified: bool = False):
        """Returns (x, comp) with comp the *component index* (0..K-1)."""
        dev = self.centers.device
        if stratified:
            base = n // self.K
            counts = torch.full((self.K,), base, dtype=torch.long)
            counts[: n - base * self.K] += 1
            comp = torch.repeat_interleave(torch.arange(self.K), counts).to(dev)
            comp = comp[torch.randperm(n, generator=gen, device=dev)]
        else:
            comp = torch.multinomial(self.weights, n, replacement=True, generator=gen)
        eps = torch.randn(n, 2, generator=gen, device=dev)
        x = self.centers[comp] + self.stds[comp, None] * eps
        return x, comp

    def log_prob(self, x: Tensor) -> Tensor:
        # x: (N, 2)
        d = x[:, None, :] - self.centers[None]  # (N,K,2)
        s = self.stds[None, :, None]
        lp = -0.5 * (d / s).pow(2).sum(-1) - torch.log(2 * math.pi * self.stds[None] ** 2)
        return torch.logsumexp(lp + torch.log(self.weights)[None], dim=-1)


def real_gmm(n_modes: int = 8, radius: float = 4.0, std: float = 0.3) -> GMM:
    c = mode_centers(n_modes, radius)
    return GMM(c, torch.full((n_modes,), std), torch.ones(n_modes), torch.arange(n_modes))


def synthetic_gmm(
    n_modes: int = 8,
    radius: float = 4.0,
    std: float = 0.3,
    coverage: int = 5,
    covered: Optional[Sequence[int]] = None,
    mean_shift: float = 0.0,
    shift_mode: str = "radial",
    var_scale: float = 1.0,
    weight_skew: float = 1.0,
) -> GMM:
    """Synthetic distribution: subset of modes, optionally displaced / rescaled / reweighted.

    coverage      : number of true modes present (first `coverage` modes unless `covered` given)
    mean_shift    : magnitude of mean displacement (radial = outward along the circle radius)
    var_scale     : multiplies the std of every covered mode
    weight_skew   : geometric weight ratio across covered modes (1.0 = equal weights)
    """
    c_all = mode_centers(n_modes, radius)
    idx = torch.tensor(list(covered) if covered is not None else list(range(coverage)))
    c = c_all[idx].clone()
    if mean_shift != 0.0:
        if shift_mode == "radial":
            direction = c / c.norm(dim=-1, keepdim=True)
        elif shift_mode == "tangential":
            direction = torch.stack([-c[:, 1], c[:, 0]], -1)
            direction = direction / direction.norm(dim=-1, keepdim=True)
        else:
            raise ValueError(shift_mode)
        c = c + mean_shift * direction
    stds = torch.full((len(idx),), std * var_scale)
    w = weight_skew ** torch.arange(len(idx), dtype=torch.float32)
    return GMM(c, stds, w, idx)


def halluc_centers(n_modes: int = 8, radius: float = 4.0,
                   gaps: Sequence[int] = (4, 5, 6)) -> Tensor:
    """Hallucinated mode centres: *between* adjacent true modes, same radius.

    Gap k sits at angle (k + 0.5) * 2pi/n_modes, i.e. exactly halfway between
    true modes k and k+1.  At n_modes=8, radius=4 this is 1.561 away from each
    neighbouring true centre = 5.2 sigma at sigma=0.3, so the generated mass of
    a hallucinated mode is measurable without meaningful leakage, while the
    samples still look like plausible members of the ring.

    The three default gaps (4,5,6) are adjacent, so the hallucinated modes form
    a contiguous plausible-looking arc rather than scattered outliers.
    """
    ang = (torch.tensor(list(gaps), dtype=torch.float64) + 0.5) * (2.0 * math.pi / n_modes)
    return torch.stack([radius * torch.cos(ang), radius * torch.sin(ang)], -1).float()


def corrupt_synth_gmm(n_modes: int = 8, radius: float = 4.0, std: float = 0.3,
                      coverage: int = 8, rho: float = 0.0,
                      gaps: Sequence[int] = (4, 5, 6), **kw) -> GMM:
    """q_rho = (1-rho) q_good + rho q_bad.

    q_good: `coverage` of the true modes.  q_bad: hallucinated modes between
    true modes.  Hallucinated components get mode_ids -1, -2, ... so they are
    never confused with a true mode index.
    """
    good = synthetic_gmm(n_modes=n_modes, radius=radius, std=std,
                         coverage=coverage, **kw)
    hc = halluc_centers(n_modes, radius, gaps)
    nb = hc.shape[0]
    if rho <= 0.0:
        return good
    gw = good.weights * (1.0 - rho)
    bw = torch.full((nb,), rho / nb)
    if rho >= 1.0:   # pure hallucination
        return GMM(hc, torch.full((nb,), std), bw,
                   -torch.arange(1, nb + 1))
    return GMM(torch.cat([good.centers, hc], 0),
               torch.cat([good.stds, torch.full((nb,), std)], 0),
               torch.cat([gw, bw], 0),
               torch.cat([good.mode_ids, -torch.arange(1, nb + 1)], 0))


@dataclass
class DataBundle:
    real_gmm: GMM
    synth_gmm: GMM
    real_train: Tensor
    real_train_mode: Tensor
    real_val: Tensor
    real_val_mode: Tensor
    synth_train: Tensor
    test: Tensor
    test_mode: Tensor
    covered_modes: Tensor
    missing_modes: Tensor
    synth_train_bad: Optional[Tensor] = None   # bool: sample came from a hallucinated mode
    halluc: Optional[Tensor] = None            # (B,2) hallucinated centres
    meta: dict = field(default_factory=dict)

    def to(self, device) -> "DataBundle":
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Tensor):
                d[k] = v.to(device)
            elif isinstance(v, GMM):
                d[k] = v.to(device)
            else:
                d[k] = v
        return DataBundle(**d)


def build_data(
    data_seed: int = 0,
    n_real_train: int = 256,
    n_real_val: int = 128,
    n_synth: int = 100_000,
    n_test: int = 100_000,
    stratified: bool = True,
    device: str = "cpu",
    rho: float = 0.0,
    gaps: Sequence[int] = (4, 5, 6),
    coverage: int = 8,
    **synth_kwargs,
) -> DataBundle:
    g = torch.Generator(device="cpu").manual_seed(data_seed)
    rg = real_gmm()
    # single constructor for every rho, so coverage/gaps mean the same thing at
    # rho=0 as at rho>0 (rho=0 returns exactly the good component).
    sg = corrupt_synth_gmm(rho=rho, gaps=gaps, coverage=coverage, **synth_kwargs)

    xr, mr = rg.sample(n_real_train, g, stratified=stratified)
    xv, mv = rg.sample(n_real_val, g, stratified=stratified)
    xs, cs = sg.sample(n_synth, g, stratified=False)
    xt, mt = rg.sample(n_test, g, stratified=False)

    # a synthetic sample is "bad" iff its component is a hallucinated one
    bad = sg.mode_ids[cs] < 0

    covered = sg.mode_ids[sg.mode_ids >= 0].clone()
    missing = torch.tensor([i for i in range(rg.K) if i not in set(covered.tolist())])
    b = DataBundle(rg, sg, xr, mr, xv, mv, xs, xt, mt, covered, missing,
                   synth_train_bad=bad, halluc=halluc_centers(rg.K, 4.0, gaps),
                   meta=dict(data_seed=data_seed, stratified=stratified,
                             n_real_train=n_real_train, n_real_val=n_real_val,
                             n_synth=n_synth, n_test=n_test, rho=rho,
                             gaps=list(gaps), coverage=coverage, **synth_kwargs))
    return b.to(device)
