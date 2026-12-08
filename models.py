"""Velocity-field MLP with a flat-parameter functional interface.

All training methods operate on a single flat parameter vector `theta`, and the
loss is a *pure function* loss(theta, batch).  This makes temporary parameter
perturbations (trial steps, finite differences, virtual updates) exact by
construction: nothing is ever mutated in place, so "restoration" is trivially
exact, and gradients w.r.t. perturbed parameters are obtained by autograd.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.func import functional_call


class VelocityMLP(nn.Module):
    """v_theta(x_t, t): R^3 -> R^2."""

    def __init__(self, hidden: int = 128, depth: int = 3, act: str = "silu"):
        super().__init__()
        A = dict(silu=nn.SiLU, relu=nn.ReLU, tanh=nn.Tanh, gelu=nn.GELU)[act]
        layers: List[nn.Module] = []
        d = 3
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), A()]
            d = hidden
        layers += [nn.Linear(d, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        if t.dim() == 1:
            t = t[:, None]
        return self.net(torch.cat([x, t], dim=-1))


class FlatModel:
    """Wraps a module so that parameters live in one flat vector."""

    def __init__(self, module: nn.Module, device="cpu", dtype=torch.float32):
        self.module = module.to(device=device, dtype=dtype)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.names: List[str] = []
        self.shapes: List[torch.Size] = []
        self.numels: List[int] = []
        flat = []
        for n, p in self.module.named_parameters():
            self.names.append(n)
            self.shapes.append(p.shape)
            self.numels.append(p.numel())
            flat.append(p.detach().reshape(-1))
        self.theta0 = torch.cat(flat).clone()
        self.dim = self.theta0.numel()
        self.device = device
        self.dtype = dtype

    def unflatten(self, theta: Tensor) -> Dict[str, Tensor]:
        out, i = {}, 0
        for n, s, k in zip(self.names, self.shapes, self.numels):
            out[n] = theta[i : i + k].view(s)
            i += k
        return out

    def forward(self, theta: Tensor, x: Tensor, t: Tensor) -> Tensor:
        return functional_call(self.module, self.unflatten(theta), (x, t))

    def init(self, seed: int) -> Tensor:
        """Fresh parameter vector from the module's default init with a given seed."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        flat = []
        for n, s in zip(self.names, self.shapes):
            if n.endswith("weight"):
                fan_in = s[1]
                bound = 1.0 / (fan_in ** 0.5)
                w = (torch.rand(s, generator=gen) * 2 - 1) * bound
            else:
                fan_in = self.shapes[self.names.index(n[:-4] + "weight")][1]
                bound = 1.0 / (fan_in ** 0.5)
                w = (torch.rand(s, generator=gen) * 2 - 1) * bound
            flat.append(w.reshape(-1))
        return torch.cat(flat).to(device=self.device, dtype=self.dtype)


def make_model(hidden=128, depth=3, act="silu", device="cpu") -> FlatModel:
    return FlatModel(VelocityMLP(hidden, depth, act), device=device)
