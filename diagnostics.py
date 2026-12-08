"""Mechanistic diagnostics.

Everything here is evaluation-only: it uses the true mixture parameters and
large population batches, and its compute is NOT charged to any method.  No
quantity computed here ever feeds a training update.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from datasets import DataBundle
from models import FlatModel
from objectives import BatchSampler, FMBatch, fm_loss, grad_of, oracle_grad, v_star


def _cos(a: Tensor, b: Tensor) -> float:
    return F.cosine_similarity(a, b, dim=0).item()


class Diagnostics:
    def __init__(self, fm: FlatModel, data: DataBundle, bs: int = 128,
                 n_pop: int = 65_536, n_mb: int = 16, seed: int = 999, device="cpu"):
        self.fm, self.data, self.bs, self.n_mb = fm, data, bs, n_mb
        self.device = device
        g = torch.Generator(device=device).manual_seed(seed)
        self.g = g
        # fixed population batteries from the TRUE and SYNTHETIC marginals
        self.pop_xt, self.pop_t = self._marginal(data.real_gmm, n_pop, g)
        self.spop_xt, self.spop_t = self._marginal(data.synth_gmm, n_pop, g)
        # fixed noise for repeated minibatch draws
        self.mb_seed = seed + 1

    @staticmethod
    def _marginal(gmm, n, g):
        x1, _ = gmm.sample(n, g)
        x0 = torch.randn(n, 2, generator=g, device=x1.device)
        t = torch.rand(n, generator=g, device=x1.device)
        return (1 - t[:, None]) * x0 + t[:, None] * x1, t

    # ---------------------------------------------------------------- #
    def oracle(self, theta: Tensor) -> Tensor:
        return oracle_grad(self.fm, theta, self.data.real_gmm, self.pop_xt, self.pop_t)

    def oracle_synth(self, theta: Tensor) -> Tensor:
        return oracle_grad(self.fm, theta, self.data.synth_gmm, self.spop_xt, self.spop_t)

    def hvp_pop(self, theta: Tensor, vec: Tensor, which="real") -> Tensor:
        xt, t, gmm = ((self.pop_xt, self.pop_t, self.data.real_gmm) if which == "real"
                      else (self.spop_xt, self.spop_t, self.data.synth_gmm))
        th = theta.detach().requires_grad_(True)
        loss = (self.fm.forward(th, xt, t) - v_star(gmm, xt, t).detach()).pow(2).sum(-1).mean()
        (g1,) = torch.autograd.grad(loss, th, create_graph=True)
        (h,) = torch.autograd.grad((g1 * vec.detach()).sum(), th)
        return h

    # ---------------------------------------------------------------- #
    def report(self, theta: Tensor, delta: Optional[Tensor] = None,
               eta_unit: float = 0.184) -> Dict[str, float]:
        d = self.data
        out: Dict[str, float] = {}
        g_pop = self.oracle(theta)
        g_spop = self.oracle_synth(theta)
        out["gpop_norm"] = g_pop.norm().item()
        out["gspop_norm"] = g_spop.norm().item()
        out["cos_pop_spop"] = _cos(g_pop, g_spop)
        out["synth_pop_bias"] = (g_spop - g_pop).norm().item()
        out["synth_pop_bias_rel"] = out["synth_pop_bias"] / (out["gpop_norm"] + 1e-12)

        # ---- real minibatch gradients: mean, variance, components ---- #
        gen = torch.Generator(device=self.device).manual_seed(self.mb_seed)
        rs = BatchSampler(d.real_train, self.bs, self.mb_seed, d.real_train_mode, self.device)
        gs_list = [grad_of(self.fm, theta, rs()) for _ in range(self.n_mb)]
        G = torch.stack(gs_list)
        gr_mean = G.mean(0)
        out["real_mb_var"] = (G - gr_mean).pow(2).sum(1).mean().item()
        out["cos_real_pop"] = _cos(gr_mean, g_pop)

        # noise-only variance: fixed data subset, fresh noise / timesteps
        idx = torch.randint(d.real_train.shape[0], (self.bs,), generator=gen,
                            device=self.device)
        x1f = d.real_train[idx]
        gn = []
        for _ in range(self.n_mb):
            b = FMBatch(x1f, torch.randn(self.bs, 2, generator=gen, device=self.device),
                        torch.rand(self.bs, generator=gen, device=self.device))
            gn.append(grad_of(self.fm, theta, b))
        GN = torch.stack(gn)
        out["real_noise_var"] = (GN - GN.mean(0)).pow(2).sum(1).mean().item()

        # finite-dataset error: full real train set, noise averaged out
        gfull = self._dataset_grad(theta, d.real_train, reps=8)
        out["finite_data_err"] = (gfull - g_pop).norm().item()
        out["finite_data_err_rel"] = out["finite_data_err"] / (out["gpop_norm"] + 1e-12)
        out["cos_realfull_pop"] = _cos(gfull, g_pop)

        # ---- synthetic minibatch gradients ---- #
        ss = BatchSampler(d.synth_train, self.bs, self.mb_seed + 7, None, self.device)
        GS = torch.stack([grad_of(self.fm, theta, ss()) for _ in range(self.n_mb)])
        gs_mean = GS.mean(0)
        out["synth_mb_var"] = (GS - gs_mean).pow(2).sum(1).mean().item()
        out["cos_real_synth"] = _cos(gr_mean, gs_mean)
        out["cos_synth_pop"] = _cos(gs_mean, g_pop)
        out["gr_over_gs_norm"] = (gr_mean.norm() / (gs_mean.norm() + 1e-12)).item()

        # ---- curvature: does synthetic data give the right H @ g? ---- #
        vec = g_pop
        h_pop = self.hvp_pop(theta, vec, "real")
        h_spop = self.hvp_pop(theta, vec, "synth")
        out["hvp_pop_norm"] = h_pop.norm().item()
        out["cos_hvp_pop_synth"] = _cos(h_pop, h_spop)
        out["hvp_rel_err_synth"] = ((h_spop - h_pop).norm() / (h_pop.norm() + 1e-12)).item()
        # finite-difference estimate on a synthetic minibatch (as A3 uses it)
        eta = eta_unit / (vec.norm().item() + 1e-12)
        bsy = ss()
        g0 = grad_of(self.fm, theta, bsy)
        g1 = grad_of(self.fm, theta - eta * vec, bsy)
        fd = (g0 - g1) / eta
        out["cos_fd_hvp_pop"] = _cos(fd, h_pop)
        out["fd_rel_err"] = ((fd - h_pop).norm() / (h_pop.norm() + 1e-12)).item()
        # same finite difference on a real minibatch, for reference
        br = rs()
        gr0 = grad_of(self.fm, theta, br)
        gr1 = grad_of(self.fm, theta - eta * vec, br)
        fdr = (gr0 - gr1) / eta
        out["cos_fdreal_hvp_pop"] = _cos(fdr, h_pop)
        out["fdreal_rel_err"] = ((fdr - h_pop).norm() / (h_pop.norm() + 1e-12)).item()

        # ---- shared-noise coupling: can synthetic data cancel real gradient
        #      noise?  rho is the correlation between the real-batch gradient
        #      fluctuation and the synthetic-batch fluctuation computed with the
        #      SAME (x0, t); 1-rho^2 is the achievable variance factor for B4.
        gen2 = torch.Generator(device=self.device).manual_seed(self.mb_seed + 101)
        nr, ns_ = self.data.real_train.shape[0], self.data.synth_train.shape[0]
        dr, ds, di = [], [], []
        for _ in range(self.n_mb):
            x0 = torch.randn(self.bs, 2, generator=gen2, device=self.device)
            t = torch.rand(self.bs, generator=gen2, device=self.device)
            ir = torch.randint(nr, (self.bs,), generator=gen2, device=self.device)
            isy = torch.randint(ns_, (self.bs,), generator=gen2, device=self.device)
            gr_ = grad_of(self.fm, theta, FMBatch(d.real_train[ir], x0, t))
            gsh = grad_of(self.fm, theta, FMBatch(d.synth_train[isy], x0, t))
            x0b = torch.randn(self.bs, 2, generator=gen2, device=self.device)
            tb = torch.rand(self.bs, generator=gen2, device=self.device)
            isy2 = torch.randint(ns_, (self.bs,), generator=gen2, device=self.device)
            gin = grad_of(self.fm, theta, FMBatch(d.synth_train[isy2], x0b, tb))
            dr.append(gr_); ds.append(gsh); di.append(gin)
        DR = torch.stack(dr); DS = torch.stack(ds); DI = torch.stack(di)
        dR = DR - DR.mean(0); dS = DS - DS.mean(0); dI = DI - DI.mean(0)
        num = (dR * dS).sum(1).mean()
        rho = (num / ((dR.pow(2).sum(1).mean() * dS.pow(2).sum(1).mean()).sqrt() + 1e-12))
        out["rho_shared_noise"] = rho.item()
        numi = (dR * dI).sum(1).mean()
        out["rho_indep_noise"] = (numi / ((dR.pow(2).sum(1).mean()
                                  * dI.pow(2).sum(1).mean()).sqrt() + 1e-12)).item()
        cv = DS - DI
        dcv = cv - cv.mean(0)
        lam_star = ((dR * dcv).sum(1).mean() / (dcv.pow(2).sum(1).mean() + 1e-12))
        out["cv_lam_star"] = lam_star.item()
        var_r = dR.pow(2).sum(1).mean()
        out["cv_var_factor"] = ((dR - lam_star * dcv).pow(2).sum(1).mean()
                                / (var_r + 1e-12)).item()
        # ideal control variate: shared-noise synthetic gradient minus its exact
        # population value (no extra variance from a finite "fresh" batch)
        cvi = DS - g_spop
        dcvi = cvi - cvi.mean(0)
        li = ((dR * dcvi).sum(1).mean() / (dcvi.pow(2).sum(1).mean() + 1e-12))
        out["cv_lam_star_ideal"] = li.item()
        out["cv_var_factor_ideal"] = ((dR - li * dcvi).pow(2).sum(1).mean()
                                      / (var_r + 1e-12)).item()

        # ---- actual update quality ---- #
        if delta is not None:
            out["delta_norm"] = delta.norm().item()
            out["cos_delta_descent"] = _cos(delta, -g_pop)
        return out

    def _dataset_grad(self, theta: Tensor, data: Tensor, reps: int = 8) -> Tensor:
        gen = torch.Generator(device=self.device).manual_seed(self.mb_seed + 31)
        acc = torch.zeros(self.fm.dim, device=self.device)
        n = data.shape[0]
        for _ in range(reps):
            b = FMBatch(data, torch.randn(n, 2, generator=gen, device=self.device),
                        torch.rand(n, generator=gen, device=self.device))
            acc += grad_of(self.fm, theta, b)
        return acc / reps

    def per_mode_loss(self, theta: Tensor, x: Tensor, modes: Tensor,
                      reps: int = 4, seed: int = 55) -> Dict[str, float]:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        n = x.shape[0]
        acc = torch.zeros(n, device=self.device)
        for _ in range(reps):
            b = FMBatch(x, torch.randn(n, 2, generator=gen, device=self.device),
                        torch.rand(n, generator=gen, device=self.device))
            with torch.no_grad():
                acc += fm_loss(self.fm, theta, b, reduce="none")
        acc /= reps
        return {f"mode{int(m)}": acc[modes == m].mean().item()
                for m in torch.unique(modes).tolist()}
