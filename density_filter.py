"""Statistical density / distance based synthetic-data filtering.

Spec baseline: "a simple statistical filtering baseline based on synthetic
sample distance to the limited real dataset or estimated real density".

Everything here uses ONLY the limited real sample (real_train, optionally
real_val).  Corruption labels and true mode centres are used *nowhere* in
scoring or selection -- they enter only `auroc` / `kept_stats`, which are
reported as diagnostics.

Three score families (higher score = "looks more real"):

  knn   : negative distance to the k-th nearest real point.  Scale-free, no
          bandwidth; the natural choice in 2D.
  kde   : log of an isotropic Gaussian KDE over the real points.  Bandwidth
          from Scott / Silverman or given explicitly.  NOTE Scott/Silverman
          assume a unimodal cloud; on a radius-4 ring the global std is ~2.9,
          so the plug-in bandwidths are ~1.4 and badly over-smoothed.  A small
          manual sweep is therefore part of the baseline, not a cheat.
  gmm   : log-likelihood of an isotropic Gaussian mixture fitted to the real
          points by EM (kmeans++ init, shared variance floor).  Also exposes a
          `maha` variant = negative Mahalanobis distance to the nearest fitted
          component.

Two selection rules:

  quantile : keep the top (1 - tau) fraction of synthetic points by score.
             Needs a guess at the corruption rate.
  conformal: calibration-free in rho.  Compute leave-one-out scores of the
             real points themselves, take their tau-quantile as the threshold,
             and keep every synthetic point at or above it.  tau is then the
             tolerated false-rejection rate on genuine points, a quantity that
             does NOT depend on rho.  This is the deployable version.

and a soft variant of either (sigmoid of the standardised score margin).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor


# --------------------------------------------------------------------------- #
#  pairwise helpers (chunked: synth can be 100k points)
# --------------------------------------------------------------------------- #
def _chunks(n: int, size: int):
    for i in range(0, n, size):
        yield i, min(i + size, n)


def knn_dist(x: Tensor, ref: Tensor, k: int = 1, chunk: int = 8192,
             exclude_self: bool = False) -> Tensor:
    """Distance from each row of `x` to its k-th nearest row of `ref`."""
    out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    kk = k + 1 if exclude_self else k
    kk = min(kk, ref.shape[0])
    for a, b in _chunks(x.shape[0], chunk):
        d = torch.cdist(x[a:b], ref)                      # (c, n_ref)
        v = d.topk(kk, dim=1, largest=False).values
        out[a:b] = v[:, -1]
    return out


def kde_logp(x: Tensor, ref: Tensor, h: float, chunk: int = 8192) -> Tensor:
    """log of an isotropic Gaussian KDE (d=2) with bandwidth h."""
    n = ref.shape[0]
    const = -math.log(n) - math.log(2 * math.pi * h * h)
    out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    for a, b in _chunks(x.shape[0], chunk):
        d2 = torch.cdist(x[a:b], ref).pow(2)
        out[a:b] = torch.logsumexp(-0.5 * d2 / (h * h), dim=1) + const
    return out


def bandwidth(ref: Tensor, rule: str = "scott") -> float:
    """Plug-in bandwidth rules (d=2).  Reported for completeness."""
    n, d = ref.shape
    s = float(ref.std(dim=0).mean())
    if rule == "scott":
        return s * n ** (-1.0 / (d + 4))
    if rule == "silverman":
        return s * (n * (d + 2) / 4.0) ** (-1.0 / (d + 4))
    raise ValueError(rule)


# --------------------------------------------------------------------------- #
#  isotropic GMM by EM on the real points
# --------------------------------------------------------------------------- #
def _kmeanspp(x: Tensor, K: int, gen: torch.Generator) -> Tensor:
    n = x.shape[0]
    idx = [int(torch.randint(n, (1,), generator=gen, device=x.device))]
    for _ in range(K - 1):
        d = torch.cdist(x, x[idx]).min(dim=1).values.pow(2) + 1e-12
        idx.append(int(torch.multinomial(d, 1, generator=gen)))
    return x[idx].clone()


def fit_iso_gmm(x: Tensor, K: int = 8, iters: int = 200, seed: int = 0,
                var_floor: float = 1e-3, restarts: int = 5):
    """EM for an isotropic-covariance GMM.  Returns (mu, var, logw, loglik)."""
    best = None
    for r in range(restarts):
        gen = torch.Generator(device=x.device).manual_seed(seed * 1000 + r)
        mu = _kmeanspp(x, K, gen)
        var = torch.full((K,), float(x.var()) / K + var_floor, device=x.device)
        logw = torch.full((K,), -math.log(K), device=x.device)
        ll = -float("inf")
        for _ in range(iters):
            d2 = torch.cdist(x, mu).pow(2)                      # (n,K)
            lp = -0.5 * d2 / var[None] - torch.log(2 * math.pi * var)[None] + logw[None]
            lse = torch.logsumexp(lp, dim=1)
            new_ll = float(lse.mean())
            r_ = torch.softmax(lp, dim=1)                        # (n,K)
            nk = r_.sum(0) + 1e-9
            mu = (r_.t() @ x) / nk[:, None]
            d2 = torch.cdist(x, mu).pow(2)
            var = ((r_ * d2).sum(0) / (2.0 * nk)).clamp_min(var_floor)
            logw = torch.log(nk / nk.sum())
            if abs(new_ll - ll) < 1e-9:
                ll = new_ll
                break
            ll = new_ll
        if best is None or ll > best[-1]:
            best = (mu, var, logw, ll)
    return best


def gmm_logp(x: Tensor, mu: Tensor, var: Tensor, logw: Tensor,
             chunk: int = 8192) -> Tensor:
    out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    for a, b in _chunks(x.shape[0], chunk):
        d2 = torch.cdist(x[a:b], mu).pow(2)
        lp = -0.5 * d2 / var[None] - torch.log(2 * math.pi * var)[None] + logw[None]
        out[a:b] = torch.logsumexp(lp, dim=1)
    return out


def gmm_maha(x: Tensor, mu: Tensor, var: Tensor, chunk: int = 8192) -> Tensor:
    out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    for a, b in _chunks(x.shape[0], chunk):
        d2 = torch.cdist(x[a:b], mu).pow(2) / var[None]
        out[a:b] = d2.min(dim=1).values.sqrt()
    return out


# --------------------------------------------------------------------------- #
#  scoring front end
# --------------------------------------------------------------------------- #
class DensityScorer:
    """Fits on the real points, scores arbitrary points, and can score the
    real points leave-one-out (needed for the conformal threshold)."""

    def __init__(self, real: Tensor, score: str = "knn", k: int = 1,
                 h: float = 0.3, gmm_k: int = 8, seed: int = 0):
        self.real = real
        self.kind = score
        self.k, self.h, self.gmm_k = k, h, gmm_k
        if score == "kde" and isinstance(h, str):
            self.h = bandwidth(real, h)
        self.gmm = None
        if score in ("gmm", "maha"):
            mu, var, logw, ll = fit_iso_gmm(real, K=min(gmm_k, real.shape[0]), seed=seed)
            self.gmm = (mu, var, logw)
            self.gmm_ll = ll

    # higher = more real-looking
    def __call__(self, x: Tensor) -> Tensor:
        if self.kind == "knn":
            return -knn_dist(x, self.real, self.k)
        if self.kind == "kde":
            return kde_logp(x, self.real, float(self.h))
        if self.kind == "gmm":
            return gmm_logp(x, *self.gmm)
        if self.kind == "maha":
            return -gmm_maha(x, self.gmm[0], self.gmm[1])
        raise ValueError(self.kind)

    def loo(self) -> Tensor:
        """Leave-one-out scores of the real points themselves."""
        r = self.real
        n = r.shape[0]
        if self.kind == "knn":
            return -knn_dist(r, r, self.k, exclude_self=True)
        if self.kind == "kde":
            h = float(self.h)
            d2 = torch.cdist(r, r).pow(2)
            d2.fill_diagonal_(float("inf"))
            return (torch.logsumexp(-0.5 * d2 / (h * h), dim=1)
                    - math.log(n - 1) - math.log(2 * math.pi * h * h))
        # gmm/maha: the fit uses all points; a full LOO refit is overkill, so
        # use the in-sample scores (slightly optimistic -> slightly tighter
        # threshold, which is the conservative direction for filtering).
        return self(r)

    def calib(self, extra: Optional[Tensor] = None) -> Tensor:
        """Calibration scores: LOO real_train, plus held-out real_val if given."""
        c = [self.loo()]
        if extra is not None and extra.numel():
            c.append(self(extra))
        return torch.cat(c)


# --------------------------------------------------------------------------- #
#  selection
# --------------------------------------------------------------------------- #
def select_weights(score: Tensor, rule: str = "conformal", tau: float = 0.1,
                   calib: Optional[Tensor] = None, soft: bool = False,
                   temp: float = 1.0) -> Tuple[Tensor, float]:
    """Return (weights >= 0, threshold).  Hard rule gives 0/1 weights."""
    if rule == "quantile":
        thr = float(torch.quantile(score.float(), tau))
    elif rule == "conformal":
        if calib is None:
            raise ValueError("conformal rule needs calibration scores")
        thr = float(torch.quantile(calib.float(), tau))
    elif rule == "none":
        return torch.ones_like(score), -float("inf")
    else:
        raise ValueError(rule)
    if not soft:
        return (score >= thr).float(), thr
    s = float(score.std()) + 1e-12
    return torch.sigmoid((score - thr) / (temp * s)), thr


# --------------------------------------------------------------------------- #
#  diagnostics (the ONLY place corruption labels are touched)
# --------------------------------------------------------------------------- #
def auroc(score: Tensor, bad: Tensor) -> float:
    """P(score_good > score_bad); 1.0 = perfect hallucination detection."""
    bad = bad.bool()
    if bad.all() or (~bad).all():
        return float("nan")
    s = score.float()
    r = torch.empty_like(s)
    order = s.argsort()
    r[order] = torch.arange(1, s.numel() + 1, device=s.device, dtype=s.dtype)
    # average ranks over ties
    su, inv, cnt = torch.unique(s, return_inverse=True, return_counts=True)
    mean_r = torch.zeros_like(su).index_add_(0, inv, r) / cnt
    r = mean_r[inv]
    ng, nb = int((~bad).sum()), int(bad.sum())
    return float((r[~bad].sum() - ng * (ng + 1) / 2.0) / (ng * nb))


def kept_stats(w: Tensor, bad: Tensor) -> Dict[str, float]:
    keep = w > 0
    bad = bad.bool()
    n = int(keep.sum())
    out = dict(frac_kept=float(keep.float().mean()),
               n_kept=float(n),
               eff_rho=float(bad[keep].float().mean()) if n else float("nan"),
               recall_good=float(keep[~bad].float().mean()) if (~bad).any() else float("nan"),
               reject_bad=float((~keep[bad]).float().mean()) if bad.any() else float("nan"))
    # weighted (soft) effective corruption rate
    tot = float(w.sum())
    out["eff_rho_w"] = float((w * bad.float()).sum() / tot) if tot > 0 else float("nan")
    return out


# --------------------------------------------------------------------------- #
#  weighted sampler: exact categorical draw over the synthetic pool
# --------------------------------------------------------------------------- #
class WeightedBatchSampler:
    """Mirrors objectives.BatchSampler but draws indices ~ w / sum(w).

    With 0/1 weights this is exactly uniform sampling from the kept subset, so
    hard filtering and soft weighting go through the same code path.
    """

    def __init__(self, data: Tensor, w: Tensor, batch_size: int, seed: int,
                 mode: Optional[Tensor] = None, device: str = "cpu"):
        self.data, self.mode, self.bs = data, mode, batch_size
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        p = w.double().clamp_min(0)
        self.cdf = (p / p.sum()).cumsum(0).float()
        self.cdf[-1] = 1.0

    def __call__(self, bs: Optional[int] = None):
        from objectives import FMBatch
        bs = self.bs if bs is None else bs
        u = torch.rand(bs, generator=self.gen, device=self.device)
        idx = torch.searchsorted(self.cdf, u).clamp_max(self.cdf.numel() - 1)
        x1 = self.data[idx]
        x0 = torch.randn(bs, 2, generator=self.gen, device=self.device)
        t = torch.rand(bs, generator=self.gen, device=self.device)
        m = None if self.mode is None else self.mode[idx]
        return FMBatch(x1, x0, t, m)


# --------------------------------------------------------------------------- #
def build_filter(real: Tensor, synth: Tensor, score: str = "knn", k: int = 1,
                 h: float = 0.3, gmm_k: int = 8, rule: str = "conformal",
                 tau: float = 0.1, soft: bool = False, temp: float = 1.0,
                 real_val: Optional[Tensor] = None, seed: int = 0):
    """One-shot: fit on `real`, score `synth`, return (weights, info)."""
    sc = DensityScorer(real, score=score, k=k, h=h, gmm_k=gmm_k, seed=seed)
    s = sc(synth)
    calib = sc.calib(real_val) if rule == "conformal" else None
    w, thr = select_weights(s, rule=rule, tau=tau, calib=calib, soft=soft, temp=temp)
    info = dict(score=score, k=k, h=float(sc.h) if score == "kde" else float("nan"),
                rule=rule, tau=tau, soft=bool(soft), thr=thr,
                n_calib=0 if calib is None else int(calib.numel()))
    return s, w, info
