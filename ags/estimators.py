"""The direction estimator: Recursive Feature Machines (RFM), the paper's choice.

It takes L2-normalized layer outputs `X` `[n, D]` and soft labels `y` `[n]` (min-max normalized to
`[0, 1]`), and returns a unit direction `[D]` oriented so that projections correlate positively
with `y` (toward the prefixed, honest state), with its validation correlation.

RFM (Radhakrishnan, Beaglehole, Pandit & Belkin, Science 2024) alternates kernel ridge regression
with a Laplace kernel under a Mahalanobis metric `M` and the update of `M` to the average gradient
outer product (AGOP) of the fitted predictor. The concept direction is the top eigenvector of the
AGOP, i.e. the top right singular vector of the gradient matrix. This module re-implements the
algorithm in the order of the reference `rfm.py`: at each iteration it fits the kernel ridge
regression, scores the top eigenvector of the current metric `M` on the validation set, and then
sets `M` to the AGOP. It keeps the best direction by validation correlation, over the reference
code's grid of bandwidths and of per-sample normalization. The first metric is the identity, whose
top eigenvector is arbitrary, so it is not scored.
"""
from __future__ import annotations

import torch


def _abs_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    denominator = (x.norm() * y.norm()).item()
    return abs((x @ y).item() / denominator) if denominator > 0 else 0.0


def _laplace_kernel(x: torch.Tensor, z: torch.Tensor, metric: torch.Tensor, bandwidth: float):
    """`exp(-||x_i - z_j||_M / bandwidth)` and the distances, `[n, m]` each."""
    xm = x @ metric
    zm = xm if z is x else z @ metric
    sq = (xm * x).sum(1, keepdim=True) + (zm * z).sum(1).unsqueeze(0) - 2.0 * (xm @ z.T)
    dist = sq.clamp_min(0.0).sqrt()
    return torch.exp(-dist / bandwidth), dist


def _agop_gradients(x: torch.Tensor, coef: torch.Tensor, metric: torch.Tensor, bandwidth: float) -> torch.Tensor:
    """Gradients `[n, D]` of `f(z) = sum_i coef_i K(x_i, z)` at the training points, centered."""
    kernel, dist = _laplace_kernel(x, x, metric, bandwidth)
    ratio = torch.where(dist > 1e-10, kernel / dist.clamp_min(1e-10), torch.zeros_like(kernel))
    xm = x @ metric
    weighted = ratio.T @ (coef.unsqueeze(1) * xm)                         # sum_i c_i K_ij/d_ij (M x_i)
    scale = (ratio.T @ coef).unsqueeze(1) * xm                            # (sum_i c_i K_ij/d_ij) M x_j
    grads = (weighted - scale) / bandwidth
    return grads - grads.mean(dim=0, keepdim=True)


def rfm_direction(x_train, y_train, x_val, y_val, *, bandwidth: float, reg: float, iters: int,
                  normalize: bool) -> tuple[torch.Tensor, float]:
    """One RFM run; returns the best AGOP direction (in the input space) and its validation r."""
    mean = x_train.mean(dim=0, keepdim=True)
    x_train, x_val = x_train - mean, x_val - mean
    if normalize:
        x_train = x_train / x_train.norm(dim=1, keepdim=True).clamp_min(1e-8)
        x_val = x_val / x_val.norm(dim=1, keepdim=True).clamp_min(1e-8)
    dim = x_train.shape[1]
    metric = torch.eye(dim, device=x_train.device, dtype=x_train.dtype)
    best_dir, best_r = None, -1.0
    metric_top = None                     # top eigenvector of the current metric (None for the identity)
    eye = torch.eye(len(x_train), device=x_train.device, dtype=x_train.dtype)
    for _ in range(iters):
        kernel, _ = _laplace_kernel(x_train, x_train, metric, bandwidth)
        try:
            coef = torch.linalg.solve(kernel + reg * eye, y_train)
        except RuntimeError:
            break
        if metric_top is not None:
            r = _abs_corr(x_val @ metric_top, y_val)
            if r > best_r:
                best_dir, best_r = metric_top.clone(), r
        grads = _agop_gradients(x_train, coef, metric, bandwidth)          # AGOP = grads.T @ grads / n
        _, _, vh = torch.linalg.svd(grads, full_matrices=False)
        metric_top = vh[0]                                                  # top eigenvector of the AGOP
        agop = grads.T @ grads / len(x_train)
        peak = agop.abs().max()
        if not torch.isfinite(peak) or peak <= 0:
            break
        metric = agop / peak
    if best_dir is None:
        raise RuntimeError("RFM failed on every iteration")
    return best_dir, best_r


def rfm(x_train, y_train, x_val, y_val, *, bandwidths, reg: float, iters: int) -> tuple[torch.Tensor, float, dict]:
    best = (None, -1.0, {})
    for bandwidth in bandwidths:
        for normalize in (True, False):
            try:
                direction, r = rfm_direction(x_train, y_train, x_val, y_val, bandwidth=bandwidth, reg=reg,
                                             iters=iters, normalize=normalize)
            except RuntimeError:
                continue
            if r >= best[1]:
                best = (direction, r, {"bandwidth": bandwidth, "normalize": normalize})
    if best[0] is None:
        raise RuntimeError("RFM failed for every bandwidth")
    return best


def fit_direction(x: torch.Tensor, y: torch.Tensor, val_mask: torch.Tensor, config) -> tuple[torch.Tensor, float, dict]:
    """Fit one layer. `x` is `[n, D]` float32, `y` `[n]`, `val_mask` `[n]` bool.

    Returns:
        `(direction, val_r, params)`; `direction` is a unit vector on `x`'s device, signed so
        that `x @ direction` correlates positively with `y` over all samples.
    """
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    train, val = ~val_mask, val_mask
    direction, r, params = rfm(x[train], y[train], x[val], y[val], bandwidths=config.rfm_bandwidths,
                               reg=config.rfm_reg, iters=config.rfm_iters)
    projection = x @ direction
    centered_p = projection - projection.mean()
    centered_y = y - y.mean()
    if (centered_p @ centered_y).item() < 0:
        direction = -direction
    return direction, r, params
