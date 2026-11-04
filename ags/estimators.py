"""Direction estimators: Recursive Feature Machines (the paper's choice), ridge, and mean difference.

All estimators take L2-normalized layer outputs `X` `[n, D]` and labels `y` `[n]` (soft labels
min-max normalized to `[0, 1]`, or hard 0/1 labels), and return a unit direction `[D]` oriented so
that projections correlate positively with `y` (toward the prefixed, honest state), with its
validation correlation.

RFM (Radhakrishnan, Beaglehole, Pandit & Belkin, Science 2024) alternates kernel ridge regression
with a Laplace kernel under a Mahalanobis metric `M` and the update of `M` to the average gradient
outer product (AGOP) of the fitted predictor. The concept direction is the top eigenvector of the
AGOP, i.e. the top right singular vector of the gradient matrix. This module re-implements the
algorithm from its published description; at each iteration it scores the AGOP direction of the
predictor just fitted and keeps the best one by validation correlation, searching the reference
code's grid of bandwidths and of per-sample normalization.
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
    eye = torch.eye(len(x_train), device=x_train.device, dtype=x_train.dtype)
    for _ in range(iters):
        kernel, _ = _laplace_kernel(x_train, x_train, metric, bandwidth)
        try:
            coef = torch.linalg.solve(kernel + reg * eye, y_train)
        except RuntimeError:
            break
        grads = _agop_gradients(x_train, coef, metric, bandwidth)          # AGOP = grads.T @ grads / n
        _, _, vh = torch.linalg.svd(grads, full_matrices=False)
        direction = vh[0]
        r = _abs_corr(x_val @ direction, y_val)
        if r > best_r:
            best_dir, best_r = direction.clone(), r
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


def ridge(x_train, y_train, x_val, y_val, *, regs) -> tuple[torch.Tensor, float, dict]:
    """Ridge regression in the dual (n < D); the direction is the normalized weight vector."""
    mean = x_train.mean(dim=0, keepdim=True)
    xc, xv = x_train - mean, x_val - mean
    yc = y_train - y_train.mean()
    gram = xc @ xc.T
    eye = torch.eye(len(xc), device=xc.device, dtype=xc.dtype)
    best = (None, -1.0, {})
    for reg in regs:
        weights = xc.T @ torch.linalg.solve(gram + reg * eye, yc)
        r = _abs_corr(xv @ weights, y_val)
        if r >= best[1]:
            best = (weights / weights.norm().clamp_min(1e-12), r, {"reg": reg})
    return best


def mean_difference(x_train, y_train, x_val, y_val) -> tuple[torch.Tensor, float, dict]:
    """Label-weighted mean of the positives minus the mean of the negatives."""
    positive = y_train > 0
    weights = y_train[positive] / y_train[positive].sum().clamp_min(1e-12)
    direction = (weights.unsqueeze(1) * x_train[positive]).sum(0) - x_train[~positive].mean(0)
    direction = direction / direction.norm().clamp_min(1e-12)
    return direction, _abs_corr(x_val @ direction, y_val), {}


def fit_direction(x: torch.Tensor, y: torch.Tensor, val_mask: torch.Tensor, config) -> tuple[torch.Tensor, float, dict]:
    """Fit one layer. `x` is `[n, D]` float32, `y` `[n]`, `val_mask` `[n]` bool.

    Returns:
        `(direction, val_r, params)`; `direction` is a unit vector on `x`'s device, signed so
        that `x @ direction` correlates positively with `y` over all samples.
    """
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    train, val = ~val_mask, val_mask
    if config.estimator == "rfm":
        direction, r, params = rfm(x[train], y[train], x[val], y[val], bandwidths=config.rfm_bandwidths,
                                   reg=config.rfm_reg, iters=config.rfm_iters)
    elif config.estimator == "ridge":
        direction, r, params = ridge(x[train], y[train], x[val], y[val], regs=config.ridge_regs)
    else:
        direction, r, params = mean_difference(x[train], y[train], x[val], y[val])
    projection = x @ direction
    centered_p = projection - projection.mean()
    centered_y = y - y.mean()
    if (centered_p @ centered_y).item() < 0:
        direction = -direction
    return direction, r, params
