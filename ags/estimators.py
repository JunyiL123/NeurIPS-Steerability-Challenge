"""Direction estimators for Attention-Guided Steering: Recursive Feature Machines (RFM).

Concept (Radhakrishnan et al., Science 2024; Davarmanesh et al., PNAS 2026)
---------------------------------------------------------------------------
Given L2-normalized layer activations `X` (`[n, D]`) and attention-derived soft
labels `y` (`[n]`, min-max scaled to `[0, 1]`), RFM alternates:
1. Kernel ridge regression with a Laplace Mahalanobis kernel
   `K_M(x_i, x_j) = exp(-sqrt((x_i - x_j)^T M (x_i - x_j)) / bandwidth)`.
2. Updating the feature metric `M` to the normalized Average Gradient Outer
   Product (AGOP) `G^T G / n`, where `G` (`[n, D]`) holds the centered gradients
   of the kernel predictor at all training points.
3. Scoring the top eigenvector `v_0` of `M` by its absolute Pearson correlation
   `|corr(X_val @ v_0, y_val)|` on held-out validation groups.

Exact Low-Rank Linear Algebra Optimization (O(n^2 D) vs O(n D^2))
-----------------------------------------------------------------
In LLM steering, `n ~ 100-300` prompts while `D ~ 4096-5376` hidden dimensions
(`n << D`). Every AGOP matrix `M = (G^T G) / (n * peak)` is symmetric positive
semi-definite with rank at most `n`:
1. Never materialize `[D, D]` matrices:
   - By Cauchy-Schwarz on any PSD matrix `A = G^T G / n`, the largest entry in
     magnitude is ALWAYS on the diagonal:
         max_{j, k} |A_{j,k}| = max_j A_{j,j} = max_j (sum_i G_{i,j}^2) / n.
   - `X @ M = ((X @ G^T) @ G) / (n * peak)` takes `O(n^2 D)` instead of `O(n D^2)`
     (~25x fewer FLOPs on 30B models) and uses ~25x less memory.
2. Never run `[n, D]` SVD for the top right singular vector of `G`:
   - Eigendecompose the tiny `[n, n]` Gram matrix `G @ G^T` via `linalg.eigh`,
     take its top eigenvector `u_0`, and recover `v_0 = G^T u_0 / ||G^T u_0||`.
     Mathematically identical to `vh[0]` and ~50x faster.
3. Reuse `xm = X @ M`, `kernel`, and `dist` between kernel ridge regression and
   gradient computation (eliminates 3x redundant kernel/matmul evaluations).
4. Evaluate EVERY AGOP update on validation, including the final iteration
   (fixing the previous bug that discarded the last iteration's direction).
"""
from __future__ import annotations

import torch


def _abs_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    denom = (x.norm() * y.norm()).item()
    return abs((x @ y).item() / denom) if denom > 0 else 0.0


def _apply_metric(
    x: torch.Tensor,
    grad_factor: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Compute `x @ M` where `M = I` if `grad_factor is None` else `(G^T G) / scale`.

    Avoids materializing the `[D, D]` metric matrix whenever `n < D`.
    """
    if grad_factor is None:
        return x
    # (x @ G^T) is [n, n]; multiplying by G ([n, D]) gives [n, D] in O(n^2 D).
    return ((x @ grad_factor.T) @ grad_factor) / scale


def _laplace_kernel_from_xm(
    x: torch.Tensor,
    xm: torch.Tensor,
    bandwidth: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Laplace kernel `exp(-||x_i - x_j||_M / bandwidth)` and distances from `xm = x @ M`."""
    norms = (xm * x).sum(dim=1)
    sq = norms.unsqueeze(1) + norms.unsqueeze(0) - 2.0 * (xm @ x.T)
    sq.fill_diagonal_(0.0)
    dist = sq.clamp_min(0.0).sqrt()
    kernel = torch.exp(-dist / bandwidth)
    return kernel, dist


def _agop_gradients(
    xm: torch.Tensor,
    kernel: torch.Tensor,
    dist: torch.Tensor,
    coef: torch.Tensor,
    bandwidth: float,
) -> torch.Tensor:
    """Centered gradients `[n, D]` of `f(z) = sum_i coef_i K(x_i, z)` at training points.

    Reuses `xm`, `kernel`, and `dist` already computed during the ridge solve.
    """
    ratio = torch.where(dist > 1e-10, kernel / dist.clamp_min(1e-10), torch.zeros_like(kernel))
    weighted = ratio.T @ (coef.unsqueeze(1) * xm)               # sum_i c_i (K_ij / d_ij) (M x_i)
    scale = (ratio.T @ coef).unsqueeze(1) * xm                  # (sum_i c_i K_ij / d_ij) (M x_j)
    grads = (weighted - scale) / bandwidth
    return grads - grads.mean(dim=0, keepdim=True)


def _top_right_singular_vector(grads: torch.Tensor) -> torch.Tensor | None:
    """Exact top right singular vector of `grads` (`[n, D]`), i.e. top eigenvector of `G^T G`.

    When `n <= D`, computes the top eigenvector of the `[n, n]` Gram matrix `G G^T`
    and maps back via `G^T u_0`, matching `torch.linalg.svd(grads)` to machine precision
    at a fraction of the cost.
    """
    n, d = grads.shape
    if n <= d:
        gram = grads @ grads.T                                  # [n, n], symmetric PSD
        eigvals, eigvecs = torch.linalg.eigh(gram)
        top_val = eigvals[-1].item()
        if not torch.isfinite(eigvals[-1]) or top_val <= 1e-24:
            return None
        v = grads.T @ eigvecs[:, -1]
        norm = v.norm()
        if not torch.isfinite(norm) or norm.item() <= 1e-12:
            return None
        return v / norm
    _, _, vh = torch.linalg.svd(grads, full_matrices=False)
    return vh[0]


def rfm_direction(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    bandwidth: float,
    reg: float,
    iters: int,
    normalize: bool,
) -> tuple[torch.Tensor, float]:
    """Run one RFM fit; return the best AGOP unit direction and its validation |r|."""
    mean = x_train.mean(dim=0, keepdim=True)
    x_train = x_train - mean
    x_val = x_val - mean
    if normalize:
        x_train = x_train / x_train.norm(dim=1, keepdim=True).clamp_min(1e-8)
        x_val = x_val / x_val.norm(dim=1, keepdim=True).clamp_min(1e-8)

    n = len(x_train)
    eye = torch.eye(n, device=x_train.device, dtype=x_train.dtype)
    grad_factor: torch.Tensor | None = None
    metric_scale = 1.0
    best_dir: torch.Tensor | None = None
    best_r = -1.0

    for _ in range(iters):
        xm = _apply_metric(x_train, grad_factor, metric_scale)
        kernel, dist = _laplace_kernel_from_xm(x_train, xm, bandwidth)
        try:
            coef = torch.linalg.solve(kernel + reg * eye, y_train)
        except RuntimeError:
            break

        grads = _agop_gradients(xm, kernel, dist, coef, bandwidth)
        # Exact PSD diagonal theorem: max |G^T G / n| == max_j (sum_i G_ij^2) / n.
        peak_sum = grads.pow(2).sum(dim=0).max()
        if not torch.isfinite(peak_sum) or peak_sum.item() <= 0.0:
            break

        direction = _top_right_singular_vector(grads)
        if direction is None:
            break

        r = _abs_corr(x_val @ direction, y_val)
        if r > best_r:
            best_dir = direction.clone()
            best_r = r

        grad_factor = grads
        metric_scale = peak_sum.item()

    if best_dir is None:
        raise RuntimeError("RFM failed on every iteration")
    return best_dir, best_r


def rfm(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    bandwidths,
    reg: float,
    iters: int,
) -> tuple[torch.Tensor, float, dict]:
    """Grid-search RFM over `(bandwidth, normalize)` and return the highest-validation-r direction."""
    best: tuple[torch.Tensor | None, float, dict] = (None, -1.0, {})
    for bandwidth in bandwidths:
        for normalize in (True, False):
            try:
                direction, r = rfm_direction(
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                    bandwidth=bandwidth,
                    reg=reg,
                    iters=iters,
                    normalize=normalize,
                )
            except RuntimeError:
                continue
            if r >= best[1]:
                best = (direction, r, {"bandwidth": bandwidth, "normalize": normalize})
    if best[0] is None:
        raise RuntimeError("RFM failed for every bandwidth")
    return best


def diffmean_direction(
    x: torch.Tensor,
    y: torch.Tensor,
    val_mask: torch.Tensor,
) -> tuple[torch.Tensor, float, dict]:
    """Weighted difference-in-means baseline direction (positive vs zero soft labels)."""
    train, val = ~val_mask, val_mask
    x_tr, y_tr = x[train], y[train]
    pos = y_tr > 0
    neg = ~pos
    w = y_tr[pos]
    w = w / w.sum().clamp_min(1e-8)
    pos_mean = (x_tr[pos] * w.unsqueeze(1)).sum(dim=0)
    neg_mean = x_tr[neg].mean(dim=0)
    direction = pos_mean - neg_mean
    direction = direction / direction.norm().clamp_min(1e-8)
    r = _abs_corr(x[val] @ direction, y[val])
    return direction, r, {"estimator": "diffmean"}


def fit_direction(
    x: torch.Tensor,
    y: torch.Tensor,
    val_mask: torch.Tensor,
    config,
    *,
    method: str = "rfm",
) -> tuple[torch.Tensor, float, dict]:
    """Fit one layer's unit concept direction oriented positively with `y`.

    Args:
        x: Layer outputs of shape `[n, D]` in float32.
        y: Attention soft labels of shape `[n]` in `[0, 1]`.
        val_mask: Boolean validation mask of shape `[n]`.
        config: `FitConfig` holding RFM hyperparameters.
        method: `"rfm"` (paper default) or `"diffmean"`.

    Returns:
        `(direction, val_r, params)` on `x.device`, where `direction` has unit L2 norm
        and correlates positively with `y` across all samples.
    """
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    train, val = ~val_mask, val_mask
    if method == "rfm":
        direction, r, params = rfm(
            x[train],
            y[train],
            x[val],
            y[val],
            bandwidths=config.rfm_bandwidths,
            reg=config.rfm_reg,
            iters=config.rfm_iters,
        )
    elif method == "diffmean":
        direction, r, params = diffmean_direction(x, y, val_mask)
    else:
        raise ValueError(f"unknown estimator method {method!r}")

    # Resolve +/- eigenvector sign ambiguity so positive projection indicates honesty.
    projection = x @ direction
    centered_p = projection - projection.mean()
    centered_y = y - y.mean()
    if (centered_p @ centered_y).item() < 0:
        direction = -direction
    return direction, r, params
