"""Prompt Steering Replacement (PSR) custom control for attention-guided steering.

Concept
-------
At each steered decoder layer `l` and masked token position `t`, this control
replaces static activation addition with a token-specific gated update:

    h_t <- h_t + alpha * ReLU(w_l . (h_t / ||h_t||_2) + b_l) * z_l

where:
- `z_l` is the layer-`l` steering vector (initialized from attention-guided
  steering or learned jointly during PSR training);
- `ReLU(w_l . (h_t / ||h_t||_2) + b_l)` is a non-negative per-token steering
  strength predicted from the residual stream itself (Heyman & Vandeputte,
  "Steer Like the LLM", ICML 2026, Eqs. 7-8);
- `alpha` is a scalar global steering multiplier;
- `max_push_frac` (optional) caps the norm of each token's perturbation at
  `max_push_frac * ||h_t||_2` so outlier-norm tokens cannot destabilize the
  residual stream.

Why unit-normalize `h_t` in the gate?
-------------------------------------
The reference paper feeds raw `h_t` into the linear gate. Competition models
such as Gemma-4 produce extreme activation norm outliers on specific tokens.
Normalizing `h_t` to unit length makes the gate depend solely on activation
direction (cosine similarity with `w_l`), keeping one learning rate and gate
scale stable across Qwen, Gemma, and Granite.

Inference performance design
----------------------------
During autoregressive decoding (`T = 1`), `apply()` executes on every steered
layer at every generated token (up to 16,384 tokens x 64 layers per sample):
1. Algebraic dot-product identity: `(h / ||h||) . w == (h . w) / ||h||`. We
   never materialize a `[B, T, D]` normalized copy of `h`.
2. Algebraic push-cap identity: `||coef * z|| == |coef| * ||z||`. We precompute
   the scalar `||z||` once per `(layer, device)` and clamp the scalar `coef`
   before multiplying by `z`, eliminating a `[B, T, D]` L2-norm reduction and
   a second `[B, T, D]` rescaling pass.
3. Zero host-device synchronization: we never call `.any()`, `.all()`, or
   `.item()` inside `apply()`, and we key the parameter cache directly by
   `(layer_id, device, dtype)` without stringifying `torch.device`.
4. Native-dtype residual update: `z` is cached in `hidden_states.dtype` so the
   final `[B, T, D]` broadcast-add runs at half the memory bandwidth in bf16.

Self-contained packaging rule
-----------------------------
Only `controls/` ships with a submission. This module must import only the
Python standard library, PyTorch, and the `steerability` toolkit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from steerability.algorithms.core.base_args import BaseArgs
from steerability.algorithms.state_control.base import InterventionControl
from steerability.algorithms.state_control.common.specs import Intervention, TokenScope
from steerability.algorithms.state_control.common.transforms.base import BaseTransform


class PSRTransform(BaseTransform):
    """Apply `h + alpha * ReLU((w_l . h) / ||h|| + b_l) * z_l` at masked positions.

    Args:
        layer_ids: Steered 0-based decoder layer indices, in the row order of `z`, `w`, `b`.
        z: Steering vectors of shape `[k, H]`.
        w: Gate probe weights of shape `[k, H]`.
        b: Gate probe biases of shape `[k]`.
        alpha: Global steering multiplier (`1.0` uses the trained magnitude).
        max_push_frac: Optional cap on `||delta_t||_2 / ||h_t||_2` per token (`None` = no cap).
    """

    wire_kind: ClassVar[str | None] = None

    def __init__(
        self,
        layer_ids,
        z: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        alpha: float = 1.0,
        max_push_frac: float | None = None,
    ):
        self.max_push_frac = None if max_push_frac is None else float(max_push_frac)
        self.layer_ids = tuple(int(layer) for layer in layer_ids)
        self.rows = {layer: index for index, layer in enumerate(self.layer_ids)}
        self.z = z.detach().float().contiguous()
        self.w = w.detach().float().contiguous()
        self.b = b.detach().float().reshape(-1).contiguous()
        self.z_norms = torch.linalg.vector_norm(self.z, dim=-1).clamp_min(1e-6)
        self.alpha = float(alpha)
        # Cache tuple per (layer_id, device, dtype): (z_cast, w_fp32, b_fp32, z_norm_fp32).
        self._cache: dict[
            tuple[int, torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    @property
    def covered_layer_ids(self) -> set[int]:
        return set(self.layer_ids)

    def _params(
        self, layer_id: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (layer_id, device, dtype)
        cached = self._cache.get(key)
        if cached is None:
            row = self.rows[layer_id]
            cached = (
                self.z[row].to(device=device, dtype=dtype),
                self.w[row].to(device=device, dtype=torch.float32),
                self.b[row].to(device=device, dtype=torch.float32),
                self.z_norms[row].to(device=device, dtype=torch.float32),
            )
            self._cache[key] = cached
        return cached

    def coefficients(self, hidden_states: torch.Tensor, layer_id: int) -> torch.Tensor:
        """Compute per-token gate coefficients `alpha * ReLU((h . w) / ||h|| + b)`, `[B, T]` fp32."""
        _, w, b, _ = self._params(layer_id, hidden_states.device, hidden_states.dtype)
        h_f32 = hidden_states.float()
        h_norm = torch.linalg.vector_norm(h_f32, dim=-1).clamp_min(1e-6)
        # Identity: (h / ||h||) . w == (h . w) / ||h|| avoids allocating a [B, T, D] unit tensor.
        return self.alpha * torch.relu(torch.matmul(h_f32, w) / h_norm + b)

    def apply(
        self,
        hidden_states: torch.Tensor,
        *,
        layer_id: int,
        token_mask: torch.BoolTensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        if layer_id not in self.rows:
            return hidden_states
        z_cast, w, b, z_norm = self._params(layer_id, hidden_states.device, hidden_states.dtype)
        h_f32 = hidden_states.float()
        h_norm = torch.linalg.vector_norm(h_f32, dim=-1).clamp_min(1e-6)  # [B, T]
        coef = self.alpha * torch.relu(torch.matmul(h_f32, w) / h_norm + b)
        coef = coef * token_mask.to(torch.float32)
        if self.max_push_frac is not None:
            # Identity: ||coef * z|| == |coef| * ||z|| lets us cap the scalar coefficient before
            # expanding across hidden dimension D.
            limit = self.max_push_frac * h_norm
            push_norm = (coef.abs() * z_norm).clamp_min(1e-6)
            coef = coef * torch.clamp(limit / push_norm, max=1.0)
        return hidden_states + coef.to(hidden_states.dtype).unsqueeze(-1) * z_cast


@dataclass
class PromptSteeringReplacementArgs(BaseArgs):
    """Serializable arguments for `PromptSteeringReplacement`.

    Attributes:
        layer_ids: Distinct 0-based decoder layer indices, in ascending order.
        z: Steering vectors of shape `[len(layer_ids), H]`.
        w: Gate probe weights of shape `[len(layer_ids), H]`.
        b: Gate probe biases of shape `[len(layer_ids)]`.
        alpha: Global steering multiplier (`1.0` uses the trained strength).
        token_scope: `"all"` (prompt and generated tokens) or `"after_prompt"` (generated only).
        max_push_frac: Optional cap on `||delta_t||_2 / ||h_t||_2` per token (`None` = no cap).
    """

    layer_ids: list[int] = field(default_factory=list)
    z: torch.Tensor | None = None
    w: torch.Tensor | None = None
    b: torch.Tensor | None = None
    alpha: float = 1.0
    token_scope: str = "all"
    max_push_frac: float | None = None

    def __post_init__(self):
        if not self.layer_ids:
            raise ValueError("layer_ids must name at least one layer")
        if any(layer < 0 for layer in self.layer_ids):
            raise ValueError("layer_ids must be >= 0")
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("layer_ids must be distinct")
        k = len(self.layer_ids)
        for name in ("z", "w", "b"):
            if not isinstance(getattr(self, name), torch.Tensor):
                raise ValueError(f"{name} must be a tensor")
        if self.z.ndim != 2 or self.z.shape[0] != k:
            raise ValueError(f"z must be [{k}, H]; got {tuple(self.z.shape)}")
        if self.w.shape != self.z.shape:
            raise ValueError(f"w must have z's shape {tuple(self.z.shape)}; got {tuple(self.w.shape)}")
        if self.b.numel() != k:
            raise ValueError(f"b must have {k} entries; got {self.b.numel()}")
        if self.token_scope not in ("all", "after_prompt"):
            raise ValueError("token_scope must be 'all' or 'after_prompt'")
        if self.max_push_frac is not None and not self.max_push_frac > 0:
            raise ValueError("max_push_frac must be > 0 or None")


class PromptSteeringReplacement(InterventionControl):
    """Token-specific activation steering trained to imitate the honesty prefix (PSR).

    Registers one intervention at `boundary="layer_output"` for every layer in
    `layer_ids`, applying `PSRTransform` at positions selected by `token_scope`.
    Because every tensor lives in `Args`, `steer_access()` needs only layout
    facts, nothing is fitted at `steer()` time, and `.spipe` freezing runs on
    CPU without loading base model weights.

    Reference:
        Geert Heyman, Frederik Vandeputte (ICML 2026),
        "Steer Like the LLM: Activation Steering that Mimics Prompting",
        https://github.com/Nokia-Bell-Labs/steer-like-the-llm
    """

    Args = PromptSteeringReplacementArgs
    hook_only_hint = (
        "PSR's token-specific coefficients have no intervention-spec form; "
        "run on the huggingface backend"
    )

    def _configure(self):
        transform = PSRTransform(
            self.layer_ids,
            self.z,
            self.w,
            self.b,
            alpha=self.alpha,
            max_push_frac=self.max_push_frac,
        )
        self._template = (
            Intervention(
                layers=tuple(int(layer) for layer in self.layer_ids),
                transform=transform,
                scope=TokenScope(self.token_scope),
                boundary="layer_output",
            ),
        )

    def export_state(self) -> dict:
        """Return empty state because `Args` already stores all control tensors."""
        return {}
