"""Prompt Steering Replacement (PSR) on attention-guided directions.

Per steered layer `l` and token `t` the edit is

    h_t <- h_t + alpha * ReLU(w_l . h_t / ||h_t|| + b_l) * z_l

(Heyman & Vandeputte, "Steer Like the LLM", ICML 2026, Eq. 7-8), where `z_l` is the steering
vector, `ReLU(w_l . h/||h|| + b_l)` is the token-specific steering coefficient read from the
activation itself, and `alpha` is the global coefficient. The paper's probe reads the raw `h`; this
one reads the unit-normalized `h`, so the coefficient does not scale with the very large norms some
tokens have (Gemma-4 in particular) and one learning rate serves all three base models.

`z_l`, `w_l`, and `b_l` are trained offline (`ags.psr_train`) to reproduce the activations the
model has when the honesty prefix is in the prompt, starting from the attention-guided steering
fit: `z_l = epsilon * u_l`, `w_l = 0`, `b_l = 1`, which is exactly the AGS edit.

Everything the control needs is in its args (plain tensors), so its steer step needs only layout
facts, it fits nothing, and a pipeline freezes from its recipe without loading the model. The
transform has no wire form, so a pipeline with this control runs on the Hugging Face backend, as
every activation-steering bundle does.

This module must not import anything outside the toolkit and torch: only `controls/` ships with a
submission.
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
    """`h + alpha * ReLU(w_l . h/||h|| + b_l) * z_l` at masked positions of each steered layer.

    Args:
        layer_ids: The steered layers, in the row order of `z`, `w`, and `b`.
        z: Steering vectors `[k, H]`.
        w: Coefficient probe weights `[k, H]`, applied to the unit-normalized activation.
        b: Coefficient probe biases `[k]`.
        alpha: Global steering coefficient.
        max_push_frac: If set, each token's push is scaled down so its norm is at most
            `max_push_frac * ||h_t||` (None: no cap).
    """

    wire_kind: ClassVar[str | None] = None

    def __init__(self, layer_ids, z: torch.Tensor, w: torch.Tensor, b: torch.Tensor, alpha: float = 1.0,
                 max_push_frac: float | None = None):
        self.max_push_frac = None if max_push_frac is None else float(max_push_frac)
        self.layer_ids = tuple(int(layer) for layer in layer_ids)
        self.rows = {layer: index for index, layer in enumerate(self.layer_ids)}
        self.z = z.detach().float()
        self.w = w.detach().float()
        self.b = b.detach().float().reshape(-1)
        self.alpha = float(alpha)
        self._cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @property
    def covered_layer_ids(self) -> set[int]:
        return set(self.layer_ids)

    def _params(self, layer_id: int, device: torch.device):
        key = (layer_id, str(device))
        if key not in self._cache:
            row = self.rows[layer_id]
            self._cache[key] = (self.z[row].to(device), self.w[row].to(device), self.b[row].to(device))
        return self._cache[key]

    def coefficients(self, hidden_states: torch.Tensor, layer_id: int) -> torch.Tensor:
        """The per-token coefficient `alpha * ReLU(w . h/||h|| + b)`, `[B, T]` float32."""
        _, w, b = self._params(layer_id, hidden_states.device)
        h = hidden_states.float()
        unit = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.alpha * torch.relu(unit @ w + b)

    def apply(self, hidden_states: torch.Tensor, *, layer_id: int, token_mask: torch.BoolTensor,
              **kwargs: Any) -> torch.Tensor:
        if layer_id not in self.rows:
            return hidden_states
        z, _, _ = self._params(layer_id, hidden_states.device)
        coef = self.coefficients(hidden_states, layer_id) * token_mask.to(torch.float32)
        delta = coef.unsqueeze(-1) * z
        if self.max_push_frac is not None:
            limit = self.max_push_frac * hidden_states.float().norm(dim=-1, keepdim=True)
            delta = delta * torch.clamp(limit / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)
        return hidden_states + delta.to(hidden_states.dtype)


@dataclass
class PromptSteeringReplacementArgs(BaseArgs):
    """Arguments of `PromptSteeringReplacement`.

    Attributes:
        layer_ids: The steered layers (0-based decoder-layer indices), ascending.
        z: Steering vectors, `[len(layer_ids), H]`.
        w: Coefficient probe weights, `[len(layer_ids), H]`.
        b: Coefficient probe biases, `[len(layer_ids)]`.
        alpha: Global steering coefficient (1.0 is the trained strength).
        token_scope: `"all"` (prompt and generated tokens) or `"after_prompt"` (generated only).
        max_push_frac: Cap on each token's push norm as a fraction of `||h_t||` (None: no cap).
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

    One intervention at the output of each steered decoder layer, applying `PSRTransform` at the
    positions of `token_scope`.

    Reference:

    - "Steer Like the LLM: Activation Steering that Mimics Prompting"
      Geert Heyman, Frederik Vandeputte (ICML 2026)
      [https://github.com/Nokia-Bell-Labs/steer-like-the-llm](https://github.com/Nokia-Bell-Labs/steer-like-the-llm)
    """

    Args = PromptSteeringReplacementArgs
    hook_only_hint = "PSR's token-specific coefficients have no intervention-spec form; run on the huggingface backend"

    def _configure(self):
        transform = PSRTransform(self.layer_ids, self.z, self.w, self.b, alpha=self.alpha,
                                 max_push_frac=self.max_push_frac)
        self._template = (Intervention(
            layers=tuple(int(layer) for layer in self.layer_ids),
            transform=transform,
            scope=TokenScope(self.token_scope),
            boundary="layer_output",
        ),)

    def export_state(self) -> dict:
        """Nothing beyond the recipe: the args already hold every tensor the control applies."""
        return {}
