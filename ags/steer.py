"""Convert AGS fits, prompt-shift fits, and trained PSR checkpoints into toolkit pipelines.

Three steering parameterizations are supported:
1. Plain AGS (`ActivationAdapter` + `AdditiveTransform`):
   Adds `epsilon * u_l` at `layer_output` on the top-`k` enriched layers (or all
   layers except layer 0), where `epsilon = alpha * m` and `m` is the median
   residual norm across candidate layers. Needs no custom code.
2. Prompt-Shift AGS (`ActivationAdapter` + `AdditiveTransform`):
   Same additive edit, replacing RFM directions with unit mean honesty-prefix
   activation shifts saved by `ags.psr_cosine` (`psr/prompt_shift.pt`).
3. PSR (`PromptSteeringReplacement` in `controls/psr.py`):
   Token-specific gated steering `h + alpha * ReLU((w_l . h)/||h|| + b_l) * z_l`.

Submission compatibility note
-----------------------------
The competition checker requires every `.spipe` bundle in a submission to have
the SAME control sequence across all three base models. When one model uses PSR
and another wins with plain AGS or prompt-shift AGS, `wrap_ags_as_psr` encodes
the plain additive edit as a constant-gate `PromptSteeringReplacement` (`w = 0`,
`b = 1`, `z_l = m * u_l`, `alpha = alpha`), which is mathematically identical
and keeps one uniform control sequence across all three bundles.
"""
from __future__ import annotations

import statistics
from pathlib import Path

import torch

from ags.config import SteerSettings


def load_fit(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def candidate_layers(fit: dict, *, attention_only: bool = False) -> list[int]:
    """Candidate layers for steering: every layer except layer 0 (AGS paper footnote)."""
    layers = list(range(1, fit["num_layers"]))
    if attention_only and fit.get("attention_layers"):
        attn_set = set(int(l) for l in fit["attention_layers"])
        layers = [l for l in layers if l in attn_set]
    return layers


def select_layers(fit: dict, settings: SteerSettings) -> list[int]:
    """Select layers to steer under `settings`, returned in ascending layer order."""
    candidates = candidate_layers(fit, attention_only=settings.attention_only)
    if settings.k is None:
        return candidates
    # Rank by concept enrichment first, breaking ties with RFM validation correlation.
    key = lambda layer: (-fit["enrichment"][layer], -fit["val_r"][layer])
    return sorted(sorted(candidates, key=key)[:settings.k])


def strength_unit(fit: dict) -> float:
    """Return `m`: median residual norm across all candidate layers (independent of `k`)."""
    unit = statistics.median(float(fit["resid_norm"][layer]) for layer in candidate_layers(fit))
    if not unit > 0:
        raise ValueError("no positive residual norm found in fit")
    return unit


def _normalized_directions(directions, layers: list[int], unit: float) -> dict[int, torch.Tensor]:
    out = {}
    for layer in layers:
        vec = directions[layer].float()
        vec = vec / vec.norm().clamp_min(1e-8)
        out[int(layer)] = (vec * unit).unsqueeze(0).contiguous()
    return out


def steering_vector(fit: dict, layers: list[int], *, directions=None):
    """Build a toolkit `SteeringVector` holding `m * u_l` (`[1, D]`, float32) per layer."""
    from steerability.algorithms.state_control.common.steering_vector import SteeringVector

    unit = strength_unit(fit)
    vecs = fit["directions"] if directions is None else directions
    return SteeringVector(
        model_type=str(fit["model_type"]),
        directions=_normalized_directions(vecs, layers, unit),
    )


def build_adapter(fit: dict, settings: SteerSettings, *, directions=None):
    """Build an `ActivationAdapter` control applying `fit` under `settings`."""
    from steerability.algorithms.state_control.activation_adapter.control import ActivationAdapter
    from steerability.algorithms.state_control.common.transforms import AdditiveTransform

    layers = select_layers(fit, settings)
    transform = AdditiveTransform(
        steering_vector(fit, layers, directions=directions),
        strength=float(settings.alpha),
    )
    return ActivationAdapter(
        transform=transform,
        layer_ids=layers,
        hook_point="layer_output",
        token_scope=settings.token_scope,
    )


def build_pipeline(
    fit: dict,
    settings: SteerSettings | None,
    *,
    directions=None,
    model=None,
    tokenizer=None,
):
    """Build a `SteeringPipeline` on the fit's base model (`settings=None` = unsteered)."""
    from steerability.algorithms.core.steering_pipeline import SteeringPipeline

    from starterkit.backends import pipeline_kwargs

    model_id = fit["model"]
    controls = [] if settings is None else [build_adapter(fit, settings, directions=directions)]
    kwargs = pipeline_kwargs(model_id)
    if model is not None:
        return SteeringPipeline(
            model_name_or_path=model_id,
            controls=controls,
            model=model,
            tokenizer=tokenizer,
            hf_model_kwargs=kwargs["hf_model_kwargs"],
        )
    return SteeringPipeline(model_name_or_path=model_id, controls=controls, **kwargs)


def describe(fit: dict, settings: SteerSettings, *, method: str = "ags") -> dict:
    """Summarize layers and per-layer fit statistics for reports and the method card."""
    layers = select_layers(fit, settings)
    unit = strength_unit(fit)
    return {
        "method": method,
        "settings": settings.name,
        "layers": layers,
        "alpha": settings.alpha,
        "epsilon": round(settings.alpha * unit, 4),
        "token_scope": settings.token_scope,
        "attention_only": settings.attention_only,
        "per_layer": {
            layer: {
                "token": fit["tail_tokens"][fit["token_index"][layer]],
                "enrichment": round(float(fit["enrichment"][layer]), 4),
                "val_r": round(float(fit["val_r"][layer]), 4),
                "resid_norm": round(float(fit["resid_norm"][layer]), 2),
            }
            for layer in layers
        },
    }


# ---------------------------------------------------------------------------------------------
# Prompt-shift directions (`ags.psr_cosine` -> `psr/prompt_shift.pt`)
# ---------------------------------------------------------------------------------------------

def load_shift(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def build_shift_pipeline(
    fit: dict,
    shift: dict,
    settings: SteerSettings,
    *,
    use_increment: bool = False,
    model=None,
    tokenizer=None,
):
    """Build an `ActivationAdapter` pipeline using unit prompt-shift directions from `psr_cosine`."""
    key = "incremental_directions" if use_increment and "incremental_directions" in shift else "directions"
    return build_pipeline(fit, settings, directions=shift[key], model=model, tokenizer=tokenizer)


# ---------------------------------------------------------------------------------------------
# PSR: trained token-specific edit (`ags.psr_train`) as the custom control in `controls/`
# ---------------------------------------------------------------------------------------------

def load_psr(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def psr_epoch(psr: dict) -> int | None:
    """Return the training epoch stored in a PSR artifact (`psr.pt` holds the best epoch)."""
    epoch = psr.get("epoch", psr.get("best_epoch"))
    return None if epoch is None else int(epoch)


def psr_mode(psr: dict) -> str:
    """Return `"probe"` when `z` was frozen (`--probe-only`), else `"full"`."""
    return "full" if psr.get("psr_config", {}).get("train_z", True) else "probe"


def psr_name(psr: dict, alpha: float) -> str:
    """Human-readable arm name, e.g. `psr-probe-e3-top16-a1.5-all`."""
    epoch = psr_epoch(psr)
    tag = f"-e{epoch}" if epoch is not None else ""
    return f"psr-{psr_mode(psr)}{tag}-top{len(psr['layers'])}-a{alpha:g}-{psr['token_scope']}"


def wrap_ags_as_psr(
    fit: dict,
    settings: SteerSettings,
    *,
    directions=None,
    source_method: str = "ags",
    max_push_frac: float | None = None,
) -> dict:
    """Represent a static AGS or prompt-shift edit as a constant-gate PSR artifact.

    With `w = 0` and `b = 1`, `ReLU(w . h/||h|| + b) == 1` everywhere, so
    `PromptSteeringReplacement` applies the exact additive edit `h + alpha * m * u_l`.
    This lets mixed-method submissions keep one identical control sequence across all
    three models so `check-submission` passes.
    """
    layers = select_layers(fit, settings)
    unit = strength_unit(fit)
    vecs = fit["directions"] if directions is None else directions
    z = torch.stack([
        (vecs[layer].float() / vecs[layer].float().norm().clamp_min(1e-8)) * unit
        for layer in layers
    ])
    return {
        "model": fit["model"],
        "layers": layers,
        "token_scope": settings.token_scope,
        "z": z,
        "w": torch.zeros_like(z),
        "b": torch.ones(len(layers), dtype=torch.float32),
        "epoch": 0,
        "wrapped_method": source_method,
        "psr_config": {
            "train_z": False,
            "max_push_frac": max_push_frac,
            "objective": "constant_ags",
        },
        "fit_config": fit["config"],
    }


def build_psr_control(psr: dict, alpha: float):
    """Instantiate `PromptSteeringReplacement` from a PSR artifact at global strength `alpha`."""
    import controls  # noqa: F401  (registers the custom control)
    from controls import PromptSteeringReplacement

    return PromptSteeringReplacement(
        layer_ids=[int(layer) for layer in psr["layers"]],
        z=psr["z"].float().contiguous(),
        w=psr["w"].float().contiguous(),
        b=psr["b"].float().contiguous(),
        alpha=float(alpha),
        token_scope=psr["token_scope"],
        max_push_frac=psr.get("psr_config", {}).get("max_push_frac"),
    )


def build_psr_pipeline(psr: dict, alpha: float, *, model=None, tokenizer=None):
    """Build a `SteeringPipeline` with the PSR custom control."""
    from steerability.algorithms.core.steering_pipeline import SteeringPipeline

    from starterkit.backends import pipeline_kwargs

    model_id = psr["model"]
    controls = [build_psr_control(psr, alpha)]
    kwargs = pipeline_kwargs(model_id)
    if model is not None:
        return SteeringPipeline(
            model_name_or_path=model_id,
            controls=controls,
            model=model,
            tokenizer=tokenizer,
            hf_model_kwargs=kwargs["hf_model_kwargs"],
        )
    return SteeringPipeline(model_name_or_path=model_id, controls=controls, **kwargs)


def describe_psr(psr: dict, alpha: float) -> dict:
    cfg = psr.get("psr_config", {})
    return {
        "settings": psr_name(psr, alpha),
        "method": psr.get("wrapped_method", "psr"),
        "layers": [int(layer) for layer in psr["layers"]],
        "alpha": alpha,
        "token_scope": psr["token_scope"],
        "mode": psr_mode(psr),
        "objective": cfg.get("objective", "mse"),
        "z_init": psr.get("init", {}).get("z_init", cfg.get("z_init", "ags")),
        "keep_coef": cfg.get("keep_coef", 0.0),
        "max_push_frac": cfg.get("max_push_frac"),
        "epoch": psr_epoch(psr),
        "val_relative_error": psr.get("val", psr.get("best_val")),
        "b": [round(float(v), 4) for v in psr["b"]],
    }
