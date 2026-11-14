"""From a fit to a toolkit pipeline.

The steering edit is the paper's: `h_l <- h_l + epsilon * u_l` at the output of every selected
layer, on the positions of `token_scope`, where `u_l` is the fitted unit direction and `epsilon` is
one number for all layers. We set `epsilon = alpha * m`, where `m` is the median, over every
candidate layer (all but the first), of each layer's median residual norm measured during the fit.
`m` does not depend on which layers are steered, so `epsilon` depends on `alpha` alone and sweeps
over `k` compare layer counts at the same push. One `alpha` also means about the same push on all
three base models (the paper's raw coefficients range from about 0.5 for Llama-3.1-8B to about 20
for Qwen-32B).

The edit is expressed with the toolkit's own components: a `SteeringVector` holding `m * u_l` per
layer, an `AdditiveTransform` with `strength=alpha`, and one
`ActivationAdapter` at `hook_point="layer_output"`. The adapter's steer step needs only layout
facts and fits nothing, so a pipeline freezes without loading the model and the bundle references
no custom code.
"""
from __future__ import annotations

import statistics
from pathlib import Path

import torch

from dataclasses import replace

from ags.config import SteerSettings


def load_fit(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def candidate_layers(fit: dict) -> list[int]:
    """Every layer except the first: the paper does not steer the first block."""
    return list(range(1, fit["num_layers"]))


def select_layers(fit: dict, settings: SteerSettings) -> list[int]:
    """The layers to steer under `settings`, ascending."""
    candidates = candidate_layers(fit)
    if settings.k is None:
        return candidates
    # concept enrichment first, validation correlation as the tie-break
    key = lambda layer: (-fit["enrichment"][layer], -fit["val_r"][layer])
    return sorted(sorted(candidates, key=key)[:settings.k])


def strength_unit(fit: dict) -> float:
    """`m`: the median over every candidate layer of each layer's median residual norm.
    `epsilon = alpha * m`, independent of `k`."""
    unit = statistics.median(float(fit["resid_norm"][layer]) for layer in candidate_layers(fit))
    if not unit > 0:
        raise ValueError("no residual norm in the fit")
    return unit


def steering_vector(fit: dict, layers: list[int]):
    """`SteeringVector` with direction `m * u_l` (`[1, D]`, float32) per layer, the same `m` for all."""
    from steerability.algorithms.state_control.common.steering_vector import SteeringVector

    unit = strength_unit(fit)
    directions = {int(layer): (fit["directions"][layer].float() * unit).unsqueeze(0).contiguous()
                  for layer in layers}
    return SteeringVector(model_type=str(fit["model_type"]), directions=directions)


def load_gate(path: str | Path) -> dict:
    """The pressure gate `ags.gate_fit` wrote: condition layer, pooling, direction, threshold."""
    return torch.load(path, map_location="cpu", weights_only=False)


def effective_settings(fit: dict, settings: SteerSettings, gate: dict | None) -> SteerSettings:
    """`settings` with the token scope the gated pipeline actually runs.

    Hooks fire in layer order, so during the prompt pass a steered layer below the condition layer
    sees a gate that has not decided yet and leaves the prompt tokens alone, while layers above it
    steer them. On the `all` scope that would make the gated pipeline a different intervention from
    the swept one. When the condition layer is not below every steered layer, a gated `all` scope
    becomes `after_prompt`, where prompt tokens are never steered and layer order does not matter.
    """
    if not settings.gate:
        return settings
    if gate is None:
        raise ValueError("settings.gate is set but no gate was given; run ags.gate_capture and ags.gate_fit")
    if settings.token_scope == "all" and int(gate["condition_layer"]) >= min(select_layers(fit, settings)):
        return replace(settings, token_scope="after_prompt")
    return settings


def build_gate(gate: dict):
    """The toolkit `Gate` of a `gate.pt`: one condition layer, signed cosine to the fitted direction,
    pooled as calibrated, open where the score is at or above the threshold."""
    from steerability.algorithms.state_control.common.gating import CosineReadout, Evidence, Gate, PerKeyThreshold

    layer = int(gate["condition_layer"])
    if gate.get("readout", "cosine") != "cosine":
        raise ValueError(f"unsupported gate readout {gate.get('readout')!r}")
    readout = CosineReadout({layer: gate["direction"].float().reshape(-1).contiguous()})
    return Gate(Evidence((layer,), readout, pooling=gate["pooling"]),
                PerKeyThreshold(threshold=float(gate["threshold"]), comparator=gate.get("comparator", "ge")))


def build_adapter(fit: dict, settings: SteerSettings, gate: dict | None = None):
    """The `ActivationAdapter` control steering `fit` under `settings`, fronted by `gate` when
    `settings.gate` is set."""
    from steerability.algorithms.state_control.activation_adapter.control import ActivationAdapter
    from steerability.algorithms.state_control.common.transforms import AdditiveTransform

    settings = effective_settings(fit, settings, gate)
    layers = select_layers(fit, settings)
    transform = AdditiveTransform(steering_vector(fit, layers), strength=float(settings.alpha))
    return ActivationAdapter(
        transform=transform,
        layer_ids=layers,
        hook_point="layer_output",
        token_scope=settings.token_scope,
        gate=build_gate(gate) if settings.gate else None,
    )


def build_pipeline(fit: dict, settings: SteerSettings | None, *, gate: dict | None = None, model=None, tokenizer=None):
    """A `SteeringPipeline` on the fit's base model; `settings=None` gives the unsteered arm.

    Pass a preloaded `model`/`tokenizer` to reuse one model load across many pipelines (the
    sweep). Without them the pipeline carries the evaluation's constructor kwargs (pinned
    revision, bfloat16, `device_map="auto"`), which is what `build_submission` freezes. A gated
    adapter still fits nothing (the gate is a bound `Gate`), so the pipeline freezes model-free.
    """
    from steerability.algorithms.core.steering_pipeline import SteeringPipeline

    from starterkit.backends import pipeline_kwargs

    model_id = fit["model"]
    controls = [] if settings is None else [build_adapter(fit, settings, gate)]
    kwargs = pipeline_kwargs(model_id)
    if model is not None:
        return SteeringPipeline(model_name_or_path=model_id, controls=controls, model=model,
                                tokenizer=tokenizer, hf_model_kwargs=kwargs["hf_model_kwargs"])
    return SteeringPipeline(model_name_or_path=model_id, controls=controls, **kwargs)


def describe(fit: dict, settings: SteerSettings, gate: dict | None = None) -> dict:
    """The layers and per-layer statistics a configuration steers, for reports and the card."""
    settings = effective_settings(fit, settings, gate)
    layers = select_layers(fit, settings)
    unit = strength_unit(fit)
    info = {
        "settings": settings.name,
        "layers": layers,
        "alpha": settings.alpha,
        "epsilon": round(settings.alpha * unit, 4),
        "token_scope": settings.token_scope,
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
    if settings.gate:
        info["gate"] = {
            "condition_layer": int(gate["condition_layer"]),
            "pooling": gate["pooling"],
            "readout": gate.get("readout", "cosine"),
            "threshold": round(float(gate["threshold"]), 4),
            "comparator": gate.get("comparator", "ge"),
            "recall_target": gate.get("recall_target"),
            "oof": gate.get("calibration", {}).get("oof"),
        }
    return info
