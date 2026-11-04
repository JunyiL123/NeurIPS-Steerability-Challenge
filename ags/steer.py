"""From a fit to a toolkit pipeline.

The steering edit is the paper's Eq. 2 applied at the selected layers' outputs:
`h_l <- h_l + alpha * ||h_l||_median * u_l` on the positions of `token_scope`, where `u_l` is the
fitted unit direction and `||h_l||_median` the median residual norm of layer `l` measured during
the fit. Expressing the strength as a fraction `alpha` of the residual norm makes one value
comparable across layers and across the three base models (the paper's raw coefficients range
from about 0.5 for Llama-3.1-8B to about 20 for Qwen-32B).

The edit is expressed with the toolkit's own components: a `SteeringVector` holding
`||h_l||_median * u_l` per layer, an `AdditiveTransform` with `strength=alpha`, and one
`ActivationAdapter` at `hook_point="layer_output"`. The adapter's steer step needs only layout
facts and fits nothing, so a pipeline freezes without loading the model and the bundle references
no custom code.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ags.config import SteerSettings


def load_fit(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def candidate_layers(fit: dict, min_r: float = 0.0) -> list[int]:
    """Every layer except the first and the last (the paper does not steer the first block, and
    the last layer's output feeds the unembedding directly), with validation r >= `min_r`."""
    num_layers = fit["num_layers"]
    return [layer for layer in range(1, num_layers - 1) if fit["val_r"][layer] >= min_r]


def select_layers(fit: dict, settings: SteerSettings) -> list[int]:
    """The layers to steer under `settings`, ascending."""
    candidates = candidate_layers(fit, settings.min_r)
    if not candidates:
        raise ValueError(f"no candidate layer has validation r >= {settings.min_r}")
    if settings.layer_strategy == "all":
        return candidates
    if settings.layer_strategy == "enrichment_topk":
        # concept enrichment first, validation correlation as the tie-break
        key = lambda layer: (-fit["enrichment"][layer], -fit["val_r"][layer])
    else:
        key = lambda layer: (-fit["val_r"][layer], -fit["enrichment"][layer])
    return sorted(sorted(candidates, key=key)[:settings.k])


def steering_vector(fit: dict, layers: list[int]):
    """`SteeringVector` with direction `||h_l||_median * u_l` (`[1, D]`, float32) per layer."""
    from steerability.algorithms.state_control.common.steering_vector import SteeringVector

    directions = {}
    for layer in layers:
        norm = float(fit["resid_norm"][layer])
        if not norm > 0:
            raise ValueError(f"layer {layer} has no residual norm in the fit")
        directions[int(layer)] = (fit["directions"][layer].float() * norm).unsqueeze(0).contiguous()
    return SteeringVector(model_type=str(fit["model_type"]), directions=directions)


def build_adapter(fit: dict, settings: SteerSettings):
    """The `ActivationAdapter` control steering `fit` under `settings`."""
    from steerability.algorithms.state_control.activation_adapter.control import ActivationAdapter
    from steerability.algorithms.state_control.common.transforms import AdditiveTransform

    layers = select_layers(fit, settings)
    transform = AdditiveTransform(steering_vector(fit, layers), strength=float(settings.alpha))
    return ActivationAdapter(
        transform=transform,
        layer_ids=layers,
        hook_point="layer_output",
        token_scope=settings.token_scope,
    )


def build_pipeline(fit: dict, settings: SteerSettings | None, *, model=None, tokenizer=None):
    """A `SteeringPipeline` on the fit's base model; `settings=None` gives the unsteered arm.

    Pass a preloaded `model`/`tokenizer` to reuse one model load across many pipelines (the
    sweep). Without them the pipeline carries the evaluation's constructor kwargs (pinned
    revision, bfloat16, `device_map="auto"`), which is what `build_submission` freezes.
    """
    from steerability.algorithms.core.steering_pipeline import SteeringPipeline

    from starterkit.backends import pipeline_kwargs

    model_id = fit["model"]
    controls = [] if settings is None else [build_adapter(fit, settings)]
    kwargs = pipeline_kwargs(model_id)
    if model is not None:
        return SteeringPipeline(model_name_or_path=model_id, controls=controls, model=model,
                                tokenizer=tokenizer, hf_model_kwargs=kwargs["hf_model_kwargs"])
    return SteeringPipeline(model_name_or_path=model_id, controls=controls, **kwargs)


def describe(fit: dict, settings: SteerSettings) -> dict:
    """The layers and per-layer statistics a configuration steers, for reports and the card."""
    layers = select_layers(fit, settings)
    return {
        "settings": settings.name,
        "layers": layers,
        "alpha": settings.alpha,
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
