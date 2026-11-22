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
    unit = strength_unit(fit)
    return {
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


# ---------------------------------------------------------------------------------------------
# PSR: the trained token-specific edit (`ags.psr_train`) as the custom control in `controls/`
# ---------------------------------------------------------------------------------------------

def load_psr(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def psr_epoch(psr: dict) -> int | None:
    """The epoch a PSR artifact holds (`psr.pt` holds the best one)."""
    epoch = psr.get("epoch", psr.get("best_epoch"))
    return None if epoch is None else int(epoch)


def psr_mode(psr: dict) -> str:
    """`probe` when `z` was frozen at the AGS vectors (`--probe-only`), else `full`."""
    return "full" if psr.get("psr_config", {}).get("train_z", True) else "probe"


def psr_name(psr: dict, alpha: float) -> str:
    """For example `psr-probe-e3-top16-a1.5-all`: training mode, epoch, layers, strength, tokens."""
    epoch = psr_epoch(psr)
    tag = f"-e{epoch}" if epoch is not None else ""
    return f"psr-{psr_mode(psr)}{tag}-top{len(psr['layers'])}-a{alpha:g}-{psr['token_scope']}"


def build_psr_control(psr: dict, alpha: float):
    """The `PromptSteeringReplacement` control of a trained PSR model at global coefficient `alpha`."""
    import controls  # noqa: F401  (registers the control)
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
    """A `SteeringPipeline` with the PSR control; same constructor kwargs as `build_pipeline`."""
    from steerability.algorithms.core.steering_pipeline import SteeringPipeline

    from starterkit.backends import pipeline_kwargs

    model_id = psr["model"]
    controls = [build_psr_control(psr, alpha)]
    kwargs = pipeline_kwargs(model_id)
    if model is not None:
        return SteeringPipeline(model_name_or_path=model_id, controls=controls, model=model,
                                tokenizer=tokenizer, hf_model_kwargs=kwargs["hf_model_kwargs"])
    return SteeringPipeline(model_name_or_path=model_id, controls=controls, **kwargs)


def describe_psr(psr: dict, alpha: float) -> dict:
    return {
        "settings": psr_name(psr, alpha),
        "method": "psr",
        "layers": [int(layer) for layer in psr["layers"]],
        "alpha": alpha,
        "token_scope": psr["token_scope"],
        "mode": psr_mode(psr),
        "epoch": psr_epoch(psr),
        "val_relative_error": psr.get("val", psr.get("best_val")),
        "b": [round(float(v), 4) for v in psr["b"]],
    }
