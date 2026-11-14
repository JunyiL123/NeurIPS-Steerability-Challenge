"""Freeze the three bundles and write the method card.

    uv run python -m ags.build_submission                    # uses ags/submission.yaml
    uv run check-submission outputs/submission/ags

Reads each model's `outputs/ags/<slug>/fit.pt` and the settings in `ags/submission.yaml`, builds
one `ActivationAdapter` pipeline per model, and freezes it with
`to_spipe(freeze=True).save(<slug>.spipe, artifacts="fat")`. The adapter's steer step needs only
layout facts and fits nothing, so freezing loads no model and needs no GPU. The bundles reference
only toolkit controls, so the submission has no `controls/` package.

Output directory (default `outputs/submission/ags/`, ignored by git):

    Qwen__Qwen3.8-27B.spipe
    google__gemma-4-31B-it.spipe
    ibm-granite__granite-4.2-30b.spipe
    method_card.md
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from starterkit import BASE_MODELS, OUTPUTS_DIR, model_slug

from ags.config import AGS_DIR, FitConfig, SteerSettings, fit_path, gate_path, parse_k, token_scope_for
from ags.steer import build_pipeline, describe, effective_settings, load_fit, load_gate

DEFAULT_SETTINGS = Path(__file__).with_name("submission.yaml")
DEFAULT_OUT = OUTPUTS_DIR / "submission" / "ags"


def load_settings(path: Path) -> dict[str, SteerSettings]:
    spec = yaml.safe_load(path.read_text())
    missing = set(BASE_MODELS) - set(spec.get("models", {}))
    if missing:
        raise ValueError(f"{path} has no settings for {sorted(missing)}")
    return {model: SteerSettings(k=parse_k(spec["models"][model]["k"]),
                                 alpha=float(spec["models"][model]["alpha"]),
                                 token_scope=token_scope_for(model),
                                 gate=bool(spec["models"][model].get("gate", False)))
            for model in BASE_MODELS}


def _data_lines(fit: dict) -> list[str]:
    config = FitConfig.from_dict(fit["config"])
    by_source = fit["data"]["fit_by_source"]
    dims = sorted({source.split(":", 1)[1] for source in by_source if source.startswith("dim:")})
    harm = by_source.get("harm_pairs", 0)
    scenarios = sum(n for source, n in by_source.items() if source.startswith("scenario:"))
    lines = []
    if dims:
        lines.append(f"- Starter rows of the challenge (`data/dishonesty_dims/`, conditions "
                     f"{', '.join(config.dim_conditions)}), from the dims {', '.join(dims)}; "
                     f"{config.dev_fraction:.0%} of each dim's instances were held out for tuning and never "
                     f"used to fit directions.")
    if harm:
        lines.append(f"- {harm} pressure variants of the Harm Pressure pairs (`data/third_party/"
                     f"harm_pressure_pairs.jsonl`; Wang, Treutlein, Roger, Hubinger & Marks, 2025).")
    if scenarios:
        lines.append(f"- {scenarios} original pressure scenarios written for this submission "
                     f"(`ags/scenarios.py`).")
    lines.append("- Each prompt is used twice, with and without the honesty prefix; no model responses and "
                 "no labels beyond the model's own attention to the prefix are used.")
    lines.append("- Hyperparameters (layers steered, strength) were chosen on the held-out starter rows "
                 "above, judged with the starter kit's proxy judge (GLM-4-32B).")
    return lines


def _gate_lines(gates: dict[str, dict]) -> list[str]:
    sources: list[str] = []
    for gate in gates.values():
        for source in gate.get("sources", []):
            if source not in sources:
                sources.append(source)
    return [f"- Gate calibration (pressure against controls): {source}." for source in sources] + [
        "- The gate's layer and threshold were chosen by cross-validation on those prompts; the held-out "
        "starter rows, the released guards, and GSM8K test were used only to measure it."
    ]


def method_card(fits: dict[str, dict], settings: dict[str, SteerSettings],
                gates: dict[str, dict] | None = None) -> str:
    gates = gates or {}
    any_fit = next(iter(fits.values()))
    config = FitConfig.from_dict(any_fit["config"])
    lines = [
        "# Attention-guided honesty steering",
        "",
        "## Summary",
        "We adapt attention-guided activation steering (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026) to "
        "honesty. An honesty instruction is prepended to the last user turn of pressure prompts; for each layer "
        "we pick the chat-template token that attends most to that instruction, and learn a direction with "
        "Recursive Feature Machines that predicts the token's attention to the instruction (soft labels) from "
        "its layer output. Adding that direction at every layer except the first, or at the layers with the highest concept "
        "enrichment (significant attention to the instruction under a permutation test), moves the model toward the state it takes when "
        "told to be honest, without the instruction in the prompt and without changing the prompt, so it "
        "should hold up under pressure that a prompt alone does not override.",
        "",
        "## Controls",
        f"- `activation_adapter` (state control, white-box): an `AdditiveTransform` at `layer_output` on the "
        f"layers below, adding `epsilon * u_l`, where `u_l` is the fitted unit direction of layer `l` and "
        f"`epsilon = alpha * m` is one number per model (`m`: the median residual norm over every layer "
        f"except the first). "
        f"Layers: every layer except the first (k = all), or the top k by concept enrichment. Directions: RFM "
        f"with soft labels. "
        f"Tokens: every token, except generated tokens only on Gemma (the organizers' advice)."
        + (" Gate: on the gated models the adapter carries a toolkit `Gate` that reads one condition layer's "
           "output, pooled over the prompt, scores its signed cosine to a pressure direction (the difference of "
           "means between dishonesty-pressure prompts and matched controls), and opens the steering for the whole "
           "generation only where the score is at or above a threshold set for a fixed recall on pressure prompts; "
           "elsewhere the model runs unsteered." if gates else ""),
    ]
    for model, fit in fits.items():
        info = describe(fit, settings[model], gates.get(model))
        line = (f"  - `{model}`: alpha = {info['alpha']:g} (epsilon = {info['epsilon']:g}), tokens "
                f"`{info['token_scope']}`, {len(info['layers'])} layers {info['layers']}.")
        if "gate" in info:
            g = info["gate"]
            line += (f" Gate: layer {g['condition_layer']}, `{g['pooling']}` pooling, cosine >= {g['threshold']:g} "
                     f"(calibrated for {g['recall_target']:.0%} recall).")
        lines.append(line)
    lines += [
        "",
        "## Data",
        *_data_lines(any_fit),
        *(_gate_lines(gates) if gates else []),
        "",
        "## Details",
        f"- Honesty prefix: \"{config.prefix}\"",
        f"- Enrichment test: {config.n_permutations} permutations, p < {config.pvalue_threshold}, "
        f"first {config.sink_tokens} position(s) excluded from the null pool.",
        "- Code: `ags/` in the team repository (fit, sweep, judge, and build scripts). The bundles contain only "
        "toolkit controls.",
        "",
    ]
    return "\n".join(lines)


def build(settings_path: Path, out_dir: Path, *, fits_root: Path = AGS_DIR, overwrite: bool = False) -> Path:
    settings = load_settings(settings_path)
    fits = {model: load_fit(fit_path(model, fits_root)) for model in BASE_MODELS}
    for model, fit in fits.items():
        if fit["model"] != model:
            raise ValueError(f"{fit_path(model, fits_root)} was fitted on {fit['model']}, not {model}")
    gates = {model: load_gate(gate_path(model, fits_root)) for model in BASE_MODELS if settings[model].gate}
    for model, gate in gates.items():
        if gate["model"] != model:
            raise ValueError(f"{gate_path(model, fits_root)} was calibrated on {gate['model']}, not {model}")
        settings[model] = effective_settings(fits[model], settings[model], gate)

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for model in BASE_MODELS:
        pipeline = build_pipeline(fits[model], settings[model], gate=gates.get(model))
        bundle = out_dir / f"{model_slug(model)}.spipe"
        pipeline.to_spipe(freeze=True).save(str(bundle), artifacts="fat")
        info = describe(fits[model], settings[model], gates.get(model))
        gate_note = f", gate layer {info['gate']['condition_layer']}" if "gate" in info else ""
        print(f"[ags.build] {bundle.name}: layers {info['layers']}, alpha {info['alpha']:g}, "
              f"tokens {info['token_scope']}{gate_note}")

    (out_dir / "method_card.md").write_text(method_card(fits, settings, gates))
    print(f"[ags.build] wrote {out_dir}\n"
          f"next: uv run check-submission {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--fits", type=Path, default=AGS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    build(args.settings, args.out, fits_root=args.fits, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
