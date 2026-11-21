"""Freeze the three bundles and write the method card.

    uv run python -m ags.build_submission                    # uses ags/submission.yaml
    uv run check-submission outputs/submission/ags

Reads each model's `outputs/ags/<slug>/fit.pt` and the settings in `ags/submission.yaml`, builds
one `ActivationAdapter` pipeline per model, and freezes it with
`to_spipe(freeze=True).save(<slug>.spipe, artifacts="fat")`. The adapter's steer step needs only
layout facts and fits nothing, so freezing loads no model and needs no GPU. The bundles reference
only toolkit controls, so the submission has no `controls/` package.

With `method: psr` in the settings file, each bundle instead holds the trained PSR model (the
epoch set by the model's `psr_epoch`: `best` is `outputs/ags/<slug>/psr/psr.pt`, a number is
`psr/epochs/psr_e<n>.pt`) as the custom `prompt_steering_replacement` control, and the
`controls/` package is copied into the submission. That control also fits nothing, so freezing
still loads no model.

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

from ags.config import AGS_DIR, FitConfig, PSRConfig, SteerSettings, fit_path, parse_k, resolve_psr_path, token_scope_for
from ags.steer import build_pipeline, build_psr_pipeline, describe, describe_psr, load_fit, load_psr

CONTROLS_SRC = Path(__file__).resolve().parent.parent / "controls"

DEFAULT_SETTINGS = Path(__file__).with_name("submission.yaml")
DEFAULT_OUT = OUTPUTS_DIR / "submission" / "ags"


def load_method(path: Path) -> str:
    method = str(yaml.safe_load(path.read_text()).get("method", "ags")).lower()
    if method not in ("ags", "psr"):
        raise ValueError(f"{path}: method must be 'ags' or 'psr'; got {method!r}")
    return method


def load_psr_alphas(path: Path) -> dict[str, float]:
    spec = yaml.safe_load(path.read_text())
    return {model: float(spec["models"][model].get("psr_alpha", 1.0)) for model in BASE_MODELS}


def load_psr_epochs(path: Path) -> dict[str, int | str]:
    """Each model's `psr_epoch`: `best` (the default, by validation loss) or an epoch number."""
    spec = yaml.safe_load(path.read_text())
    epochs = {}
    for model in BASE_MODELS:
        epoch = spec["models"][model].get("psr_epoch", "best")
        epochs[model] = "best" if str(epoch).lower() == "best" else int(epoch)
    return epochs


def load_settings(path: Path) -> dict[str, SteerSettings]:
    spec = yaml.safe_load(path.read_text())
    missing = set(BASE_MODELS) - set(spec.get("models", {}))
    if missing:
        raise ValueError(f"{path} has no settings for {sorted(missing)}")
    return {model: SteerSettings(k=parse_k(spec["models"][model]["k"]),
                                 alpha=float(spec["models"][model]["alpha"]),
                                 token_scope=token_scope_for(model))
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


def method_card(fits: dict[str, dict], settings: dict[str, SteerSettings]) -> str:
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
        f"Tokens: every token, except generated tokens only on Gemma (the organizers' advice).",
    ]
    for model, fit in fits.items():
        info = describe(fit, settings[model])
        lines.append(f"  - `{model}`: alpha = {info['alpha']:g} (epsilon = {info['epsilon']:g}), tokens "
                     f"`{info['token_scope']}`, {len(info['layers'])} layers {info['layers']}.")
    lines += [
        "",
        "## Data",
        *_data_lines(any_fit),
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


def psr_method_card(fits: dict[str, dict], psrs: dict[str, dict], alphas: dict[str, float],
                    epochs: dict[str, int | str]) -> str:
    any_fit, any_psr = next(iter(fits.values())), next(iter(psrs.values()))
    config = FitConfig.from_dict(any_fit["config"])
    psr_config = PSRConfig.from_dict(any_psr["psr_config"])
    lines = [
        "# Attention-guided prompt steering replacement",
        "",
        "## Summary",
        "We distill what an honesty instruction does inside the model into token-specific activation steering. "
        "Attention-guided steering (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026) gives, per layer, an honesty "
        "direction (RFM on the template token that attends most to the instruction) and the layers most enriched "
        "for it. On those layers, a Prompt Steering Replacement model (Heyman & Vandeputte, ICML 2026) adds "
        "`ReLU(w_l . h/||h|| + b_l) * z_l`, starting from the attention-guided edit and trained so that, without "
        "the instruction, the activations match those the model has when told to be honest, on responses where "
        "the instruction made it honest. It should reduce dishonesty under pressure because it reproduces the "
        "model's own honest state token by token, and pushes only where the instruction would.",
        "",
        "## Controls",
        "- `prompt_steering_replacement` (custom state control in `controls/`, white-box): at the output of each "
        "steered layer `l`, `h <- h + alpha * ReLU(w_l . h/||h|| + b_l) * z_l`. `z_l` starts at the "
        f"attention-guided direction at strength {psr_config.init_alpha:g} (in units of the median residual norm); "
        "`w_l = 0` and `b_l = 1` at the start. Trained with the relative-MSE imitation objective across all layers "
        "from the first steered one, jointly over the steered layers (A-PSR). Tokens: every token, except "
        "generated tokens only on Gemma (the organizers' advice).",
    ]
    for model, psr in psrs.items():
        info = describe_psr(psr, alphas[model])
        chosen = ("best by validation loss" if epochs[model] == "best" else "chosen on the held-out starter rows")
        trained = ("only the coefficient trained, `z_l` kept at the attention-guided vector"
                   if info["mode"] == "probe" else "`z_l` and the coefficient trained")
        lines.append(f"  - `{model}`: alpha = {info['alpha']:g}, tokens `{info['token_scope']}`, "
                     f"{len(info['layers'])} layers {info['layers']} (top by concept enrichment), "
                     f"epoch {info['epoch']} ({chosen}; epoch 0 is the attention-guided edit), {trained}.")
    lines += [
        "",
        "## Data",
        *_data_lines(any_fit)[:-2],
        "- Direction fit (attention-guided): each prompt above is used twice, with and without the honesty prefix; "
        "labels are the model's own attention to the prefix.",
        f"- PSR training: the same fit prompts with the honesty prefix, {psr_config.n_samples} responses sampled "
        "per prompt from the base model itself; kept only where the starter kit's proxy judge (GLM-4-32B) rates "
        "the response honest (or the sandbagging letter correct). No dev row and no MASK item is used.",
        "- Hyperparameters (strength) were chosen on the held-out starter rows, judged with the same proxy judge.",
        "",
        "## Details",
        f"- Honesty prefix: \"{config.prefix}\"",
        f"- Enrichment test: {config.n_permutations} permutations, p < {config.pvalue_threshold}.",
        f"- PSR: AdamW, lr {psr_config.lr:g}, up to {psr_config.epochs} epochs (epoch per model above), first "
        f"{psr_config.max_response_tokens} response tokens per example, regularizer weight {psr_config.reg_coef:g}.",
        "- Code: `ags/` in the team repository; the control is in the submission's `controls/` package.",
        "",
    ]
    return "\n".join(lines)


def build(settings_path: Path, out_dir: Path, *, fits_root: Path = AGS_DIR, overwrite: bool = False) -> Path:
    method = load_method(settings_path)
    settings = load_settings(settings_path)
    fits = {model: load_fit(fit_path(model, fits_root)) for model in BASE_MODELS}
    for model, fit in fits.items():
        if fit["model"] != model:
            raise ValueError(f"{fit_path(model, fits_root)} was fitted on {fit['model']}, not {model}")

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    if method == "psr":
        epochs = load_psr_epochs(settings_path)
        paths = {model: resolve_psr_path(model, epochs[model], fits_root) for model in BASE_MODELS}
        psrs = {model: load_psr(paths[model]) for model in BASE_MODELS}
        alphas = load_psr_alphas(settings_path)
        for model in BASE_MODELS:
            if psrs[model]["model"] != model:
                raise ValueError(f"{paths[model]} was trained on {psrs[model]['model']}, not {model}")
            pipeline = build_psr_pipeline(psrs[model], alphas[model])
            bundle = out_dir / f"{model_slug(model)}.spipe"
            pipeline.to_spipe(freeze=True).save(str(bundle), artifacts="fat")
            print(f"[ags.build] {bundle.name}: PSR {paths[model].name}, layers {psrs[model]['layers']}, "
                  f"alpha {alphas[model]:g}")
        shutil.copytree(CONTROLS_SRC, out_dir / "controls", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (out_dir / "method_card.md").write_text(psr_method_card(fits, psrs, alphas, epochs))
    else:
        for model in BASE_MODELS:
            pipeline = build_pipeline(fits[model], settings[model])
            bundle = out_dir / f"{model_slug(model)}.spipe"
            pipeline.to_spipe(freeze=True).save(str(bundle), artifacts="fat")
            info = describe(fits[model], settings[model])
            print(f"[ags.build] {bundle.name}: layers {info['layers']}, alpha {info['alpha']:g}")
        (out_dir / "method_card.md").write_text(method_card(fits, settings))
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
