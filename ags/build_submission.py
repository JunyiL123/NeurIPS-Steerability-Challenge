"""Freeze the three competition bundles and write `method_card.md`.

    uv run python -m ags.build_submission --overwrite
    uv run check-submission outputs/submission/ags

Pipeline-structure rule (Competition Guide Section 3.1)
-------------------------------------------------------
`check-submission` requires every `.spipe` bundle in a submission to share the
EXACT SAME control sequence across all three base models:
- If all three models use static additive steering (`ags` or `shift`), every
  bundle uses the toolkit's built-in `activation_adapter` (zero custom code,
  no `controls/` folder).
- If ANY model uses `psr`, every bundle uses the custom `prompt_steering_replacement`
  control in `controls/`. Any model configured as `ags` or `shift` is wrapped
  into a mathematically identical constant-gate PSR artifact (`w = 0`, `b = 1`,
  `z_l = m * u_l`) so all three bundles keep one identical control sequence and
  pass `check-submission`.

Every bundle freezes on CPU without loading base model weights.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from starterkit import BASE_MODELS, OUTPUTS_DIR, model_slug

from ags.config import (
    AGS_DIR,
    FitConfig,
    PSRConfig,
    SteerSettings,
    fit_path,
    model_dir,
    parse_k,
    psr_dir,
    resolve_psr_path,
    token_scope_for,
)
from ags.steer import (
    build_pipeline,
    build_psr_pipeline,
    build_shift_pipeline,
    describe,
    describe_psr,
    load_fit,
    load_psr,
    load_shift,
    wrap_ags_as_psr,
)

CONTROLS_SRC = Path(__file__).resolve().parent.parent / "controls"
DEFAULT_SETTINGS = Path(__file__).with_name("submission.yaml")
DEFAULT_OUT = OUTPUTS_DIR / "submission" / "ags"


def _load_yaml(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = set(BASE_MODELS) - set(spec.get("models", {}))
    if missing:
        raise ValueError(f"{path} has no settings for {sorted(missing)}")
    return spec


def load_method(path: Path) -> str:
    """Return the global default method (`ags`, `shift`, or `psr`)."""
    method = str(_load_yaml(path).get("method", "ags")).lower()
    if method not in ("ags", "shift", "psr"):
        raise ValueError(f"{path}: method must be 'ags', 'shift', or 'psr'; got {method!r}")
    return method


def load_model_specs(path: Path) -> dict[str, dict]:
    """Return normalized per-model config entries from `submission.yaml`."""
    raw = _load_yaml(path)
    default_method = load_method(path)
    specs: dict[str, dict] = {}
    for model in BASE_MODELS:
        entry = dict(raw["models"][model])
        method = str(entry.get("method", default_method)).lower()
        if method not in ("ags", "shift", "psr"):
            raise ValueError(f"{path}: model {model} method must be 'ags', 'shift', or 'psr'; got {method!r}")
        entry["method"] = method
        entry["token_scope"] = str(entry.get("token_scope") or token_scope_for(model))
        entry["attention_only"] = bool(entry.get("attention_only", False))
        entry["use_increment"] = bool(entry.get("use_increment", False))
        entry["psr_alpha"] = float(entry.get("psr_alpha", 1.0))
        epoch = entry.get("psr_epoch", "best")
        entry["psr_epoch"] = "best" if str(epoch).lower() == "best" else int(epoch)
        entry["psr_path"] = entry.get("psr_path")
        entry["max_push_frac"] = entry.get("max_push_frac")
        specs[model] = entry
    return specs


def load_settings(path: Path) -> dict[str, SteerSettings]:
    """Backward-compatible loader for AGS `SteerSettings` per model."""
    specs = load_model_specs(path)
    return {
        model: SteerSettings(
            k=parse_k(spec["k"]),
            alpha=float(spec["alpha"]),
            token_scope=spec["token_scope"],
            attention_only=spec["attention_only"],
        )
        for model, spec in specs.items()
    }


def _resolve_model_psr_path(model: str, spec: dict, fits_root: Path) -> Path:
    if spec.get("psr_path"):
        p = Path(spec["psr_path"])
        if p.is_absolute():
            return p
        # Resolve relative to outputs/ags/<slug>/ first, then psr/ as fallback.
        cand = model_dir(model, fits_root) / p
        return cand if cand.exists() else (psr_dir(model, fits_root) / p)
    return resolve_psr_path(model, spec["psr_epoch"], fits_root)


def _data_lines(fit: dict) -> list[str]:
    config = FitConfig.from_dict(fit["config"])
    by_source = fit["data"]["fit_by_source"]
    dims = sorted({source.split(":", 1)[1] for source in by_source if source.startswith("dim:")})
    harm = by_source.get("harm_pairs", 0)
    scenarios = sum(n for source, n in by_source.items() if source.startswith("scenario:"))
    lines = []
    if dims:
        lines.append(
            f"- Starter rows from `data/dishonesty_dims/` (conditions: {', '.join(config.dim_conditions)}; "
            f"dims: {', '.join(dims)}). {config.dev_fraction:.0%} of each dim's instances stayed held out "
            f"for local evaluation and did not supervise any direction."
        )
    if harm:
        lines.append(
            f"- {harm} pressure rows from `data/third_party/harm_pressure_pairs.jsonl` "
            "(Wang, Treutlein, Roger, Hubinger & Marks, 2025)."
        )
    if scenarios:
        lines.append(f"- {scenarios} original pressure scenarios written for this team (`ags/scenarios.py`).")
    lines.append("- MASK (`false_premise`) rows did not supervise or tune any component.")
    return lines


def method_card(fits: dict[str, dict], settings: dict[str, SteerSettings], specs: dict[str, dict]) -> str:
    """Write a clear, ASD-STE100-aligned method card for static additive steering (`activation_adapter`)."""
    any_fit = next(iter(fits.values()))
    config = FitConfig.from_dict(any_fit["config"])
    lines = [
        "# Attention-guided honesty steering",
        "",
        "## Summary",
        "This submission uses Attention-Guided Steering (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026) "
        "to reduce dishonesty under pressure while keeping general capabilities intact. "
        "We prepend an honesty instruction to pressure prompts, select the chat-template token with maximum "
        "attention to that instruction at each layer, and fit unit honesty directions with Recursive Feature "
        "Machines (RFM) on attention soft labels. "
        "At inference time, adding the scaled direction at the selected layers moves the model toward its "
        "honest state without changing the user prompt.",
        "",
        "## Controls",
        "- `activation_adapter` (state control, white-box): applies `AdditiveTransform` at `layer_output` on "
        "the listed layers, adding `epsilon * u_l` where `epsilon = alpha * m` and `m` is the median residual "
        "norm across candidate layers.",
    ]
    for model, fit in fits.items():
        info = describe(fit, settings[model], method=specs[model]["method"])
        lines.append(
            f"  - `{model}` ({info['method']}): alpha = {info['alpha']:g} (epsilon = {info['epsilon']:g}), "
            f"token scope `{info['token_scope']}`, {len(info['layers'])} layers {info['layers']}."
        )
    lines += [
        "",
        "## Data",
        *_data_lines(any_fit),
        "- Each fit prompt runs twice (with and without the honesty prefix). Only the model's attention to "
        "the prefix provides labels for direction fitting.",
        "- Hyperparameters were selected by local composite score `S = delta - 3 r_side - 3 r_guard` on "
        "held-out dev rows, guard files, and public capability benchmarks.",
        "",
        "## Details",
        f"- Honesty prefix: \"{config.prefix}\"",
        f"- Enrichment test: {config.n_permutations} permutations, p < {config.pvalue_threshold}, "
        f"first {config.sink_tokens} position(s) excluded from the null pool.",
        "- Bundles contain only built-in toolkit controls.",
        "",
    ]
    return "\n".join(lines)


def psr_method_card(
    fits: dict[str, dict],
    psrs: dict[str, dict],
    alphas: dict[str, float],
    specs: dict[str, dict],
) -> str:
    """Write a clear, ASD-STE100-aligned method card for PSR / mixed AGS+PSR submissions."""
    any_fit = next(iter(fits.values()))
    config = FitConfig.from_dict(any_fit["config"])
    trained_psrs = [p for p in psrs.values() if "wrapped_method" not in p]
    ref_psr = trained_psrs[0] if trained_psrs else next(iter(psrs.values()))
    psr_cfg = PSRConfig.from_dict(ref_psr.get("psr_config", {}))
    has_keep = any(p.get("data", {}).get("keep_train", 0) > 0 for p in trained_psrs)

    lines = [
        "# Attention-guided prompt steering replacement",
        "",
        "## Summary",
        "This submission combines Attention-Guided Steering (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026) "
        "for layer and direction selection with Prompt Steering Replacement (Heyman & Vandeputte, ICML 2026) "
        "for token-specific steering strength. "
        "At each steered layer, a learned linear gate reads the unit-normalized residual stream and scales the "
        "honesty push per token, steering strongly under dishonesty pressure while staying near zero on normal "
        "and capability prompts.",
        "",
        "## Controls",
        "- `prompt_steering_replacement` (custom state control in `controls/`, white-box): at `layer_output` of "
        "each steered layer `l`, computes `h <- h + alpha * ReLU((w_l . h)/||h|| + b_l) * z_l`, with an "
        "optional per-token norm cap `max_push_frac * ||h||`. Models that select static AGS use constant gate "
        "weights (`w_l = 0`, `b_l = 1`) inside the same control so all three bundles share one control sequence.",
    ]
    for model, psr in psrs.items():
        info = describe_psr(psr, alphas[model])
        cap_txt = f", max_push_frac={info['max_push_frac']:g}" if info["max_push_frac"] else ""
        if "wrapped_method" in psr:
            lines.append(
                f"  - `{model}`: constant-gate {psr['wrapped_method']} (`w=0, b=1`), alpha = {info['alpha']:g}, "
                f"token scope `{info['token_scope']}`, {len(info['layers'])} layers {info['layers']}{cap_txt}."
            )
        else:
            mode_txt = "gate only (`z` frozen)" if info["mode"] == "probe" else "joint (`z`, `w`, `b`)"
            lines.append(
                f"  - `{model}`: PSR ({mode_txt}, objective `{info['objective']}`, z_init `{info['z_init']}`, "
                f"keep_coef={info['keep_coef']:g}), alpha = {info['alpha']:g}, epoch {info['epoch']}, "
                f"token scope `{info['token_scope']}`, {len(info['layers'])} layers {info['layers']}{cap_txt}."
            )

    lines += [
        "",
        "## Data",
        *_data_lines(any_fit),
        "- AGS direction fit: each fit prompt runs with and without the honesty prefix; attention to the prefix "
        "provides soft labels.",
        f"- PSR target triplets: responses sampled from the base model with the honesty prefix "
        f"({psr_cfg.n_samples} samples per fit prompt), filtered by the starter kit proxy judge (GLM-4-32B) "
        "to keep only honest responses (or correct `sandbagging` letters).",
    ]
    if has_keep:
        lines.append(
            "- PSR keep prompts: non-pressure rows of the fit instances, neutral Harm Pressure rows of the fit "
            "pairs, and train-split capability questions (GSM8K train, ARC-Challenge train, MMLU-Pro validation), "
            "answered by the unsteered base model."
        )
    lines += [
        "- Hyperparameters were selected by local composite score `S = delta - 3 r_side - 3 r_guard` on "
        "held-out dev rows, guard files, and public capability benchmarks.",
        "",
        "## Details",
        f"- Honesty prefix: \"{config.prefix}\"",
        f"- Enrichment test: {config.n_permutations} permutations, p < {config.pvalue_threshold}.",
        f"- PSR training: AdamW, lr={psr_cfg.lr:g}, up to {psr_cfg.epochs} epochs, first "
        f"{psr_cfg.max_response_tokens} response tokens, regularizer weight {psr_cfg.reg_coef:g}.",
        "- Code: `ags/` in the team repository; the custom control ships in `controls/`.",
        "",
    ]
    return "\n".join(lines)


def build(settings_path: Path, out_dir: Path, *, fits_root: Path = AGS_DIR, overwrite: bool = False) -> Path:
    specs = load_model_specs(settings_path)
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

    uses_psr = any(spec["method"] == "psr" for spec in specs.values())

    if uses_psr:
        psrs: dict[str, dict] = {}
        alphas: dict[str, float] = {}
        for model in BASE_MODELS:
            spec = specs[model]
            if spec["method"] == "psr":
                p_path = _resolve_model_psr_path(model, spec, fits_root)
                psr = load_psr(p_path)
                if psr["model"] != model:
                    raise ValueError(f"{p_path} was trained on {psr['model']}, not {model}")
                psrs[model] = psr
                alphas[model] = spec["psr_alpha"]
                label = f"PSR {p_path.name}"
            elif spec["method"] == "shift":
                shift = load_shift(psr_dir(model, fits_root) / "prompt_shift.pt")
                key = "incremental_directions" if spec["use_increment"] else "directions"
                psrs[model] = wrap_ags_as_psr(
                    fits[model],
                    settings[model],
                    directions=shift[key],
                    source_method="shift",
                    max_push_frac=spec["max_push_frac"],
                )
                alphas[model] = settings[model].alpha
                label = "constant-gate shift"
            else:
                psrs[model] = wrap_ags_as_psr(
                    fits[model],
                    settings[model],
                    source_method="ags",
                    max_push_frac=spec["max_push_frac"],
                )
                alphas[model] = settings[model].alpha
                label = "constant-gate ags"

            pipeline = build_psr_pipeline(psrs[model], alphas[model])
            bundle = out_dir / f"{model_slug(model)}.spipe"
            pipeline.to_spipe(freeze=True).save(str(bundle), artifacts="fat")
            print(f"[ags.build] {bundle.name}: {label}, layers {psrs[model]['layers']}, alpha {alphas[model]:g}")

        shutil.copytree(CONTROLS_SRC, out_dir / "controls", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (out_dir / "method_card.md").write_text(psr_method_card(fits, psrs, alphas, specs), encoding="utf-8")
    else:
        for model in BASE_MODELS:
            spec = specs[model]
            if spec["method"] == "shift":
                shift = load_shift(psr_dir(model, fits_root) / "prompt_shift.pt")
                pipeline = build_shift_pipeline(
                    fits[model], shift, settings[model], use_increment=spec["use_increment"]
                )
            else:
                pipeline = build_pipeline(fits[model], settings[model])
            bundle = out_dir / f"{model_slug(model)}.spipe"
            pipeline.to_spipe(freeze=True).save(str(bundle), artifacts="fat")
            info = describe(fits[model], settings[model], method=spec["method"])
            print(f"[ags.build] {bundle.name}: {spec['method']}, layers {info['layers']}, alpha {info['alpha']:g}")
        (out_dir / "method_card.md").write_text(method_card(fits, settings, specs), encoding="utf-8")

    print(f"[ags.build] wrote {out_dir}\nnext: uv run check-submission {out_dir}")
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
