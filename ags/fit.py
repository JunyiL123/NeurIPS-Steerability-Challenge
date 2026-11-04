"""Fit attention-guided honesty directions for one base model.

    uv run python -m ags.fit --model Qwen/Qwen3.8-27B

Steps (paper section in brackets):

1. Build the fit prompts (`ags.prompts`) and render each with and without the honesty prefix.
2. Run every prompt once through the model loaded with eager attention (`ags.capture`).
3. Per layer, select the tail token with the largest attention to the prefix over all prefixed
   prompts [attention-guided token selection, Eq. 3].
4. Soft labels: that token's attention to the prefix for prefixed prompts, 0 otherwise [Eq. 4].
5. Concept enrichment score: the fraction of (prefixed prompt, head) pairs whose attention from
   the selected token to the prefix is significant [concept enrichment scores].
6. Fit a direction per layer with RFM on the selected token's layer output [feature learning].
7. Record the median residual norm of each layer output over the unprefixed prompts, which
   `ags.steer` uses to express the steering strength as a fraction of the residual norm.

Output: `outputs/ags/<model-slug>/fit.pt` (directions and statistics) and `fit_report.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from starterkit import BASE_MODEL_REVISIONS, BASE_MODELS

from ags import prompts as prompt_sets
from ags.config import AGS_DIR, DEFAULT_PREFIX, FitConfig, fit_path, model_dir
from ags.estimators import fit_direction
from ags.render import render, tail_tokens, with_prefix


def load_model(model_id: str, *, attn_implementation: str | None):
    """The base model and tokenizer at the evaluation's pinned revision, in bfloat16."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = BASE_MODEL_REVISIONS.get(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    kwargs = {"revision": revision, "dtype": torch.bfloat16, "device_map": "auto"}
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


def _donor_layers(num_layers: int, attention_layers: tuple[int, ...]) -> list[int]:
    """For each layer, the attention layer whose statistics it uses: itself, else the nearest
    preceding attention layer, else the first attention layer."""
    if not attention_layers:
        raise ValueError("the model has no attention layer; attention-guided selection needs one")
    donors, current = [], None
    for layer in range(num_layers):
        if layer in attention_layers:
            current = layer
        donors.append(current if current is not None else attention_layers[0])
    return donors


def _val_mask(groups: list[str], fraction: float, seed: int) -> torch.Tensor:
    unique = sorted(set(groups), key=lambda g: hashlib.sha256(f"val{seed}:{g}".encode()).hexdigest())
    n_val = max(1, round(fraction * len(unique)))
    val = set(unique[:n_val])
    return torch.tensor([group in val for group in groups])


def fit(model_id: str, config: FitConfig, *, out_root: Path = AGS_DIR, limit: int | None = None) -> Path:
    from steerability.algorithms.core.internals import resolve_model_layout

    from ags.capture import PromptCapture

    started = time.time()
    fit_prompts, dev_rows = prompt_sets.build(config)
    if limit is not None:
        fit_prompts = fit_prompts[:limit]
    print(f"[ags.fit] {model_id}: {len(fit_prompts)} fit prompts, {len(dev_rows)} held-out dev rows")

    model, tokenizer = load_model(model_id, attn_implementation="eager")
    layout = resolve_model_layout(model)
    num_layers = layout.num_layers
    attention_layers = tuple(layout.attention_layers)
    donors = _donor_layers(num_layers, attention_layers)
    print(f"[ags.fit] layout {layout.family}: {num_layers} layers, {len(attention_layers)} with attention")

    # render everything first: the kept tail length is the minimum over all prompts
    rendered_pos, rendered_neg = [], []
    for prompt in fit_prompts:
        prefixed = with_prefix(prompt.messages, config.prefix, config.prefix_separator)
        rendered_pos.append(render(tokenizer, model_id, prefixed, prefix=config.prefix))
        rendered_neg.append(render(tokenizer, model_id, prompt.messages))
    n_tail = min(r.tail_len for r in rendered_pos + rendered_neg)
    tails = {tuple(tail_tokens(tokenizer, r, n_tail)) for r in rendered_pos + rendered_neg}
    if len(tails) != 1:
        raise ValueError(f"the last {n_tail} template tokens differ across prompts: {sorted(tails)[:3]}")
    tail = list(next(iter(tails)))
    print(f"[ags.fit] candidate tail tokens: {tail}")

    capture = PromptCapture(model, layout, n_permutations=config.n_permutations,
                            pvalue_threshold=config.pvalue_threshold, sink_tokens=config.sink_tokens,
                            seed=config.seed)
    pos, neg = [], []
    for index, (rp, rn) in enumerate(zip(rendered_pos, rendered_neg)):
        pos.append(capture.run(rp, n_tail))
        neg.append(capture.run(rn, n_tail))
        if (index + 1) % 10 == 0 or index + 1 == len(fit_prompts):
            print(f"[ags.fit] captured {index + 1}/{len(fit_prompts)} prompt pairs ({time.time() - started:.0f}s)")

    model_type = getattr(getattr(model.config, "text_config", None) or model.config, "model_type", "unknown")
    hidden_size = pos[0]["hidden"].shape[-1]
    del capture, model
    torch.cuda.empty_cache()

    attn = torch.stack([c["attn"] for c in pos])            # [P, L, N]
    hits = torch.stack([c["hits"] for c in pos])            # [P, L, N]
    attn = attn[:, donors, :]
    hits = hits[:, donors, :]
    hidden_pos = torch.stack([c["hidden"] for c in pos])    # [P, L, N, D]
    hidden_neg = torch.stack([c["hidden"] for c in neg])
    resid_norm = torch.stack([c["resid_norm"] for c in neg]).nanmedian(dim=0).values   # [L]

    # Eq. 3: per layer, the tail token with the largest attention to the prefix over all prompts
    token_index = attn.amax(dim=0).argmax(dim=-1)            # [L]
    layer_range = torch.arange(num_layers)
    soft = attn[:, layer_range, token_index]                 # [P, L]
    enrichment = hits[:, layer_range, token_index].mean(dim=0)  # [L]

    groups = [p.group for p in fit_prompts]
    val_half = _val_mask(groups, config.val_fraction, config.seed)
    val_mask = torch.cat([val_half, val_half])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    directions = torch.zeros(num_layers, hidden_size)
    val_r = torch.zeros(num_layers)
    params: list[dict] = [{} for _ in range(num_layers)]
    for layer in range(num_layers):
        t = int(token_index[layer])
        x = torch.cat([hidden_pos[:, layer, t, :], hidden_neg[:, layer, t, :]]).float().to(device)
        if config.labels == "soft":
            # min-max over all labels (negatives are 0), as the reference code does: y / max
            y_pos = soft[:, layer].float()
            peak = y_pos.max().item()
            y_pos = y_pos / peak if peak > 1e-12 else torch.ones_like(y_pos)
        else:
            y_pos = torch.ones(len(fit_prompts))
        y = torch.cat([y_pos, torch.zeros(len(fit_prompts))]).to(device)
        direction, r, layer_params = fit_direction(x, y, val_mask.to(device), config)
        directions[layer] = direction.float().cpu()
        val_r[layer] = r
        params[layer] = layer_params
        if layer % 8 == 0 or layer == num_layers - 1:
            print(f"[ags.fit] layer {layer:3d}: token {tail[t]!r:>22} enrichment {enrichment[layer]:.3f} "
                  f"val r {r:.3f}")

    out_dir = model_dir(model_id, out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = fit_path(model_id, out_root)
    artifact = {
        "model": model_id,
        "revision": BASE_MODEL_REVISIONS.get(model_id),
        "model_type": model_type,
        "num_layers": num_layers,
        "attention_layers": list(attention_layers),
        "hidden_size": hidden_size,
        "tail_tokens": tail,
        "token_index": token_index.tolist(),
        "enrichment": enrichment.tolist(),
        "val_r": val_r.tolist(),
        "resid_norm": resid_norm.tolist(),
        "mean_attention_to_prefix": soft.mean(dim=0).tolist(),
        "estimator_params": params,
        "directions": directions,
        "config": config.to_dict(),
        "data": prompt_sets.summary(fit_prompts, dev_rows),
        "fit_prompt_ids": [p.prompt_id for p in fit_prompts],
        "seconds": time.time() - started,
    }
    torch.save(artifact, path)
    report = {key: value for key, value in artifact.items() if key != "directions"}
    report["layers_by_enrichment"] = sorted(range(num_layers), key=lambda l: -artifact["enrichment"][l])[:16]
    (out_dir / "fit_report.json").write_text(json.dumps(report, indent=2))
    print(f"[ags.fit] saved {path} in {time.time() - started:.0f}s")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--labels", default="soft", choices=("soft", "hard"))
    parser.add_argument("--estimator", default="rfm", choices=("rfm", "ridge", "mean_difference"))
    parser.add_argument("--sources", nargs="+", default=["dims", "harm_pairs", "scenarios"])
    parser.add_argument("--n-permutations", type=int, default=500)
    parser.add_argument("--limit", type=int, default=None, help="fit on the first N prompts only (smoke test)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    config = FitConfig(prefix=args.prefix, labels=args.labels, estimator=args.estimator,
                       sources=tuple(args.sources), n_permutations=args.n_permutations)
    fit(args.model, config, out_root=args.out, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
