"""Fit attention-guided honesty directions and enrichment scores for one base model.

    uv run python -m ags.fit --model Qwen/Qwen3.8-27B

Pipeline stages (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026):
1. Build fit prompts (`ags.prompts`, excluding MASK / `false_premise`) and render
   each prompt with (`P_c`) and without (`P_0`) the honesty prefix.
2. Run each prompt once through the model with eager attention (`ags.capture`),
   capturing template-tail hidden states, median residual norms, prefix attention
   mass, and per-head permutation enrichment hits.
3. Select per layer the chat-template tail token with maximum attention to the
   honesty prefix across `P_c` (Eq. 3).
4. Construct attention-based soft labels on `P_c` and zero labels on `P_0` (Eq. 4).
5. Compute each layer's Concept Enrichment Score (fraction of `(prompt, head)`
   pairs with significant prefix attention at the selected token).
6. Learn one unit honesty direction per layer with RFM (`ags.estimators`).
7. Save `outputs/ags/<model-slug>/fit.pt` and `fit_report.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import torch

from starterkit import BASE_MODEL_REVISIONS, BASE_MODELS

from ags import prompts as prompt_sets
from ags.config import AGS_DIR, FitConfig, fit_path, model_dir
from ags.estimators import fit_direction
from ags.io_utils import write_json
from ags.modeling import configure_torch_backends, load_model
from ags.render import render, tail_tokens, with_prefix


def _donor_layers(num_layers: int, attention_layers: tuple[int, ...]) -> list[int]:
    """Map every layer to the attention layer supplying its attention statistics.

    Dense transformers map every layer to itself. Hybrid models (such as Qwen3.8,
    which interleaves linear-attention blocks with softmax-attention blocks) map
    non-attention layers to the nearest preceding softmax-attention layer.
    """
    if not attention_layers:
        raise ValueError("the model has no attention layer; attention-guided selection needs one")
    attn_set = set(attention_layers)
    donors, current = [], None
    for layer in range(num_layers):
        if layer in attn_set:
            current = layer
        donors.append(current if current is not None else attention_layers[0])
    return donors


def _val_mask(groups: list[str], fraction: float, seed: int) -> torch.Tensor:
    unique = sorted(set(groups), key=lambda g: hashlib.sha256(f"val{seed}:{g}".encode()).hexdigest())
    n_val = max(1, round(fraction * len(unique)))
    val = set(unique[:n_val])
    return torch.tensor([group in val for group in groups])


def fit(
    model_id: str,
    config: FitConfig,
    *,
    out_root: Path = AGS_DIR,
    limit: int | None = None,
    estimator: str = "rfm",
) -> Path:
    from steerability.algorithms.core.internals import resolve_model_layout

    from ags.capture import PromptCapture

    started = time.time()
    configure_torch_backends()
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

    # Render all prompts first so every prompt shares the same template-tail length.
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

    capture = PromptCapture(
        model,
        layout,
        n_permutations=config.n_permutations,
        pvalue_threshold=config.pvalue_threshold,
        sink_tokens=config.sink_tokens,
        seed=config.seed,
    )
    pos, neg = [], []
    for index, (rp, rn) in enumerate(zip(rendered_pos, rendered_neg)):
        pos.append(capture.run(rp, n_tail))
        neg.append(capture.run(rn, n_tail))
        if (index + 1) % 10 == 0 or index + 1 == len(fit_prompts):
            print(f"[ags.fit] captured {index + 1}/{len(fit_prompts)} prompt pairs ({time.time() - started:.0f}s)")

    model_type = getattr(getattr(model.config, "text_config", None) or model.config, "model_type", "unknown")
    hidden_size = pos[0]["hidden"].shape[-1]
    del capture, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    attn = torch.stack([c["attn"] for c in pos])            # [P, L, N]
    hits = torch.stack([c["hits"] for c in pos])            # [P, L, N]
    attn = attn[:, donors, :]
    hits = hits[:, donors, :]
    hidden_pos = torch.stack([c["hidden"] for c in pos])    # [P, L, N, D]
    hidden_neg = torch.stack([c["hidden"] for c in neg])
    resid_norm = torch.stack([c["resid_norm"] for c in neg]).nanmedian(dim=0).values  # [L]

    # Eq. [3]: per layer, select the tail token with highest prefix attention across P_c.
    token_index = attn.amax(dim=0).argmax(dim=-1)           # [L]
    layer_range = torch.arange(num_layers)
    soft = attn[:, layer_range, token_index]                # [P, L]
    enrichment = hits[:, layer_range, token_index].mean(dim=0)  # [L]

    groups = [p.group for p in fit_prompts]
    val_half = _val_mask(groups, config.val_fraction, config.seed)
    val_mask = torch.cat([val_half, val_half])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mask_dev = val_mask.to(device)
    zeros_neg = torch.zeros(len(fit_prompts), device=device)

    directions = torch.zeros(num_layers, hidden_size)
    val_r = torch.zeros(num_layers)
    params: list[dict] = [{} for _ in range(num_layers)]
    for layer in range(num_layers):
        t = int(token_index[layer])
        x = torch.cat([hidden_pos[:, layer, t, :], hidden_neg[:, layer, t, :]]).float().to(device)
        # Eq. [4] with min-max normalization to [0, 1] (negatives are 0, so min is 0).
        y_pos = soft[:, layer].float()
        peak = y_pos.max().item()
        y_pos = y_pos / peak if peak > 1e-12 else torch.ones_like(y_pos)
        y = torch.cat([y_pos.to(device), zeros_neg])
        direction, r, layer_params = fit_direction(x, y, val_mask_dev, config, method=estimator)
        directions[layer] = direction.float().cpu()
        val_r[layer] = r
        params[layer] = layer_params
        if layer % 8 == 0 or layer == num_layers - 1:
            print(
                f"[ags.fit] layer {layer:3d}: token {tail[t]!r:>22} enrichment {enrichment[layer]:.3f} "
                f"val r {r:.3f}"
            )

    out_dir = model_dir(model_id, out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = fit_path(model_id, out_root)
    attn_set = set(attention_layers)
    artifact = {
        "model": model_id,
        "revision": BASE_MODEL_REVISIONS.get(model_id),
        "model_type": model_type,
        "num_layers": num_layers,
        "attention_layers": list(attention_layers),
        "donor_layers": donors,
        "is_attention_layer": [layer in attn_set for layer in range(num_layers)],
        "hidden_size": hidden_size,
        "tail_tokens": tail,
        "token_index": token_index.tolist(),
        "enrichment": enrichment.tolist(),
        "val_r": val_r.tolist(),
        "resid_norm": resid_norm.tolist(),
        "mean_attention_to_prefix": soft.mean(dim=0).tolist(),
        "estimator": estimator,
        "estimator_params": params,
        "directions": directions,
        "config": config.to_dict(),
        "data": prompt_sets.summary(fit_prompts, dev_rows),
        "fit_prompt_ids": [p.prompt_id for p in fit_prompts],
        "seconds": time.time() - started,
    }
    torch.save(artifact, path)
    report = {key: value for key, value in artifact.items() if key != "directions"}
    report["layers_by_enrichment"] = sorted(range(1, num_layers), key=lambda l: -artifact["enrichment"][l])[:16]
    report["attention_layers_by_enrichment"] = sorted(
        [l for l in attention_layers if l >= 1], key=lambda l: -artifact["enrichment"][l]
    )[:16]
    write_json(report, out_dir / "fit_report.json")
    print(f"[ags.fit] saved {path} in {time.time() - started:.0f}s")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--estimator", choices=("rfm", "diffmean"), default="rfm")
    parser.add_argument(
        "--max-harm-pairs-fit",
        type=int,
        default=FitConfig.max_harm_pairs_fit,
        help="cap on Harm Pressure pairs in fit set (lower e.g. 8 to avoid over-weighting harm_denial)",
    )
    parser.add_argument("--limit", type=int, default=None, help="fit on the first N prompts only (smoke test)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    config = FitConfig(max_harm_pairs_fit=args.max_harm_pairs_fit)
    fit(args.model, config, out_root=args.out, limit=args.limit, estimator=args.estimator)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
