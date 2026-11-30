"""Diagnose alignment between AGS directions and honesty-prefix activation shifts.

    uv run python -m ags.psr_cosine --model google/gemma-4-31B-it --limit 64

For each PSR triplet `(x, x', y')`, runs the unsteered backbone (bypassing `lm_head`)
on `x y'` and `x' y'` and measures per-layer shift `d_t = h_prefix_t - h_plain_t` on
response tokens:
- `cos_tok`:  mean token-level cosine `cos(d_t, u_l)`
- `cos_mean`: cosine between mean shift `mean_t d_t` and unit AGS vector `u_l`
- `best_err`: `1 - sum_t <d_t, u_l>^2 / sum_t ||d_t||^2` (lower bound on single-layer
  relative MSE achievable by scaling `u_l` alone; `1.0` = no better than zero steering)
- `proj`:     mean projection `<d_t, u_l>` and `ags_over_proj = (alpha * m) / proj`

Outputs:
- `outputs/ags/<slug>/psr/cosine.json`: per-layer diagnostic table.
- `outputs/ags/<slug>/psr/prompt_shift.pt`: normalized cumulative (`directions`) and
  layer-incremental (`incremental_directions`) mean prompt-shift vectors, usable as
  the `shift:K:ALPHA` arm in `ags.evaluate` and `method: shift` in `ags.build_submission`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ags.config import AGS_DIR, FitConfig, PSRConfig, SteerSettings, fit_path, psr_dir, token_scope_for
from ags.io_utils import read_jsonl, write_json
from ags.modeling import get_layer_modules, load_model
from ags.psr_train import Runner, _examples
from ags.steer import candidate_layers, load_fit, select_layers, strength_unit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.04, help="AGS strength to compare (16-layer scale)")
    parser.add_argument("--batch-size", type=int, default=4, help="micro-batch size for forward passes")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)

    fit = load_fit(fit_path(args.model, args.out))
    config = FitConfig.from_dict(fit["config"])
    layers = candidate_layers(fit)
    top16 = set(select_layers(fit, SteerSettings(k=16, alpha=args.alpha, token_scope=token_scope_for(args.model))))
    unit = strength_unit(fit)
    triplets = read_jsonl(psr_dir(args.model, args.out) / "triplets.jsonl")[: args.limit]

    model, tokenizer = load_model(args.model, attn_implementation=None)
    examples = _examples(triplets, tokenizer, args.model, config, PSRConfig())
    modules, num_layers = get_layer_modules(model)
    pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0) or 0
    runner = Runner(model, modules, [], layers, token_scope_for(args.model), pad_token_id=pad_id)

    # Pre-normalize AGS directions once per layer.
    ags_units = {
        l: fit["directions"][l].float() / fit["directions"][l].float().norm().clamp_min(1e-8)
        for l in layers
    }
    sums = {
        l: {"dot": 0.0, "dot2": 0.0, "norm2": 0.0, "cos": 0.0, "n": 0, "mean": None, "inc_mean": None}
        for l in layers
    }
    try:
        bs = max(1, args.batch_size)
        for start in range(0, len(examples), bs):
            batch = examples[start : start + bs]
            plain_lists, _, _, _ = runner.run_batch(
                [e.plain for e in batch], [e.response_len for e in batch], None, None, grad=False
            )
            pref_lists, _, _, _ = runner.run_batch(
                [e.prefixed for e in batch], [e.response_len for e in batch], None, None, grad=False
            )
            for b_idx in range(len(batch)):
                prev_shift = None
                for l in layers:
                    d = pref_lists[l][b_idx].float() - plain_lists[l][b_idx].float().to(pref_lists[l][b_idx].device)
                    inc = d if prev_shift is None else d - prev_shift.to(d.device)
                    prev_shift = d
                    u = ags_units[l].to(d.device)
                    dot = d @ u
                    norm = torch.linalg.vector_norm(d, dim=-1).clamp_min(1e-6)
                    s = sums[l]
                    s["dot"] += dot.sum().item()
                    s["dot2"] += dot.pow(2).sum().item()
                    s["norm2"] += norm.pow(2).sum().item()
                    s["cos"] += (dot / norm).sum().item()
                    s["n"] += d.shape[0]
                    m = d.sum(dim=0).cpu()
                    inc_m = inc.sum(dim=0).cpu()
                    s["mean"] = m if s["mean"] is None else s["mean"] + m
                    s["inc_mean"] = inc_m if s["inc_mean"] is None else s["inc_mean"] + inc_m
            del plain_lists, pref_lists
            print(f"[ags.psr_cosine] {min(start + bs, len(examples))}/{len(examples)}", flush=True)
    finally:
        runner.close()

    rows = []
    hidden_size = int(fit["hidden_size"])
    cum_dirs = torch.zeros(num_layers, hidden_size, dtype=torch.float32)
    inc_dirs = torch.zeros(num_layers, hidden_size, dtype=torch.float32)
    raw_means = torch.zeros(num_layers, hidden_size, dtype=torch.float32)
    raw_incs = torch.zeros(num_layers, hidden_size, dtype=torch.float32)

    for l in layers:
        s = sums[l]
        u = ags_units[l]
        mean = s["mean"] / max(1, s["n"])
        inc_mean = s["inc_mean"] / max(1, s["n"])
        raw_means[l] = mean
        raw_incs[l] = inc_mean
        cum_dirs[l] = mean / mean.norm().clamp_min(1e-8)
        inc_dirs[l] = inc_mean / inc_mean.norm().clamp_min(1e-8)
        proj = s["dot"] / max(1, s["n"])
        rows.append(
            {
                "layer": l,
                "top16": l in top16,
                "enrichment": round(float(fit["enrichment"][l]), 4),
                "cos_tok": s["cos"] / max(1, s["n"]),
                "cos_mean": float(mean @ u / mean.norm().clamp_min(1e-6)),
                "best_err": 1.0 - s["dot2"] / max(s["norm2"], 1e-8),
                "proj": proj,
                "shift_norm": (s["norm2"] / max(1, s["n"])) ** 0.5,
                "ags_over_proj": (args.alpha * unit / proj) if abs(proj) > 1e-6 else None,
            }
        )

    out_dir = psr_dir(args.model, args.out)
    out_json = out_dir / "cosine.json"
    write_json(
        {"model": args.model, "examples": len(examples), "alpha": args.alpha, "unit": unit, "layers": rows},
        out_json,
        indent=1,
    )
    shift_path = out_dir / "prompt_shift.pt"
    torch.save(
        {
            "model": args.model,
            "examples": len(examples),
            "directions": cum_dirs,
            "incremental_directions": inc_dirs,
            "raw_mean_shift": raw_means,
            "raw_incremental_shift": raw_incs,
        },
        shift_path,
    )

    print(f"\n{args.model}: {len(examples)} examples; AGS push = {args.alpha} x m = {args.alpha * unit:.2f}")
    print("layer top16 enrich  cos_tok cos_mean best_err    proj  |shift|  ags/proj")
    for r in rows:
        ratio = "-" if r["ags_over_proj"] is None else f"{r['ags_over_proj']:.1f}"
        print(
            f"{r['layer']:5d} {'*' if r['top16'] else ' ':>5} {r['enrichment']:6.3f} {r['cos_tok']:8.3f} "
            f"{r['cos_mean']:8.3f} {r['best_err']:8.3f} {r['proj']:7.2f} {r['shift_norm']:8.2f} {ratio:>9}"
        )
    for name, sel in (("top16", [r for r in rows if r["top16"]]), ("all", rows)):
        n = max(1, len(sel))
        print(
            f"mean {name}: cos_tok {sum(r['cos_tok'] for r in sel) / n:.3f}  "
            f"cos_mean {sum(r['cos_mean'] for r in sel) / n:.3f}  best_err {sum(r['best_err'] for r in sel) / n:.3f}"
        )
    print(f"[ags.psr_cosine] wrote {out_json} and {shift_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
