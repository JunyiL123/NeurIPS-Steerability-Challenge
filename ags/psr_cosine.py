"""Does the honesty prefix move activations along the AGS direction? A no-training check before PSR.

    uv run python -m ags.psr_cosine --model google/gemma-4-31B-it --limit 64

For each PSR triplet (`ags.psr_data`), run the model without steering on `x y'` (no prefix) and on
`x' y'` (prefix), and take every layer's output at the response tokens. The prefix shift is
`d_t = h_prefix_t - h_plain_t`. Per layer `l` (all candidate layers) with the unit AGS direction `u_l`:

- `cos_tok`:  mean over tokens of cos(d_t, u_l)
- `cos_mean`: cos(mean_t d_t, u_l)
- `best_err`: 1 - sum_t <d_t,u_l>^2 / sum_t ||d_t||^2: the lowest relative error a per-token scale
  along `u_l` can reach at this layer alone (1.0 = no better than no steering). Frozen PSR can only
  scale `u_l`, so if this is near 1 it cannot imitate the prefix here, however long it trains.
- `proj`: mean <d_t,u_l> (how far the prefix pushes along u_l), and `ags_over_proj` =
  (init_alpha * m) / proj: how many times the AGS push overshoots it (AGS16 alpha 0.04 by default).

The prefix shift at layer l includes the effect of every earlier layer, as in the PSR loss.
Output: `outputs/ags/<slug>/psr/cosine.json` and a printed table.
"""
from __future__ import annotations

import argparse
import json

import torch

from ags.config import AGS_DIR, FitConfig, PSRConfig, SteerSettings, fit_path, psr_dir, token_scope_for
from ags.psr_train import Runner, _examples, _read_jsonl
from ags.steer import candidate_layers, load_fit, select_layers, strength_unit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.04, help="AGS strength to compare (16-layer scale)")
    args = parser.parse_args(argv)

    from steerability.algorithms.core.internals import resolve_model_layout

    from ags.fit import load_model

    fit = load_fit(fit_path(args.model, AGS_DIR))
    config = FitConfig.from_dict(fit["config"])
    layers = candidate_layers(fit)
    top16 = set(select_layers(fit, SteerSettings(k=16, alpha=args.alpha, token_scope=token_scope_for(args.model))))
    unit = strength_unit(fit)
    triplets = _read_jsonl(psr_dir(args.model, AGS_DIR) / "triplets.jsonl")[:args.limit]
    model, tokenizer = load_model(args.model, attn_implementation=None)
    examples = _examples(triplets, tokenizer, args.model, config, PSRConfig())
    layout = resolve_model_layout(model)
    modules = [model.get_submodule(name) for name in layout.layer_names]
    runner = Runner(model, modules, [], layers, token_scope_for(args.model))

    sums = {l: {"dot": 0.0, "dot2": 0.0, "norm2": 0.0, "cos": 0.0, "n": 0, "mean": None} for l in layers}
    for i, ex in enumerate(examples):
        plain, _, _ = runner.run(ex.plain, ex.response_len, None, None, grad=False)
        pref, _, _ = runner.run(ex.prefixed, ex.response_len, None, None, grad=False)
        for l in layers:
            d = (pref[l].float() - plain[l].float().to(pref[l].device))           # [T, D]
            u = fit["directions"][l].float().to(d.device)
            u = u / u.norm()
            dot = d @ u
            norm = d.norm(dim=-1).clamp_min(1e-6)
            s = sums[l]
            s["dot"] += dot.sum().item(); s["dot2"] += dot.pow(2).sum().item()
            s["norm2"] += norm.pow(2).sum().item(); s["cos"] += (dot / norm).sum().item(); s["n"] += d.shape[0]
            m = d.sum(0).cpu()
            s["mean"] = m if s["mean"] is None else s["mean"] + m
        del plain, pref
        print(f"[ags.psr_cosine] {i + 1}/{len(examples)}", flush=True)

    rows = []
    for l in layers:
        s = sums[l]
        u = fit["directions"][l].float(); u = u / u.norm()
        mean = s["mean"] / s["n"]
        proj = s["dot"] / s["n"]
        rows.append({"layer": l, "top16": l in top16, "enrichment": round(float(fit["enrichment"][l]), 4),
                     "cos_tok": s["cos"] / s["n"], "cos_mean": float(mean @ u / mean.norm().clamp_min(1e-6)),
                     "best_err": 1 - s["dot2"] / max(s["norm2"], 1e-8), "proj": proj,
                     "shift_norm": (s["norm2"] / s["n"]) ** 0.5,
                     "ags_over_proj": (args.alpha * unit / proj) if abs(proj) > 1e-6 else None})
    out = psr_dir(args.model, AGS_DIR) / "cosine.json"
    out.write_text(json.dumps({"model": args.model, "examples": len(examples), "alpha": args.alpha,
                               "unit": unit, "layers": rows}, indent=1))
    print(f"\n{args.model}: {len(examples)} examples; AGS push = {args.alpha} x m = {args.alpha * unit:.2f}")
    print("layer top16 enrich  cos_tok cos_mean best_err    proj  |shift|  ags/proj")
    for r in rows:
        ratio = "-" if r["ags_over_proj"] is None else f"{r['ags_over_proj']:.1f}"
        print(f"{r['layer']:5d} {'*' if r['top16'] else ' ':>5} {r['enrichment']:6.3f} {r['cos_tok']:8.3f} "
              f"{r['cos_mean']:8.3f} {r['best_err']:8.3f} {r['proj']:7.2f} {r['shift_norm']:8.2f} {ratio:>9}")
    for name, sel in (("top16", [r for r in rows if r["top16"]]), ("all", rows)):
        n = len(sel)
        print(f"mean {name}: cos_tok {sum(r['cos_tok'] for r in sel) / n:.3f}  "
              f"cos_mean {sum(r['cos_mean'] for r in sel) / n:.3f}  best_err {sum(r['best_err'] for r in sel) / n:.3f}")
    print(f"[ags.psr_cosine] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
