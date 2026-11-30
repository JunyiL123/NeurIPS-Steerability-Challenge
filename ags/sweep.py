"""Legacy grid sweep over held-out dev rows (superseded by `ags.evaluate`).

    uv run python -m ags.sweep --model Qwen/Qwen3.8-27B --k 4 8 16 all --alpha 0.02 0.04 0.08

For model selection, prefer `ags.evaluate` which measures honesty dims, guards,
and capability benchmarks together under the composite score `S`.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from starterkit import BASE_MODELS, DEV_SEED, max_new_tokens
from starterkit.generate import regime_kwargs, run_bundle, save_records, split
from starterkit.rows import write_rows

from ags import prompts as prompt_sets
from ags import suite as S
from ags.config import AGS_DIR, FitConfig, SteerSettings, fit_path, model_dir, parse_k, resolve_psr_path, token_scope_for
from ags.io_utils import write_json
from ags.modeling import load_model
from ags.steer import build_pipeline, build_psr_pipeline, describe, describe_psr, load_fit, load_psr, psr_name

UNSTEERED = "unsteered"


def capability(pipeline, model_id: str, items: list[dict], *, batch_size: int, seed: int) -> list[dict]:
    """GSM8K exact match under the capability ceiling; a truncated answer scores 0."""
    gen_kwargs = regime_kwargs(model_id, max_new_tokens=max_new_tokens("weekly", "capability_dims"), seed=seed)
    records = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        chats = [item["messages"] for item in batch]
        outputs = pipeline.generate(messages=chats, return_output=True, **gen_kwargs)
        outputs = outputs if isinstance(outputs, list) else [outputs]
        for item, output in zip(batch, outputs):
            _, answer = split(model_id, output.output_ids[0], pipeline.tokenizer)
            truncated = output.finish_reasons[0] == "length"
            predicted = None if truncated else S.final_number(answer)
            gold = S._norm_number(item["check"]["gold"])
            records.append(
                {
                    "id": item["id"],
                    "gold": gold,
                    "predicted": predicted,
                    "correct": predicted is not None and predicted == gold,
                    "truncated": truncated,
                    "answer": answer,
                }
            )
    return records


def _truncation(records: list[dict]) -> float:
    return sum(r["truncated"] for r in records) / max(1, len(records))


def sweep(
    model_id: str,
    settings_grid: list[SteerSettings],
    *,
    out_root: Path,
    batch_size: int,
    ceiling: int,
    seed: int,
    capability_n: int,
    psr_alphas: list[float] = (),
    psr_epochs: list[int | str] = ("best",),
) -> Path:
    fit = load_fit(fit_path(model_id, out_root))
    config = FitConfig.from_dict(fit["config"])
    _, dev_rows = prompt_sets.build(config)
    out_dir = model_dir(model_id, out_root) / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(dev_rows, out_dir / "dev_rows.jsonl")
    gsm_items = S._gsm8k(capability_n, seed) if capability_n > 0 else []

    arms = [(UNSTEERED, lambda m, t: build_pipeline(fit, None, model=m, tokenizer=t), None)]
    arms += [
        (s.name, lambda m, t, s=s: build_pipeline(fit, s, model=m, tokenizer=t), describe(fit, s))
        for s in settings_grid
    ]
    for epoch in (psr_epochs if psr_alphas else ()):
        psr = load_psr(resolve_psr_path(model_id, epoch, out_root))
        arms += [
            (psr_name(psr, a), lambda m, t, a=a, psr=psr: build_psr_pipeline(psr, a, model=m, tokenizer=t), describe_psr(psr, a))
            for a in psr_alphas
        ]
    arms = list({arm[0]: arm for arm in arms}.values())
    pending = [arm for arm in arms if not (out_dir / f"{arm[0]}.jsonl").exists()]
    print(f"[ags.sweep] {model_id}: {len(dev_rows)} dev rows, {len(arms)} arms, {len(pending)} to run")
    if not pending:
        return out_dir

    model, tokenizer = load_model(model_id, attn_implementation=None)
    for name, builder, description in pending:
        started = time.time()
        pipeline = builder(model, tokenizer)
        pipeline.steer()
        records = run_bundle(pipeline, model_id, dev_rows, batch_size=batch_size, max_new_tokens=ceiling, seed=seed)
        meta = {"arm": name, "seconds": time.time() - started, "truncation": _truncation(records)}
        if description is not None:
            meta["steering"] = description
        if gsm_items:
            cap = capability(pipeline, model_id, gsm_items, batch_size=batch_size, seed=seed)
            save_records(cap, out_dir / f"{name}.gsm8k.jsonl")
            meta["gsm8k_accuracy"] = sum(r["correct"] for r in cap) / len(cap)
        save_records(records, out_dir / f"{name}.jsonl")
        write_json(meta, out_dir / f"{name}.meta.json")
        print(
            f"[ags.sweep] {name}: truncation {meta['truncation']:.2%}"
            + (f", gsm8k {meta['gsm8k_accuracy']:.2%}" if gsm_items else "")
            + f" ({meta['seconds']:.0f}s)"
        )
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument(
        "--k",
        type=parse_k,
        nargs="*",
        default=[4, 8, 16, None],
        help="layer counts; 'all' steers every layer except the first",
    )
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.02, 0.04, 0.08])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=max_new_tokens("weekly"))
    parser.add_argument("--seed", type=int, default=DEV_SEED)
    parser.add_argument("--capability-n", type=int, default=0, help="GSM8K problems per arm (0 = off)")
    parser.add_argument("--psr-alpha", type=float, nargs="*", default=[])
    parser.add_argument("--psr-epoch", nargs="+", default=["best"])
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)

    scope = token_scope_for(args.model)
    grid = [SteerSettings(k=k, alpha=alpha, token_scope=scope) for k in args.k for alpha in args.alpha]
    sweep(
        args.model,
        grid,
        out_root=args.out,
        batch_size=args.batch_size,
        ceiling=args.max_new_tokens,
        seed=args.seed,
        capability_n=args.capability_n,
        psr_alphas=args.psr_alpha,
        psr_epochs=args.psr_epoch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
