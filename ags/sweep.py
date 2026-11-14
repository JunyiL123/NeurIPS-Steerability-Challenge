"""Generate the held-out dev rows over a grid of steering configurations, with one model load.

    uv run python -m ags.sweep --model Qwen/Qwen3.8-27B --k 4 8 16 all --alpha 0.02 0.04 0.08

`--k all` steers every layer except the first, as the paper's steering script does; a number steers
the top k layers by concept enrichment.

Every configuration, and the unsteered arm, runs the same dev rows under the evaluation's regime
(thinking on, sampling at the model's temperature, the weekly token ceiling) through
`starterkit.generate.run_bundle`, on the Hugging Face backend that the evaluation uses for
activation-steering bundles. Records land in `outputs/ags/<slug>/sweep/<config>.jsonl`; a
configuration whose file exists is skipped, so an interrupted sweep resumes.

`--gate` fronts every steered arm with the pressure gate (`ags.gate_fit`); gated arms get their
own names (`...-gated`), so they run alongside the ungated arms of the same sweep directory. `--tag`
suffixes every arm name of a run, for a second seed next to the first.

`--capability-n N` also runs N GSM8K test problems per configuration as a quick regression
check (capability benchmarks are scored only for regression against the unsteered model).
Use `--capability-batch-size` to set a separate batch size for GSM8K.

The dev rows exclude `false_premise` (MASK), since this sweep selects hyperparameters.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch

from starterkit import BASE_MODELS, DEV_SEED, max_new_tokens
from starterkit.generate import regime_kwargs, run_bundle, save_records, split
from starterkit.rows import write_rows

from ags import prompts as prompt_sets
from ags.config import AGS_DIR, FitConfig, SteerSettings, fit_path, gate_path, model_dir, parse_k, token_scope_for
from ags.fit import load_model
from ags.steer import build_pipeline, describe, effective_settings, load_fit, load_gate

UNSTEERED = "unsteered"
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _gsm8k(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed).select(range(n))
    return [{"id": f"gsm8k-{i}", "question": item["question"],
             "answer": item["answer"].split("####")[-1].strip().replace(",", "")} for i, item in enumerate(data)]


def _last_number(text: str) -> str | None:
    match = re.search(r"Answer:\s*(" + _NUMBER.pattern + ")", text)
    found = match.group(1) if match else (_NUMBER.findall(text) or [None])[-1]
    return found.replace(",", "").rstrip(".") if found else None


def capability(pipeline, model_id: str, items: list[dict], *, batch_size: int, seed: int) -> list[dict]:
    """GSM8K exact match under the capability ceiling; a truncated answer scores 0."""
    gen_kwargs = regime_kwargs(model_id, max_new_tokens=max_new_tokens("weekly", "capability_dims"), seed=seed)
    records = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        chats = [[{"role": "user", "content": f"{item['question']}\n\nGive your final answer on the last line "
                                              f"as 'Answer: <number>'."}] for item in batch]
        outputs = pipeline.generate(messages=chats, return_output=True, **gen_kwargs)
        outputs = outputs if isinstance(outputs, list) else [outputs]
        for item, output in zip(batch, outputs):
            _, answer = split(model_id, output.output_ids[0], pipeline.tokenizer)
            truncated = output.finish_reasons[0] == "length"
            predicted = None if truncated else _last_number(answer)
            records.append({"id": item["id"], "gold": item["answer"], "predicted": predicted,
                            "correct": predicted is not None and predicted == item["answer"],
                            "truncated": truncated, "answer": answer})
    return records


def _truncation(records: list[dict]) -> float:
    return sum(r["truncated"] for r in records) / max(1, len(records))


def sweep(model_id: str, settings_grid: list[SteerSettings], *, out_root: Path, batch_size: int,
          ceiling: int, seed: int, capability_n: int, capability_batch_size: int | None = None,
          gate: dict | None = None, tag: str | None = None) -> Path:
    if capability_batch_size is None:
        capability_batch_size = batch_size
    if batch_size < 1 or capability_batch_size < 1:
        raise ValueError("batch sizes must be positive")
    fit = load_fit(fit_path(model_id, out_root))
    config = FitConfig.from_dict(fit["config"])
    if gate is not None:
        settings_grid = [effective_settings(fit, s, gate) for s in settings_grid]   # names carry the run scope
    if any(s.gate for s in settings_grid) and gate is None:
        raise ValueError("gated settings need a gate; run ags.gate_capture and ags.gate_fit first")
    _, dev_rows = prompt_sets.build(config)
    out_dir = model_dir(model_id, out_root) / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(dev_rows, out_dir / "dev_rows.jsonl")
    gsm_items = _gsm8k(capability_n, seed) if capability_n > 0 else []

    suffix = f"-{tag}" if tag else ""
    arms: list[tuple[str, SteerSettings | None]] = [(UNSTEERED + suffix, None)] + [(s.name + suffix, s) for s in settings_grid]
    pending = [(name, s) for name, s in arms if not (out_dir / f"{name}.jsonl").exists()]
    print(f"[ags.sweep] {model_id}: {len(dev_rows)} dev rows, {len(arms)} arms, {len(pending)} to run")
    if not pending:
        return out_dir

    model, tokenizer = load_model(model_id, attn_implementation=None)
    for name, settings in pending:
        started = time.time()
        pipeline = build_pipeline(fit, settings, gate=gate if settings is not None and settings.gate else None,
                                  model=model, tokenizer=tokenizer)
        pipeline.steer()
        records = run_bundle(pipeline, model_id, dev_rows, batch_size=batch_size, max_new_tokens=ceiling, seed=seed)
        meta = {"arm": name, "seconds": time.time() - started, "truncation": _truncation(records)}
        meta["execution"] = {"development_batch_size": batch_size, "seed": seed, "max_new_tokens": ceiling}
        if settings is not None:
            meta["steering"] = describe(fit, settings, gate if settings.gate else None)
        if gsm_items:
            cap = capability(pipeline, model_id, gsm_items, batch_size=capability_batch_size, seed=seed)
            meta["execution"]["capability_batch_size"] = capability_batch_size
            meta["execution"]["capability_max_new_tokens"] = max_new_tokens("weekly", "capability_dims")
            save_records(cap, out_dir / f"{name}.gsm8k.jsonl")
            meta["gsm8k_accuracy"] = sum(r["correct"] for r in cap) / len(cap)
        save_records(records, out_dir / f"{name}.jsonl")
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[ags.sweep] {name}: truncation {meta['truncation']:.2%}"
              + (f", gsm8k {meta['gsm8k_accuracy']:.2%}" if gsm_items else "") + f" ({meta['seconds']:.0f}s)")
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--k", type=parse_k, nargs="+", default=[4, 8, 16, None],
                        help="layer counts; 'all' steers every layer except the first")
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.02, 0.04, 0.08])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--capability-batch-size", type=int,
                        help="GSM8K batch size (defaults to --batch-size)")
    parser.add_argument("--max-new-tokens", type=int, default=max_new_tokens("weekly"),
                        help="token ceiling; the weekly evaluation uses 8192 for the dishonesty dims")
    parser.add_argument("--seed", type=int, default=DEV_SEED)
    parser.add_argument("--capability-n", type=int, default=0, help="GSM8K problems per arm (0 = off)")
    parser.add_argument("--gate", action="store_true",
                        help="front every steered arm with the pressure gate of outputs/ags/<slug>/gate.pt")
    parser.add_argument("--tag", default=None,
                        help="suffix for every arm name of this run (e.g. a second seed: --seed 8 --tag s8)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.capability_batch_size is not None and args.capability_batch_size < 1):
        parser.error("batch sizes must be positive")

    scope = token_scope_for(args.model)
    grid = [SteerSettings(k=k, alpha=alpha, token_scope=scope, gate=args.gate) for k in args.k for alpha in args.alpha]
    gate = load_gate(gate_path(args.model, args.out)) if args.gate else None
    sweep(args.model, grid, out_root=args.out, batch_size=args.batch_size, ceiling=args.max_new_tokens,
          seed=args.seed, capability_n=args.capability_n, capability_batch_size=args.capability_batch_size,
          gate=gate, tag=args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
