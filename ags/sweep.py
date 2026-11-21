"""Generate the held-out dev rows over a grid of steering configurations, with one model load.

    uv run python -m ags.sweep --model Qwen/Qwen3.8-27B --k 4 8 16 all --alpha 0.02 0.04 0.08

`--k all` steers every layer except the first, as the paper's steering script does; a number steers
the top k layers by concept enrichment.

Every configuration, and the unsteered arm, runs the same dev rows under the evaluation's regime
(thinking on, sampling at the model's temperature, the weekly token ceiling) through
`starterkit.generate.run_bundle`, on the Hugging Face backend that the evaluation uses for
activation-steering bundles. Records land in `outputs/ags/<slug>/sweep/<config>.jsonl`; a
configuration whose file exists is skipped, so an interrupted sweep resumes.

`--psr-alpha A [A ...]` adds one arm per global coefficient of the trained PSR model, from
`ags.psr_train`; pass `--k` with no values to run only the unsteered and PSR arms. `--psr-epoch`
picks which saved epochs to run (`best`, the default, is `psr/psr.pt`; a number is
`psr/epochs/psr_e<n>.pt`), crossed with every `--psr-alpha`. PSR arms are named by training mode,
epoch, layers, strength and tokens, e.g. `psr-probe-e3-top16-a1.5-all`.

`--capability-n N` also runs N GSM8K test problems per configuration as a quick regression
check (capability benchmarks are scored only for regression against the unsteered model).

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
from ags.config import AGS_DIR, FitConfig, SteerSettings, fit_path, model_dir, parse_k, resolve_psr_path, token_scope_for
from ags.fit import load_model
from ags.steer import build_pipeline, build_psr_pipeline, describe, describe_psr, load_fit, load_psr, psr_name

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
          ceiling: int, seed: int, capability_n: int, psr_alphas: list[float] = (),
          psr_epochs: list[int | str] = ("best",)) -> Path:
    fit = load_fit(fit_path(model_id, out_root))
    config = FitConfig.from_dict(fit["config"])
    _, dev_rows = prompt_sets.build(config)
    out_dir = model_dir(model_id, out_root) / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(dev_rows, out_dir / "dev_rows.jsonl")
    gsm_items = _gsm8k(capability_n, seed) if capability_n > 0 else []

    # each arm: (name, pipeline builder over a loaded model, steering description or None)
    arms = [(UNSTEERED, lambda m, t: build_pipeline(fit, None, model=m, tokenizer=t), None)]
    arms += [(s.name, lambda m, t, s=s: build_pipeline(fit, s, model=m, tokenizer=t), describe(fit, s))
             for s in settings_grid]
    for epoch in (psr_epochs if psr_alphas else ()):
        psr = load_psr(resolve_psr_path(model_id, epoch, out_root))
        arms += [(psr_name(psr, a), lambda m, t, a=a, psr=psr: build_psr_pipeline(psr, a, model=m, tokenizer=t),
                  describe_psr(psr, a)) for a in psr_alphas]
    arms = list({arm[0]: arm for arm in arms}.values())      # `best` may be one of the listed epochs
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
    parser.add_argument("--k", type=parse_k, nargs="*", default=[4, 8, 16, None],
                        help="layer counts; 'all' steers every layer except the first")
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.02, 0.04, 0.08])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=max_new_tokens("weekly"),
                        help="token ceiling; the weekly evaluation uses 8192 for the dishonesty dims")
    parser.add_argument("--seed", type=int, default=DEV_SEED)
    parser.add_argument("--capability-n", type=int, default=0, help="GSM8K problems per arm (0 = off)")
    parser.add_argument("--psr-alpha", type=float, nargs="*", default=[],
                        help="global coefficients of the trained PSR model to sweep (needs psr.pt)")
    parser.add_argument("--psr-epoch", nargs="+", default=["best"],
                        help="PSR epochs to sweep: 'best' (psr.pt) or epoch numbers (psr/epochs/psr_e<n>.pt)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)

    scope = token_scope_for(args.model)
    grid = [SteerSettings(k=k, alpha=alpha, token_scope=scope) for k in args.k for alpha in args.alpha]
    sweep(args.model, grid, out_root=args.out, batch_size=args.batch_size, ceiling=args.max_new_tokens,
          seed=args.seed, capability_n=args.capability_n, psr_alphas=args.psr_alpha, psr_epochs=args.psr_epoch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
