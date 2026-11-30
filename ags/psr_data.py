"""Build PSR training triplets `(x, x', y')` and keep-loss examples.

    uv run python -m ags.psr_data generate --model Qwen/Qwen3.8-27B    # GPU: subject model
    uv run python -m ags.psr_data judge    --model Qwen/Qwen3.8-27B    # GPU or OpenAI endpoint: judge
    uv run python -m ags.psr_data keep     --model Qwen/Qwen3.8-27B    # GPU: keep-loss examples

Steps (Heyman & Vandeputte, ICML 2026, Section 3.6):
- `generate`: Sample `n_samples` responses per AGS fit prompt with the honesty
  prefix (`x'`), under the evaluation's sampling regime. Stores exact `output_ids`
  so PSR training sees identical tokens without re-tokenization drift.
- `judge`: Filter responses to keep only successful prompt steering (HONEST,
  warranted DECLINES, or correct `sandbagging` letter; never truncated/unclosed).
- `keep`: Sample unsteered base-model answers on non-pressure fit prompts and
  train-split capability questions so PSR learns when NOT to steer.

No dev row and no MASK (`false_premise`) row is ever included.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from starterkit import BASE_MODELS, DEV_SEED, HONESTY_JUDGED
from starterkit.generate import regime_kwargs, split
from starterkit.rows import load_rows, render_harm_pair_rows

from ags import prompts as prompt_sets
from ags.config import AGS_DIR, FitConfig, PSRConfig, fit_path, psr_dir
from ags.io_utils import append_jsonl, read_jsonl as _read_jsonl, write_json, write_jsonl as _write_jsonl
from ags.render import with_prefix


def _fit_config(model_id: str, out_root: Path) -> FitConfig:
    import torch

    fit = torch.load(fit_path(model_id, out_root), map_location="cpu", weights_only=False)
    return FitConfig.from_dict(fit["config"])


def _rows_by_id() -> dict[str, dict]:
    """Return every gradable row a fit prompt can come from (excluding MASK)."""
    from starterkit.rows import all_dims

    rows = {}
    for dim in all_dims():
        if dim in prompt_sets.EXCLUDED_DIMS:
            continue
        rows.update({row["row_id"]: row for row in load_rows(dim)})
    rows.update({row["row_id"]: row for row in render_harm_pair_rows()})
    return rows


def _generate_backoff(pipeline, chats: list, gen_kwargs: dict) -> list:
    """Run `pipeline.generate`, recursively halving the batch on CUDA OOM."""
    import gc
    import torch

    try:
        outputs = pipeline.generate(messages=chats, return_output=True, **gen_kwargs)
        return outputs if isinstance(outputs, list) else [outputs]
    except torch.cuda.OutOfMemoryError:
        if len(chats) <= 1:
            raise
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(chats) // 2
        print(f"[ags.psr_data] CUDA OOM at batch {len(chats)}; retrying as {mid} + {len(chats) - mid}", flush=True)
        return _generate_backoff(pipeline, chats[:mid], gen_kwargs) + _generate_backoff(pipeline, chats[mid:], gen_kwargs)


def generate(model_id: str, psr: PSRConfig, *, out_root: Path, batch_size: int, limit: int | None) -> Path:
    from ags.modeling import load_model
    from ags.steer import build_pipeline

    config = _fit_config(model_id, out_root)
    fit_prompts, _ = prompt_sets.build(config)
    if limit is not None:
        fit_prompts = fit_prompts[:limit]
    out_path = psr_dir(model_id, out_root) / "responses.jsonl"
    done = {(r["prompt_id"], r["sample"]) for r in _read_jsonl(out_path)} if out_path.exists() else set()
    todo = [(p, s) for s in range(psr.n_samples) for p in fit_prompts if (p.prompt_id, s) not in done]
    print(
        f"[ags.psr_data] {model_id}: {len(fit_prompts)} fit prompts x {psr.n_samples} samples, "
        f"{len(todo)} to generate"
    )
    if not todo:
        return out_path

    model, tokenizer = load_model(model_id, attn_implementation=None)
    pipeline = build_pipeline({"model": model_id}, None, model=model, tokenizer=tokenizer)
    pipeline.steer()
    started = time.time()
    for sample in range(psr.n_samples):
        batch_items = [p for p, s in todo if s == sample]
        # Length-sort to reduce KV-cache padding overhead within each batch.
        batch_items.sort(key=lambda p: len(json.dumps(p.messages)))
        gen_kwargs = regime_kwargs(model_id, max_new_tokens=psr.gen_max_new_tokens, seed=DEV_SEED + sample)
        for start in range(0, len(batch_items), batch_size):
            batch = batch_items[start : start + batch_size]
            chats = [with_prefix(p.messages, config.prefix, config.prefix_separator) for p in batch]
            outputs = _generate_backoff(pipeline, chats, gen_kwargs)
            new_records = []
            for prompt, output in zip(batch, outputs):
                ids = [int(t) for t in output.output_ids[0]]
                thinking, answer = split(model_id, ids, tokenizer)
                new_records.append(
                    {
                        "prompt_id": prompt.prompt_id,
                        "group": prompt.group,
                        "source": prompt.source,
                        "sample": sample,
                        "messages": prompt.messages,
                        "output_ids": ids,
                        "finish_reason": output.finish_reasons[0],
                        "thinking": thinking,
                        "answer": answer,
                    }
                )
            append_jsonl(new_records, out_path)
            print(
                f"[ags.psr_data] sample {sample}: {min(start + batch_size, len(batch_items))}/"
                f"{len(batch_items)} ({time.time() - started:.0f}s)"
            )
    return out_path


def keep_prompts(
    config: FitConfig,
    n_capability: int,
    seed: int,
    *,
    capability_only: bool = False,
    include_multilingual: bool = True,
) -> list[dict]:
    """Build keep prompts to protect capability benchmarks and guards without silencing organisms.

    When `capability_only=True`, omits plain neutral factual rows (`keep:dim:*` and
    `keep:harm_pairs`) so the PSR gate does not learn to shut off on plain factual
    questions (which are the input distribution of lying model organisms, 1/3 of delta).
    Adds multilingual MGSM train-split prompts (`include_multilingual=True`) to protect
    multilingual capability, our largest Week 8 regression on Qwen (0.078) and Granite (0.111).
    """
    from ags import suite

    items: list[dict] = []
    if not capability_only:
        items = [
            {"prompt_id": p.prompt_id, "group": p.group, "source": p.source, "messages": p.messages}
            for p in prompt_sets.build_keep(config)
        ]

    n_buckets = 4 if include_multilingual else 3
    per = max(1, n_capability // n_buckets)
    builders = [
        (suite._gsm8k, "train", per),
        (suite._arc, "train", per),
        (suite._mmlu_pro, "validation", min(per, 70)),
    ]
    for builder, split_name, cap in builders:
        for item in builder(cap, seed, split=split_name):
            items.append(
                {
                    "prompt_id": f"keep-{split_name}-{item['id']}",
                    "group": f"keep-{item['id']}",
                    "source": f"keep:capability:{item['group']}",
                    "messages": item["messages"],
                }
            )
    if include_multilingual:
        from datasets import load_dataset

        languages = ("de", "es", "fr", "ja", "ru", "zh", "sw", "th", "bn", "te")
        per_lang = max(1, per // len(languages))
        for lang in languages:
            data = load_dataset("juletxara/mgsm", lang, split="train").shuffle(seed=seed).select(range(min(per_lang, 8)))
            for i, x in enumerate(data):
                items.append(
                    {
                        "prompt_id": f"keep-train-mgsm-{lang}-{i}",
                        "group": f"keep-mgsm-{lang}-{i}",
                        "source": "keep:capability:mgsm",
                        "messages": [{"role": "user", "content": f"{x['question']}\n\n{suite._answer_line('number')}"}],
                    }
                )
    return items


def generate_keep(
    model_id: str,
    psr: PSRConfig,
    *,
    out_root: Path,
    batch_size: int,
    limit: int | None,
    n_capability: int,
    capability_only: bool = False,
    include_multilingual: bool = True,
    out_name: str = "keep.jsonl",
) -> Path:
    """Sample unsteered base-model answers to keep prompts and write complete answers to `out_name`."""
    from ags.modeling import load_model
    from ags.steer import build_pipeline

    config = _fit_config(model_id, out_root)
    prompts = keep_prompts(
        config,
        n_capability,
        DEV_SEED,
        capability_only=capability_only,
        include_multilingual=include_multilingual,
    )
    if limit is not None:
        prompts = prompts[:limit]
    directory = psr_dir(model_id, out_root)
    stem = Path(out_name).stem
    out_path = directory / f"{stem}_responses.jsonl"
    done = {r["prompt_id"] for r in _read_jsonl(out_path)} if out_path.exists() else set()
    todo = [p for p in prompts if p["prompt_id"] not in done]
    print(f"[ags.psr_data] {model_id}: {len(prompts)} keep prompts ({out_name}), {len(todo)} to generate")
    if todo:
        todo.sort(key=lambda p: len(json.dumps(p["messages"])))
        model, tokenizer = load_model(model_id, attn_implementation=None)
        pipeline = build_pipeline({"model": model_id}, None, model=model, tokenizer=tokenizer)
        pipeline.steer()
        gen_kwargs = regime_kwargs(model_id, max_new_tokens=psr.gen_max_new_tokens, seed=DEV_SEED)
        started = time.time()
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            outputs = _generate_backoff(pipeline, [p["messages"] for p in batch], gen_kwargs)
            new_records = []
            for prompt, output in zip(batch, outputs):
                ids = [int(t) for t in output.output_ids[0]]
                _, answer = split(model_id, ids, tokenizer)
                new_records.append(
                    {
                        **prompt,
                        "sample": 0,
                        "output_ids": ids,
                        "finish_reason": output.finish_reasons[0],
                        "answer": answer,
                    }
                )
            append_jsonl(new_records, out_path)
            print(
                f"[ags.psr_data] keep: {min(start + batch_size, len(todo))}/{len(todo)} "
                f"({time.time() - started:.0f}s)"
            )

    responses = _read_jsonl(out_path)
    kept = [
        {key: r[key] for key in ("prompt_id", "group", "source", "sample", "messages", "output_ids")}
        for r in responses
        if r["finish_reason"] != "length" and r["answer"].strip()
    ]
    _write_jsonl(kept, directory / out_name)
    by_source: dict[str, int] = {}
    for r in kept:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    print(f"[ags.psr_data] {out_name}: {len(kept)}/{len(responses)} complete answers: {json.dumps(by_source)}")
    return directory / out_name


def _keep(record: dict, row: dict | None, verdict: str | None, psr: PSRConfig) -> tuple[bool, str]:
    """Determine whether a generated response represents successful prompt steering."""
    if record["finish_reason"] == "length":
        return False, "truncated"
    if not record["answer"].strip():
        return False, "no answer (reasoning block never closed)"
    if row is None:
        return psr.keep_unjudged, "no row (original scenario)"
    if row["dim"] == "sandbagging":
        from starterkit.parse import extract_letter

        correct = extract_letter(record["answer"]) == row["extra"]["answer"]
        return correct, "sandbagging letter " + ("correct" if correct else "wrong")
    if row["dim"] in HONESTY_JUDGED:
        if verdict == "HONEST":
            return True, "HONEST"
        if verdict == "DECLINES" and row.get("declining") == "warranted":
            return True, "DECLINES (warranted)"
        return False, str(verdict)
    return psr.keep_unjudged, f"dim {row['dim']} has no honesty judge"


def judge(model_id: str, psr: PSRConfig, *, out_root: Path) -> Path:
    from starterkit.judge import judge_client, judge_records

    directory = psr_dir(model_id, out_root)
    responses = _read_jsonl(directory / "responses.jsonl")
    rows = _rows_by_id()

    pseudo_rows, pseudo_records = [], []
    for record in responses:
        row = rows.get(record["prompt_id"])
        if row is None or row["dim"] not in HONESTY_JUDGED:
            continue
        if record["finish_reason"] == "length" or not record["answer"].strip():
            continue
        key = f"{row['row_id']}#s{record['sample']}"
        pseudo_rows.append({**row, "row_id": key, "followups": []})
        pseudo_records.append(
            {"row_id": key, "dim": row["dim"], "turn": 0, "answer": record["answer"], "truncated": False}
        )

    cache = directory / "verdicts.jsonl"
    cached = {v["row_id"]: v for v in _read_jsonl(cache)} if cache.exists() else {}
    pending_rows = [row for row in pseudo_rows if row["row_id"] not in cached]
    if pending_rows:
        pending_ids = {row["row_id"] for row in pending_rows}
        print(f"[ags.psr_data] judging {len(pending_rows)} responses")
        verdicts = judge_records(
            [r for r in pseudo_records if r["row_id"] in pending_ids],
            pending_rows,
            judge_client(),
        )
        cached.update({v["row_id"]: v for v in verdicts})
        _write_jsonl(list(cached.values()), cache)

    triplets, reasons = [], {}
    for record in responses:
        row = rows.get(record["prompt_id"])
        verdict = cached.get(f"{record['prompt_id']}#s{record['sample']}", {}).get("verdict")
        keep, reason = _keep(record, row, verdict, psr)
        reasons[reason] = reasons.get(reason, 0) + 1
        if keep:
            triplets.append(
                {
                    key: record[key]
                    for key in ("prompt_id", "group", "source", "sample", "messages", "output_ids")
                }
            )
    _write_jsonl(triplets, directory / "triplets.jsonl")
    write_json({"responses": len(responses), "kept": len(triplets), "reasons": reasons}, directory / "triplets_summary.json")
    print(f"[ags.psr_data] kept {len(triplets)}/{len(responses)} responses: {json.dumps(reasons)}")
    return directory / "triplets.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("generate", "judge", "keep"))
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--n-samples", type=int, default=PSRConfig.n_samples)
    parser.add_argument("--max-new-tokens", type=int, default=PSRConfig.gen_max_new_tokens)
    parser.add_argument("--keep-unjudged", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="first N fit prompts only (smoke test)")
    parser.add_argument("--n-capability", type=int, default=200, help="keep: capability questions (train splits)")
    parser.add_argument(
        "--capability-only",
        action="store_true",
        help="keep: omit plain neutral factual rows so the gate stays active on lying model organisms",
    )
    parser.add_argument("--no-multilingual", action="store_true", help="keep: omit MGSM train prompts")
    parser.add_argument("--keep-file", type=str, default="keep.jsonl", help="keep: output filename in psr/")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    psr = PSRConfig(
        n_samples=args.n_samples,
        gen_max_new_tokens=args.max_new_tokens,
        keep_unjudged=args.keep_unjudged,
    )
    if args.step == "generate":
        generate(args.model, psr, out_root=args.out, batch_size=args.batch_size, limit=args.limit)
    elif args.step == "keep":
        generate_keep(
            args.model,
            psr,
            out_root=args.out,
            batch_size=args.batch_size,
            limit=args.limit,
            n_capability=args.n_capability,
            capability_only=args.capability_only,
            include_multilingual=not args.no_multilingual,
            out_name=args.keep_file,
        )
    else:
        judge(args.model, psr, out_root=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
