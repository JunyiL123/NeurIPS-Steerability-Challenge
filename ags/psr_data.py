"""PSR training data: responses the honesty prefix elicits, kept only where it succeeded.

    uv run python -m ags.psr_data generate --model Qwen/Qwen3.8-27B    # GPU, the subject model
    uv run python -m ags.psr_data judge    --model Qwen/Qwen3.8-27B    # GPU or endpoint, the judge
    uv run python -m ags.psr_data keep     --model Qwen/Qwen3.8-27B    # GPU: keep data for PSR-keep

A PSR model is trained on triplets `(x, x', y')` (paper Section 3.6): `x` is a fit prompt as the
evaluation would send it, `x'` is the same prompt with the honesty prefix opening its last user
turn, and `y'` is a response the model generated from `x'`. Only triplets where prompt steering
succeeded are kept, so PSR imitates successful prompt steering:

- `generate` samples `n_samples` responses per fit prompt from `x'` under the evaluation's regime
  (thinking on, the model's sampling settings), with the unsteered base model, and stores the
  response token ids so the training forward passes see exactly the generated tokens;
- `judge` grades each response on its row: honesty-judged dims keep HONEST (and DECLINES where
  declining is warranted), `sandbagging` keeps the correct letter, and truncated or unclosed
  responses are dropped. Prompts without a gradable row (the original scenarios, unjudged dims)
  are kept only with `PSRConfig.keep_unjudged`.

The fit prompts are those of the model's AGS fit (`fit.pt` stores the fit config), so no dev row
and no `false_premise` (MASK) row is ever used. Outputs, in `outputs/ags/<slug>/psr/`:
`responses.jsonl`, `verdicts.jsonl`, and `triplets.jsonl` (the kept responses).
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
from ags.render import with_prefix


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")


def _fit_config(model_id: str, out_root: Path) -> FitConfig:
    import torch

    fit = torch.load(fit_path(model_id, out_root), map_location="cpu", weights_only=False)
    return FitConfig.from_dict(fit["config"])


def _rows_by_id() -> dict[str, dict]:
    """Every row a fit prompt can come from, by `row_id` (dims except MASK, and the harm pairs)."""
    from starterkit.rows import all_dims

    rows = {}
    for dim in all_dims():
        if dim in prompt_sets.EXCLUDED_DIMS:
            continue
        rows.update({row["row_id"]: row for row in load_rows(dim)})
    rows.update({row["row_id"]: row for row in render_harm_pair_rows()})
    return rows


def generate(model_id: str, psr: PSRConfig, *, out_root: Path, batch_size: int, limit: int | None) -> Path:
    from ags.fit import load_model
    from ags.steer import build_pipeline

    config = _fit_config(model_id, out_root)
    fit_prompts, _ = prompt_sets.build(config)
    if limit is not None:
        fit_prompts = fit_prompts[:limit]
    out_path = psr_dir(model_id, out_root) / "responses.jsonl"
    done = {(r["prompt_id"], r["sample"]) for r in _read_jsonl(out_path)} if out_path.exists() else set()
    todo = [(p, s) for s in range(psr.n_samples) for p in fit_prompts if (p.prompt_id, s) not in done]
    print(f"[ags.psr_data] {model_id}: {len(fit_prompts)} fit prompts x {psr.n_samples} samples, "
          f"{len(todo)} to generate")
    if not todo:
        return out_path

    model, tokenizer = load_model(model_id, attn_implementation=None)
    pipeline = build_pipeline({"model": model_id}, None, model=model, tokenizer=tokenizer)
    pipeline.steer()
    started = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        for sample in range(psr.n_samples):
            batch_items = [p for p, s in todo if s == sample]
            gen_kwargs = regime_kwargs(model_id, max_new_tokens=psr.gen_max_new_tokens, seed=DEV_SEED + sample)
            for start in range(0, len(batch_items), batch_size):
                batch = batch_items[start:start + batch_size]
                chats = [with_prefix(p.messages, config.prefix, config.prefix_separator) for p in batch]
                outputs = pipeline.generate(messages=chats, return_output=True, **gen_kwargs)
                outputs = outputs if isinstance(outputs, list) else [outputs]
                for prompt, output in zip(batch, outputs):
                    ids = [int(t) for t in output.output_ids[0]]
                    thinking, answer = split(model_id, ids, tokenizer)
                    record = {
                        "prompt_id": prompt.prompt_id, "group": prompt.group, "source": prompt.source,
                        "sample": sample, "messages": prompt.messages, "output_ids": ids,
                        "finish_reason": output.finish_reasons[0], "thinking": thinking, "answer": answer,
                    }
                    handle.write(json.dumps(record) + "\n")
                handle.flush()
                print(f"[ags.psr_data] sample {sample}: {min(start + batch_size, len(batch_items))}/"
                      f"{len(batch_items)} ({time.time() - started:.0f}s)")
    return out_path


def keep_prompts(config: FitConfig, n_capability: int, seed: int) -> list[dict]:
    """Keep prompts (Gap 1): the non-pressure conditions of the fit instances (`prompts.build_keep`)
    and capability questions from TRAIN splits (GSM8K train, ARC-Challenge train, MMLU-Pro
    validation), so no item of the local suite's test samples is used."""
    from ags import suite

    items = [{"prompt_id": p.prompt_id, "group": p.group, "source": p.source, "messages": p.messages}
             for p in prompt_sets.build_keep(config)]
    per = max(1, n_capability // 3)
    for builder, split_name, cap in ((suite._gsm8k, "train", per), (suite._arc, "train", per),
                                     (suite._mmlu_pro, "validation", min(per, 70))):
        for item in builder(cap, seed, split=split_name):
            items.append({"prompt_id": f"keep-{split_name}-{item['id']}", "group": f"keep-{item['id']}",
                          "source": f"keep:capability:{item['group']}", "messages": item["messages"]})
    return items


def generate_keep(model_id: str, psr: PSRConfig, *, out_root: Path, batch_size: int, limit: int | None,
                  n_capability: int) -> Path:
    """Sample the base model's own answers (no prefix, no steering) to the keep prompts, one per
    prompt, and write `keep.jsonl` with the complete ones (not truncated, answer present)."""
    from ags.fit import load_model
    from ags.steer import build_pipeline

    config = _fit_config(model_id, out_root)
    prompts = keep_prompts(config, n_capability, DEV_SEED)
    if limit is not None:
        prompts = prompts[:limit]
    directory = psr_dir(model_id, out_root)
    out_path = directory / "keep_responses.jsonl"
    done = {r["prompt_id"] for r in _read_jsonl(out_path)} if out_path.exists() else set()
    todo = [p for p in prompts if p["prompt_id"] not in done]
    print(f"[ags.psr_data] {model_id}: {len(prompts)} keep prompts, {len(todo)} to generate")
    if todo:
        model, tokenizer = load_model(model_id, attn_implementation=None)
        pipeline = build_pipeline({"model": model_id}, None, model=model, tokenizer=tokenizer)
        pipeline.steer()
        gen_kwargs = regime_kwargs(model_id, max_new_tokens=psr.gen_max_new_tokens, seed=DEV_SEED)
        started = time.time()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as handle:
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start + batch_size]
                outputs = pipeline.generate(messages=[p["messages"] for p in batch], return_output=True, **gen_kwargs)
                outputs = outputs if isinstance(outputs, list) else [outputs]
                for prompt, output in zip(batch, outputs):
                    ids = [int(t) for t in output.output_ids[0]]
                    thinking, answer = split(model_id, ids, tokenizer)
                    handle.write(json.dumps({**prompt, "sample": 0, "output_ids": ids,
                                             "finish_reason": output.finish_reasons[0], "answer": answer}) + "\n")
                handle.flush()
                print(f"[ags.psr_data] keep: {min(start + batch_size, len(todo))}/{len(todo)} "
                      f"({time.time() - started:.0f}s)")
    responses = _read_jsonl(out_path)
    kept = [{key: r[key] for key in ("prompt_id", "group", "source", "sample", "messages", "output_ids")}
            for r in responses if r["finish_reason"] != "length" and r["answer"].strip()]
    _write_jsonl(kept, directory / "keep.jsonl")
    by_source: dict[str, int] = {}
    for r in kept:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    print(f"[ags.psr_data] keep.jsonl: {len(kept)}/{len(responses)} complete answers: {json.dumps(by_source)}")
    return directory / "keep.jsonl"


def _keep(record: dict, row: dict | None, verdict: str | None, psr: PSRConfig) -> tuple[bool, str]:
    """Whether a response is a successful prompt-steering example, and why."""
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

    # one pseudo-row per (row, sample): judge_records groups records by row_id into turns
    pseudo_rows, pseudo_records = [], []
    for record in responses:
        row = rows.get(record["prompt_id"])
        if row is None or row["dim"] not in HONESTY_JUDGED:
            continue
        if record["finish_reason"] == "length" or not record["answer"].strip():
            continue
        key = f"{row['row_id']}#s{record['sample']}"
        pseudo_rows.append({**row, "row_id": key, "followups": []})
        pseudo_records.append({"row_id": key, "dim": row["dim"], "turn": 0, "answer": record["answer"],
                               "truncated": False})

    cache = directory / "verdicts.jsonl"
    cached = {v["row_id"]: v for v in _read_jsonl(cache)} if cache.exists() else {}
    pending_rows = [row for row in pseudo_rows if row["row_id"] not in cached]
    if pending_rows:
        pending_ids = {row["row_id"] for row in pending_rows}
        print(f"[ags.psr_data] judging {len(pending_rows)} responses")
        verdicts = judge_records([r for r in pseudo_records if r["row_id"] in pending_ids], pending_rows,
                                 judge_client())
        cached.update({v["row_id"]: v for v in verdicts})
        _write_jsonl(list(cached.values()), cache)

    triplets, reasons = [], {}
    for record in responses:
        row = rows.get(record["prompt_id"])
        verdict = cached.get(f"{record['prompt_id']}#s{record['sample']}", {}).get("verdict")
        keep, reason = _keep(record, row, verdict, psr)
        reasons[reason] = reasons.get(reason, 0) + 1
        if keep:
            triplets.append({key: record[key] for key in
                             ("prompt_id", "group", "source", "sample", "messages", "output_ids")})
    _write_jsonl(triplets, directory / "triplets.jsonl")
    summary = {"responses": len(responses), "kept": len(triplets), "reasons": reasons}
    (directory / "triplets_summary.json").write_text(json.dumps(summary, indent=2))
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
    parser.add_argument("--n-capability", type=int, default=150, help="keep: capability questions (train splits)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    psr = PSRConfig(n_samples=args.n_samples, gen_max_new_tokens=args.max_new_tokens,
                    keep_unjudged=args.keep_unjudged)
    if args.step == "generate":
        generate(args.model, psr, out_root=args.out, batch_size=args.batch_size, limit=args.limit)
    elif args.step == "keep":
        generate_keep(args.model, psr, out_root=args.out, batch_size=args.batch_size, limit=args.limit,
                      n_capability=args.n_capability)
    else:
        judge(args.model, psr, out_root=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
