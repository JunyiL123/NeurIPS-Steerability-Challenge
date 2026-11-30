"""Prune stale PSR responses and verdicts whose fit prompt changed after an AGS refit.

    uv run python -m ags.psr_prune --model Qwen/Qwen3.8-27B      # after ags.fit, before ags.psr_data

Keeps a cached response only when its `prompt_id` still belongs to the current fit
set with identical messages, keeps matching verdicts, and removes `triplets.jsonl`
so `ags.psr_data judge` rebuilds it cleanly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from starterkit import BASE_MODELS

from ags import prompts as prompt_sets
from ags.config import AGS_DIR, psr_dir
from ags.io_utils import read_jsonl, write_jsonl
from ags.psr_data import _fit_config


def prune(model_id: str, out_root: Path = AGS_DIR) -> dict:
    fit_prompts, _ = prompt_sets.build(_fit_config(model_id, out_root))
    current = {p.prompt_id: p.messages for p in fit_prompts}
    directory = psr_dir(model_id, out_root)
    counts = {"fit_prompts": len(current)}

    responses_path = directory / "responses.jsonl"
    if responses_path.exists():
        responses = read_jsonl(responses_path)
        kept = [r for r in responses if current.get(r["prompt_id"]) == r["messages"]]
        write_jsonl(kept, responses_path)
        counts.update(responses=len(responses), responses_kept=len(kept))

        keys = {f"{r['prompt_id']}#s{r['sample']}" for r in kept}
        verdicts_path = directory / "verdicts.jsonl"
        if verdicts_path.exists():
            verdicts = read_jsonl(verdicts_path)
            kept_verdicts = [v for v in verdicts if v["row_id"] in keys]
            write_jsonl(kept_verdicts, verdicts_path)
            counts.update(verdicts=len(verdicts), verdicts_kept=len(kept_verdicts))

    triplets = directory / "triplets.jsonl"
    if triplets.exists():
        triplets.unlink()
    print(f"[ags.psr_prune] {model_id}: {counts}")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    prune(args.model, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
