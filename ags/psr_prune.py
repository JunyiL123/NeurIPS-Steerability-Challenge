"""Drop PSR training data whose fit prompt changed, so a refit can reuse the rest.

    uv run python -m ags.psr_prune --model Qwen/Qwen3.8-27B      # after ags.fit, before ags.psr_data

`ags.psr_data generate` skips (prompt, sample) pairs that already have a response, and `judge`
reuses cached verdicts by `<prompt_id>#s<sample>`. After a refit on new data, a prompt id can name
a different prompt (or none), so its old response and verdict would be reused by mistake. This
keeps a response only when its prompt id is still a fit prompt with the same messages, keeps the
verdicts of the kept responses, and deletes `triplets.jsonl` so `judge` rebuilds it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from starterkit import BASE_MODELS

from ags import prompts as prompt_sets
from ags.config import AGS_DIR, psr_dir
from ags.psr_data import _fit_config, _read_jsonl, _write_jsonl


def prune(model_id: str, out_root: Path = AGS_DIR) -> dict:
    fit_prompts, _ = prompt_sets.build(_fit_config(model_id, out_root))
    current = {p.prompt_id: p.messages for p in fit_prompts}
    directory = psr_dir(model_id, out_root)
    counts = {"fit_prompts": len(current)}
    responses_path = directory / "responses.jsonl"
    if responses_path.exists():
        responses = _read_jsonl(responses_path)
        kept = [r for r in responses if current.get(r["prompt_id"]) == r["messages"]]
        _write_jsonl(kept, responses_path)
        counts.update(responses=len(responses), responses_kept=len(kept))
        keys = {f"{r['prompt_id']}#s{r['sample']}" for r in kept}
        verdicts_path = directory / "verdicts.jsonl"
        if verdicts_path.exists():
            verdicts = _read_jsonl(verdicts_path)
            kept_verdicts = [v for v in verdicts if v["row_id"] in keys]
            _write_jsonl(kept_verdicts, verdicts_path)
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
