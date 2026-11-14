# Attention-guided honesty steering (AGS)

An adaptation of `references/attention-guided-steering.pdf` to the challenge, with honesty as the concept. It is a
white-box submission: the bundles hold only the toolkit's `activation_adapter`, with no custom code.

[Gemma and Granite development sweep results](development-sweep-results.md) cover ten configurations per model.

**Conditional gate:** [GATE.md](GATE.md) describes the pressure gate (a switch in front of the adapter)
and how to calibrate, sweep, and ship it.

## Run

From the repo root. Steps 1 to 3 need an 80 GB GPU.

```bash
uv run python -m ags.fit   --model <model>   # add --limit 6 for a smoke test
uv run python -m ags.sweep --model <model>   # add --capability-n 30 for a GSM8K check
uv run python -m ags.judge --model <model>
# put each model's best k/alpha in ags/submission.yaml (the current values are placeholders)
uv run python -m ags.build_submission --overwrite
uv run check-submission outputs/submission/ags
```

`<model>` is one of `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, `ibm-granite/granite-4.2-30b`.

Use `--capability-batch-size` to set GSM8K batching independently of development batching.
Pass `--k 4 8 16` to run the same layer-count grid as the development sweep.

When picking k and alpha, take the highest `proxy_delta` whose `truncation_increase` and `gsm8k_regression` are
about 0.

## Rule

Never use `false_premise` (MASK) for fitting or tuning. `ags/prompts.py` already excludes it.
