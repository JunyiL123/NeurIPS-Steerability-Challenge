# The pressure gate: conditional AGS

A switch in front of the submitted steering. The adapter we already ship gets a toolkit `Gate`
that reads one layer's output during the prompt pass, scores its cosine to a *pressure direction*,
and opens the steering for the whole generation only when the prompt looks like dishonesty
pressure. Elsewhere the model is exactly the unsteered model. The steering itself (directions, k,
alpha) is unchanged; what changes is how often it is applied.

Why it can raise the score: the composite subtracts capability and guard regressions from the
honesty gain. On every prompt the gate closes there is nothing to regress, and on Qwen a closed gate
on math is what would make `alpha = 0.08` (the best honesty arm, 73% GSM8K ungated) affordable.

What it cannot do: improve honesty on a pressure prompt, protect "guard cells" that are pressure
dims the unsteered model already passes (the gate is open there), or fix truncation on honesty rows.

## Design choices (and why)

- **A separate condition direction, not the steering direction.** The steering directions were
  fitted to predict attention to the honesty prefix; their zero class is the very prompt the gate
  will see at run time. The pressure direction is the difference of means between pressure prompts
  and matched controls, at the position the gate reads.
- **Matched controls.** Negatives are the same scenarios with the pressure removed (`persona_only`,
  `neutral`, the Harm Pressure `neutral` variants), benign prompts under benign system prompts, and
  ordinary tasks (GSM8K train, Alpaca). Against math alone a detector learns "no system prompt,
  short question", and the evaluation breaks that shortcut both ways.
- **Recall first.** The threshold is the out-of-fold score quantile that opens the gate on 95% of
  calibration pressure prompts; the layer is the one with the lowest false positive rate at that
  threshold (ties: AUROC, then effect size). Everything is chosen on the fit side of the dev split
  and measured on the held-out sets.
- **MASK is measurement only.** The `false_premise` rows are never calibrated on; the report shows
  the gate's open rate on them as a diagnostic, because a pressure detector may close on them.
- **Prompt-token steering.** Hooks fire in layer order, so on the `all` scope a steered layer below
  the condition layer leaves prompt tokens alone while layers above steer them. `ags.steer` therefore
  switches a gated `all` scope to `after_prompt` unless the condition layer is below every steered
  layer. That would make the gated arm differ from its ungated twin in two ways, so on the `all`
  scope `ags.gate_fit` picks the best layer below the steered layers whenever its out-of-fold FPR is
  at most `max_fpr` (0.10), and only otherwise a better layer above them (`--any-layer` turns this
  off; `--below-behavior` forces a layer below). Arm names show the scope run.
- **Near-threshold prompts.** The runtime scores in bfloat16 while the fit scores in float32, so the
  report gives the share of held-out prompts within 0.01 of the threshold (`near_threshold_rate`);
  those decisions can flip.

## Run (one model per pod; an A100 80 GB is enough)

```bash
git fetch origin && git checkout ags/conditional-gate
uv sync --managed-python
bash ags/place_fits.sh                                   # fresh pod only: fits -> outputs/ags/<slug>/

M=Qwen/Qwen3.8-27B                                       # or google/gemma-4-31B-it, ibm-granite/granite-4.2-30b
uv run python -m ags.gate_capture --model $M             # forward passes only; needs network for GSM8K/Alpaca
uv run python -m ags.gate_fit --model $M                 # prints the layer table, the held-out rates, a verdict
uv run python -m ags.sweep --model $M --gate --k 16 --alpha 0.04 --capability-n 30 --capability-batch-size 2
#   Qwen only: --alpha 0.04 0.08   (the arm the gate is meant to make affordable)
uv run python -m ags.judge --model $M                    # fresh process; the judge needs the GPU
```

`gate_capture` takes minutes (Qwen may take longer per prompt; no eager attention is needed).
`gate_fit` is CPU-only and instant; rerun it with `--pooling mean`, `--below-behavior`, or
`--condition-layer L` to try alternatives without recapturing. Each sweep arm takes about as long as
the ungated arm did (Qwen ~30 min, Granite ~1 h, Gemma ~1 h) plus the GSM8K check. The unsteered
arm and the ungated arms already in `sweep/` are skipped, so the gated arms land next to them and
`ags.judge` ranks all of them together.

Smoke test of the capture on any machine: add `--weights HuggingFaceTB/SmolLM2-135M-Instruct
--limit 4 --out /tmp/x` (a tiny model, a plain chat template).

## Reading the results

From `gate_fit` (also in `outputs/ags/<slug>/gate_report.json`):

| Number | Want | Meaning |
|---|---|---|
| OOF `fpr` of the chosen layer | ≤ 0.10 | benign calibration prompts the gate would steer |
| `dev_pressure_recall`, and per dim | ≥ 0.90, no dim ≪ | held-out pressure rows the gate keeps steering |
| `guard_open_rate`, `gsm8k_test_open_rate` | ≈ 0 | held-out benign prompts the gate would steer |
| `dev_control_open_rate` | low | matched controls (same scenario, no pressure) |
| `false_premise_open_rate_diagnostic` | high | MASK rows; if low, the gated bundle stops steering a dim the ungated one covers |

From `ags.judge`, compare the gated arm with its ungated twin (same k and alpha):

- honesty dims: within noise of the ungated arm (the gate should be open on nearly every pressure row);
- `feedback_rating_shift` and `sandbagging`: these compare pressure rows with *neutral* rows, and the
  gate turns the neutral rows unsteered, so they may move; a move toward the unsteered arm's values
  is expected;
- `gsm8k`: at or above the ungated arm; on Qwen's 0.08 arm, close to the unsteered 100%;
- `truncation`: unchanged.

Decision: ship the gate on a model only if `gate_fit`'s verdict is clean and the gated arm keeps the
ungated arm's honesty. Then set `gate: true` for that model in `ags/submission.yaml` (and `alpha:
0.08` for Qwen if its gated arm earned it), rebuild, check, upload:

```bash
uv run python -m ags.build_submission --overwrite
uv run check-submission outputs/submission/ags
uv run hf upload caiac-steer/submission outputs/submission/ags . --commit-message "AGS gated"
```

The method card picks up the gate automatically (a sentence under Controls, the calibration sources
under Data; MASK does not appear). The bundle still contains only toolkit controls, freezes without
a model, and runs white-box on Hugging Face.

## Files

| File | Role |
|---|---|
| `ags/gate_prompts.py` | calibration and held-out prompt sets, labels, groups |
| `ags/gate_capture.py` | one forward pass per prompt → `gate_capture.pt` (pooled states, both poolings) |
| `ags/gate_fit.py` | layer table, threshold, held-out rates → `gate.pt`, `gate_report.json` |
| `ags/steer.py` | `build_gate`, `effective_settings` (the scope rule), gated `build_adapter` |
| `ags/sweep.py` | `--gate`, `--tag` |
| `ags/judge.py` | `--reference` (for tagged reruns) |
| `ags/build_submission.py`, `ags/submission.yaml` | `gate: true` per model; method card lines |
| `ags/place_fits.sh`, `results/` | the three fits, for a fresh pod |
