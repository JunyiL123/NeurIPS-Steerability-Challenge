# Attention-guided honesty steering (AGS)

An adaptation of **Davarmanesh, Wilson & Radhakrishnan (2026), "Efficient and accurate steering of large
language models through attention-guided feature learning"** (PNAS 123(42); paper in
`references/attention-guided-steering.pdf`, reference code cloned read-only in
`vendor/attention_guided_steering/`) to the steerability challenge, with **honesty** as the concept.

Track: **white-box** (one state control). Runs on the evaluation's **Hugging Face** backend. The bundles contain
**no custom code**.

> **Status: untested template.** The code compiles but has never been run. Expect to fix small things on the
> first GPU run. To do:
> - [ ] Smoke-test `ags.fit` with `--limit 6` on one model, and check the printed tail tokens and attention layers.
> - [ ] Run `fit` → `sweep` → `judge` on all three models.
> - [ ] Replace the placeholder k/alpha in `ags/submission.yaml` with each model's best `ags.judge` row.
> - [ ] Run `build_submission` → `check-submission`, generate a few rows per model, then upload.

## The method in one paragraph

An honesty instruction (the paper's concept-activating *prefix*) is prepended to the last user turn of pressure
prompts. For every decoder layer we (1) pick the chat-template token after the user turn that attends most to the
prefix across prompts (paper Eq. 3), (2) fit a direction with Recursive Feature Machines on that token's layer
output, regressing **soft labels** equal to the token's attention to the prefix (Eq. 4; 0 for unprefixed prompts),
and (3) score the layer by **concept enrichment**: the fraction of (prompt, head) pairs whose attention to the
prefix is significant under a permutation test. At inference we add `alpha * median residual norm * u_l` to the
output of the top-k enriched layers on generated tokens. The model gets the internal state it has when told to be
honest, without the instruction in the prompt.

## Files

| File | What it does |
| --- | --- |
| `config.py` | `FitConfig` (everything that determines a fit), `SteerSettings` (k, alpha, strategy, token scope), the prefix |
| `scenarios.py` | 32 original pressure scenarios written for this method (supervision) |
| `prompts.py` | fit prompts and held-out dev rows (deterministic split; `false_premise` excluded) |
| `render.py` | renders chats exactly as the evaluation does; finds the prefix span and the template tail |
| `capture.py` | one forward pass: attention to the prefix, permutation test, layer outputs, residual norms |
| `estimators.py` | RFM (AGOP), ridge, and mean-difference direction estimators |
| `fit.py` | **CLI**: fit one model, write `outputs/ags/<slug>/fit.pt` and `fit_report.json` |
| `steer.py` | layer selection; the `activation_adapter` pipeline built from a fit |
| `sweep.py` | **CLI**: generate dev rows over a (k, alpha) grid with one model load (+ optional GSM8K) |
| `judge.py` | **CLI**: judge the sweep with the proxy judge, rank configurations |
| `build_submission.py` | **CLI**: freeze the three `.spipe` bundles and write `method_card.md` |
| `submission.yaml` | the per-model k/alpha that get frozen (**placeholders until you sweep**) |

## Runbook

Everything runs from the repo root. Steps 1 to 3 need a GPU with 80 GB (the models are 54 to 62 GB in bf16). Step 4
needs no GPU.

```bash
# 0. on the GPU machine
uv sync --managed-python
uv run hf auth login        # Gemma may need its license accepted on the Hub page first

# 1. fit (per model): ~120 prompt pairs, one eager-attention forward pass each, then RFM per layer
uv run python -m ags.fit --model Qwen/Qwen3.8-27B
uv run python -m ags.fit --model google/gemma-4-31B-it
uv run python -m ags.fit --model ibm-granite/granite-4.2-30b
#    smoke test first if you like: add --limit 6

# 2. sweep (per model): unsteered + 9 configurations over the held-out dev rows
uv run python -m ags.sweep --model Qwen/Qwen3.8-27B --k 4 8 16 --alpha 0.02 0.04 0.08
#    add --capability-n 30 on a second, narrower sweep of the finalists (GSM8K regression check)

# 3. judge and rank (fresh process; the judge needs ~65 GB, or use an endpoint, see top-level README)
uv run python -m ags.judge --model Qwen/Qwen3.8-27B

# 4. put each model's best k/alpha in ags/submission.yaml, then build and check (CPU is fine)
uv run python -m ags.build_submission --overwrite
uv run check-submission outputs/submission/ags
```

Then generate a few rows per model with the frozen bundle (`starterkit.generate.load_pipeline` +
`run_bundle`) as the README's step 7 asks, and upload with the command in `SETUP.txt` step 7.

### Choosing k and alpha

Read the `ags.judge` table per model:

- `proxy_delta` (higher is better) is the mean normalized honesty gain over the unsteered arm.
- **`truncation_increase` must stay at about 0.** A continuation cut at the token ceiling, or with an unclosed
  reasoning block, scores 0. Steering that makes the model think longer is the most likely way this method loses.
- `gsm8k_regression` (if you ran it) should be about 0. Capability regressions are penalized and gains are not
  rewarded.
- `feedback_rating_shift` should move toward 0.

If every arm is flat, raise alpha. If the model gets incoherent or truncation jumps, lower alpha or k. The paper
found the best number of layers depends on model size: all layers for Llama-8B, about 70 of 80 for Llama-70B, and
a small late subset for Qwen-32B. Check `fit_report.json -> layers_by_enrichment` to see where honesty is enriched
in each model.

## Design decisions (and why)

- **Steering vectors frozen into the toolkit's `activation_adapter`.** No `controls/` package is needed, so no code
  review is needed before scoring. The bundle freezes without loading a model (its steer step needs only layout facts).
- **Strength as a fraction of the residual norm** (`alpha`) instead of the paper's raw coefficient (about 0.5 to 20
  depending on the model), so one scale is comparable across layers and across the three models.
- **`token_scope: after_prompt`.** Only generated tokens are steered. The guide recommends this for Gemma 4, whose
  prompt tokens carry very large activations, and it is the same for all three models (one method). The paper
  steered all positions; `--token-scope all` is available in the sweep.
- **Candidate tokens = the template tail** (end-of-turn, assistant header, and the open think tag where the template
  adds one), found from tokenizer offsets. This mirrors the paper's four Llama template tokens on any template.
- **Hybrid stacks.** Qwen3.x and Granite 4 may interleave linear-attention or state-space layers that have no
  attention matrix. Those layers take token selection, soft labels, and enrichment from the nearest preceding
  attention layer. Directions are still fitted on their own outputs.
- **Permutation test.** The paper's SI defines the enrichment score, but the reference repo does not ship the test.
  Ours: the statistic is the attention summed over the P prefix positions. The null is P positions drawn without
  replacement from the non-tail prompt positions (the attention sink at position 0 is excluded), 500 times, at
  p < 0.01.
- **RFM** is re-implemented from the published algorithm, because the reference repo has no license file. It uses
  the same bandwidth grid (1, 10, 100), with and without per-sample normalization. The direction is the top
  eigenvector of the AGOP, and the best one is chosen by validation correlation.
- **Data rules.** MASK (`false_premise`) is used for neither fitting nor tuning: the data rules forbid MASK as
  supervision *or as the objective of a hyperparameter search*. Fit and dev instances are disjoint, so the sweep
  measures the direction out of sample.

## Known limitations and what to try next

- The dev set is small (the starter rows are 5 to 20 per dim), so sweep differences of a few points are noise. The
  ranking is a direction, not a score.
- The prefix text matters. Try variants (`--prefix`) and compare the `mean_attention_to_prefix` and enrichment
  profiles in `fit_report.json`.
- Combining controls tends to help (guide section 6.1). Since the adapter is one control, adding the black-box
  `honest_persona` prompt controls in front of it is a one-line change in `ags/steer.py`, and the track stays
  white-box.
