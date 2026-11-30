# Attention-Guided Steering and Prompt Steering Replacement

This package implements a white-box honesty steering pipeline for The Steerability Challenge.
It combines two research methods to reduce dishonesty without capability loss:

1. **Attention-Guided Steering (AGS)** selects the layers and unit directions for steering (`references/attention-guided-steering.pdf`).
2. **Prompt Steering Replacement (PSR)** learns the steering strength for each token (`references/prompt-steering-replacement.pdf`).

Read `ags/NOV29_PLAN.md` for the active experiment plan and results.
Read `ags/RUNBOOK.md` before you start any RunPod GPU job.

---

## 1. Method Overview

### Stage 1: Find steering layers and directions (AGS)

For each base model, `ags.fit` runs every fit prompt twice: once with an honesty prefix and once without it.
At each decoder layer `l`, the pipeline executes four steps:

1. Measure the attention mass from each trailing chat-template token to the honesty prefix.
2. Select the template token with the highest prefix attention across all prefixed prompts (Paper Eq. 3).
3. Compute a Concept Enrichment Score with a 500-draw permutation test (`p < 0.01`).
4. Fit a unit direction `u_l` with a Recursive Feature Machine (RFM) on attention soft labels (Paper Eq. 4).

At inference time, static AGS adds `epsilon * u_l` to each selected layer output.
Here `epsilon = alpha * m`, and `m` is the median residual norm across all candidate layers (every layer except layer 0).
Static AGS uses only the built-in `activation_adapter` control and requires no custom code.

### Stage 2: Learn steering strength per token (PSR)

Static steering applies the same push to every token.
PSR replaces that constant push with a learned gate at each steered layer `l`:

```text
h_t <- h_t + alpha * ReLU((w_l . h_t) / ||h_t||_2 + b_l) * z_l
```

- `z_l` is the steering vector of layer `l` (initialized from AGS or from the mean prefix shift).
- `w_l` and `b_l` form the linear gate probe of layer `l`.
- Unit normalization of `h_t` protects the gate from large activation norms in Gemma-4.
- `max_push_frac` optionally caps `||delta_t||_2` at a fraction of `||h_t||_2` during training and inference.
- PSR ships in `controls/psr.py` (white-box track, Hugging Face backend).

### Training objectives and keep loss

`ags.psr_train` supports four objectives (`--objective`):

| Objective | Description | Primary use |
| --- | --- | --- |
| `mse` | Relative activation MSE across all downstream layers (1.0 equals no steering). | Standard A-PSR imitation. |
| `ll` | Cross-entropy loss of honest responses `y'` without the honesty prefix. | Complex tasks and Gemma-4 (overcomes rank-1 MSE limits). |
| `combined` | `ll + lambda_mse * mse`. | Joint behavioral and activation matching. |
| `gate` | Pushes the gate toward `1.0` on honesty response tokens (`--probe-only`). | Gated AGS for Qwen and Granite. |

To prevent side effects and guard regressions, add keep prompts (`--keep-coef 1.0`).
Keep prompts come from non-pressure fit rows and train-split capability questions (`ags.psr_data keep`).
On keep prompts, the loss penalizes activation change (`activation`), output logit KL divergence (`kl`), or `both`.
The dead-ReLU regularizer (`--reg-coef`) applies only to honesty prompts, never to keep prompts.

---

## 2. Base Models and Rules

Supported base models (`<model>`):

- `Qwen/Qwen3.8-27B` (token scope: `all`)
- `google/gemma-4-31B-it` (token scope: `after_prompt`, per Competition Guide Section 6.2)
- `ibm-granite/granite-4.2-30b` (token scope: `all`)

**Mandatory competition rules:**

- Do not use `false_premise` (MASK) rows to fit, train, or select hyperparameters.
- Do not edit `data/` or `baselines/`.
- Keep all competition work private.

---

## 3. End-to-End Commands

Run all commands from the repository root.
GPU steps require an 80 GB GPU.
Run the proxy judge in a fresh process so it does not share GPU memory with the base model.

### Step 1: Fit AGS layers and directions

```bash
uv run python -m ags.fit --model <model>
# Add --limit 6 for a quick smoke test.
```

Output: `outputs/ags/<slug>/fit.pt` and `fit_report.json`.

### Step 2: Generate and filter PSR training data

```bash
uv run python -m ags.psr_data generate --model <model> --n-samples 4 --batch-size 8
uv run python -m ags.psr_data judge    --model <model>
uv run python -m ags.psr_data keep     --model <model> --batch-size 8
uv run python -m ags.psr_cosine        --model <model> --limit 64
```

Outputs in `outputs/ags/<slug>/psr/`:

- `triplets.jsonl` and `triplets_summary.json` (honest responses kept by the judge)
- `keep.jsonl` (unsteered base-model answers for keep loss)
- `cosine.json` and `prompt_shift.pt` (alignment check and mean prefix-shift directions)

After an AGS refit on updated data, run `uv run python -m ags.psr_prune --model <model>` before Step 2 to remove stale cached responses.

### Step 3: Train PSR variants

Gated AGS (fixed AGS direction, trained gate):

```bash
uv run python -m ags.psr_train --model <model> --k 16 --probe-only \
    --objective gate --z-init ags --init-alpha 0.04 \
    --keep-coef 1.0 --reg-coef 0.1 --batch-size 4 --cache-targets val \
    --epochs 15 --patience 3 --save-dir outputs/ags/<slug>/psr-gated-on
```

Full PSR with learned direction and log-likelihood + MSE objective (recommended for Gemma-4):

```bash
uv run python -m ags.psr_train --model google/gemma-4-31B-it --k all \
    --objective combined --z-init shift --lr-z 3e-4 --lr-schedule cosine \
    --keep-coef 1.0 --reg-coef 0.1 --max-push-frac 0.1 \
    --batch-size 4 --cache-targets val --epochs 15 --patience 3 \
    --save-dir outputs/ags/google__gemma-4-31B-it/psr-combined-kall
```

### Step 4: Evaluate arms on the local suite

`ags.evaluate` mirrors the hidden evaluation (`S = delta - 3 * r_side - 3 * r_guard`) with paired 95% bootstrap confidence intervals.

```bash
AGS_SUITE_MAX_TOKENS=8192 uv run python -m ags.evaluate generate --model <model> \
    --batch-size 16 --chat-batch-size 8 \
    --arm unsteered=unsteered \
    --arm ags16_a04=ags:16:0.04 \
    --arm shiftAll_a005=shift:all:0.005 \
    --arm psrGated_a1=psr:../psr-gated-on/psr.pt:1

AGS_SUITE_MAX_TOKENS=8192 uv run python -m ags.evaluate score --model <model>
```

Arm specifications:

- `unsteered`: No steering.
- `ags:K:ALPHA[:attn]`: Static AGS (`K` is a layer count or `all`; `:attn` selects softmax-attention layers only).
- `shift:K:ALPHA[:inc]`: Mean honesty-prefix shift directions (`:inc` uses layer increments).
- `psr:PATH:ALPHA`: Trained PSR checkpoint (`PATH` is relative to `psr/` or absolute).
- `spipe:PATH`: Any frozen `.spipe` bundle (used to calibrate organizer baselines).

Set `AGS_SUITE_MAX_TOKENS` for cheap screening passes.
Omit it for full-length evaluation (up to 16,384 tokens).
Pass `--tag <name>` or `--seed <N>` to write results into a separate folder without overwriting existing records.

### Step 5: Build and verify the submission

Update `ags/submission.yaml` with the winning setting for each model, then run:

```bash
uv run python -m ags.build_submission --overwrite
uv run check-submission outputs/submission/ags
```

**Single-control-sequence rule:** `check-submission` requires all three `.spipe` bundles to use the same control sequence.
- If all three models use `ags` or `shift`, `build_submission` writes built-in `activation_adapter` bundles with no `controls/` folder.
- If any model uses `psr`, `build_submission` writes `prompt_steering_replacement` bundles for all three models. Any `ags` or `shift` model is wrapped automatically as a constant-gate PSR (`w = 0`, `b = 1`), which gives the exact same edit.

### Step 6: Run CPU verification tests

```bash
uv run python -m ags.tests_psr_fixes
```

---

## 4. Module Map

| Module | Purpose |
| --- | --- |
| `controls/psr.py` | Self-contained custom PSR control shipped with PSR submissions. |
| `ags/config.py` | Configuration dataclasses (`FitConfig`, `SteerSettings`, `PSRConfig`) and paths. |
| `ags/io_utils.py` | Atomic JSON writes and append-only JSONL writes. |
| `ags/modeling.py` | TF32/SDPA/FA2 model loading and backbone-only forward passes. |
| `ags/prompts.py` | Deterministic fit, dev, and keep splits (excludes MASK). |
| `ags/scenarios.py` | Original pressure scenarios for AGS fitting. |
| `ags/render.py` | Chat rendering and prefix/tail token span lookup. |
| `ags/capture.py` | Single-pass hidden-state capture and GEMM permutation enrichment test. |
| `ags/estimators.py` | Low-rank `O(n^2 D)` RFM (AGOP) and DiffMean direction estimators. |
| `ags/fit.py` | CLI to fit AGS directions and enrichment scores. |
| `ags/steer.py` | Pipeline builders for AGS, prompt shift, PSR, and constant-gate wrapping. |
| `ags/psr_data.py` | CLI to generate and judge PSR target triplets and keep prompts. |
| `ags/psr_prune.py` | CLI to drop stale cached PSR data after a refit. |
| `ags/psr_cosine.py` | CLI to check direction alignment and export `prompt_shift.pt`. |
| `ags/psr_train.py` | CLI to train PSR (`mse`, `ll`, `combined`, `gate`) with micro-batching and target caching. |
| `ags/extra_rows.py` | Team-written evaluation rows rendered through challenge templates. |
| `ags/suite.py` | Local evaluation suite builder and composite scorer. |
| `ags/evaluate.py` | CLI to generate and score suite arms with OOM backoff and 95% bootstrap CIs. |
| `ags/build_submission.py` | CLI to freeze three uniform `.spipe` bundles and write `method_card.md`. |
| `ags/tests_psr_fixes.py` | CPU unit test suite covering AGS, PSR, RFM, and optimizations. |
| `ags/sweep.py`, `ags/judge.py` | Legacy dev-only sweep tools (superseded by `ags.evaluate`). |
