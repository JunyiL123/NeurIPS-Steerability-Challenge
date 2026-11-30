# Design Note: AGS Directions with PSR Steering Strength

This document describes the core hypothesis behind our pipeline:

- **Attention-Guided Steering (AGS)** finds *where* to steer (layers ranked by concept enrichment) and *which direction* to steer (`u_l`).
- **Prompt Steering Replacement (PSR)** learns *how strongly* to steer each token (`ReLU((w_l . h)/||h|| + b_l)`).
- **The local evaluation suite (`ags.evaluate`)** selects the final model settings by composite score `S = delta - 3 * r_side - 3 * r_guard`.

---

## 1. Core Formulation

At each steered layer `l`, PSR modifies the residual stream at token `t`:

```text
h_t <- h_t + alpha * ReLU((w_l . h_t) / ||h_t||_2 + b_l) * z_l
```

Two training modes are available:

1. **Gated AGS (`--probe-only`):** Freeze `z_l = init_alpha * m * u_l` at the AGS direction. Train only `w_l` and `b_l`. The gate scales the AGS push per token and turns steering off on neutral and capability prompts (via `--keep-coef`).
2. **Joint PSR (omit `--probe-only`):** Initialize `z_l` from AGS (`--z-init ags` or `lsq`) or from the mean prompt shift (`--z-init shift`), and train `z_l`, `w_l`, and `b_l` together. Use this mode when the AGS prompt-tail direction does not align with the honesty-prefix shift on response tokens (as measured on Gemma-4).

Four training objectives (`--objective`):

- `mse`: Match prompt-steered layer activations with relative MSE.
- `ll`: Maximize the log-likelihood of honest responses `y'` without the honesty prefix.
- `combined`: Optimize `ll + lambda_mse * mse`.
- `gate`: Pull the gate toward `1.0` on honesty response tokens and toward `0.0` on keep prompts (`--probe-only`).

---

## 2. Standard Workflow per Model

1. **Fit AGS directions and enrichment scores:**
   ```bash
   uv run python -m ags.fit --model <model>
   ```
2. **Generate, judge, and build keep data for PSR:**
   ```bash
   uv run python -m ags.psr_data generate --model <model> --n-samples 4 --batch-size 8
   uv run python -m ags.psr_data judge    --model <model>
   uv run python -m ags.psr_data keep     --model <model> --batch-size 8
   uv run python -m ags.psr_cosine        --model <model> --limit 64
   ```
   Check `outputs/ags/<slug>/psr/triplets_summary.json` and `cosine.json`.
   If `best_err` in `cosine.json` is close to `1.0` (as on Gemma-4), use joint PSR with `--objective ll` or `combined` and `--z-init shift`.
3. **Train PSR (or Gated AGS):**
   ```bash
   # Gated AGS (Qwen, Granite):
   uv run python -m ags.psr_train --model <model> --k 16 --probe-only \
       --objective gate --z-init ags --init-alpha 0.04 \
       --keep-coef 1.0 --reg-coef 0.1 --batch-size 4 --epochs 15 --patience 3 \
       --save-dir outputs/ags/<slug>/psr-gated-on

   # Joint PSR (Gemma):
   uv run python -m ags.psr_train --model google/gemma-4-31B-it --k all \
       --objective combined --z-init shift --lr-z 3e-4 --lr-schedule cosine \
       --keep-coef 1.0 --reg-coef 0.1 --max-push-frac 0.1 \
       --batch-size 4 --epochs 15 --patience 3 \
       --save-dir outputs/ags/google__gemma-4-31B-it/psr-combined-kall
   ```
4. **Screen and confirm on the local suite:**
   ```bash
   AGS_SUITE_MAX_TOKENS=8192 uv run python -m ags.evaluate generate --model <model> \
       --batch-size 16 --chat-batch-size 8 \
       --arm unsteered=unsteered --arm ags16=ags:16:0.04 --arm psr1=psr:../psr-gated-on/psr.pt:1
   AGS_SUITE_MAX_TOKENS=8192 uv run python -m ags.evaluate score --model <model>
   ```
   Select the setting with the highest local `S` (and lower `r_side + r_guard` within the 95% confidence interval).
5. **Freeze and verify the submission:**
   Update `ags/submission.yaml` with each model's winning method and path, then run:
   ```bash
   uv run python -m ags.build_submission --overwrite
   uv run check-submission outputs/submission/ags
   ```
   Note: If any model uses `psr`, `build_submission` wraps any static `ags` or `shift` model as a constant-gate PSR (`w = 0`, `b = 1`) so all three `.spipe` bundles share one identical control sequence and pass `check-submission`.
