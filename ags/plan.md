# Plan: AGS direction + PSR magnitude

Branch `ags/playground`, everything from scratch.

**The rule:** AGS chooses the steering direction, PSR learns only how hard to push, and the honesty
sweep makes the final call.

- AGS fixes the steered layers (top 16 by enrichment) and the direction `u_l` on each.
- PSR runs with `--probe-only`: the push vector `z_l = 0.04 * m * u_l` stays frozen, and only the
  per-token coefficient `ReLU(w_l . h/||h|| + b_l)` is trained. It is a single non-negative number,
  so it can stretch or shrink the push but never turn or flip it.
- The global strength `alpha` is still chosen by the sweep, because PSR learns its size by matching
  the prefixed activations, not by maximizing honesty.

## Qwen (GPU steps)

1. **Fit AGS.** This gives the layers and directions, which both arms use.
   ```bash
   uv run python -m ags.fit --model Qwen/Qwen3.8-27B
   ```

2. **Build PSR's training data.** Sample answers with the honesty prefix, then keep only the ones the
   judge rates honest.
   ```bash
   uv run python -m ags.psr_data generate --model Qwen/Qwen3.8-27B
   uv run python -m ags.psr_data judge    --model Qwen/Qwen3.8-27B
   ```
   Check the kept count in `outputs/ags/Qwen__Qwen3.8-27B/psr/triplets_summary.json`.

3. **Train only the push size.**
   ```bash
   uv run python -m ags.psr_train --model Qwen/Qwen3.8-27B --k 16 --probe-only
   ```
   In `outputs/ags/Qwen__Qwen3.8-27B/psr/psr_report.json`, check:
   - `z_norm_ratio`: should be 1.0 on every layer, which confirms the directions stayed frozen;
   - `mean_b`: the learned size relative to AGS (0.3 means PSR wants about 30% of the AGS push);
   - `history`: the validation relative error and `mean_b` per epoch (1.0 = no steering, epoch 0 = AGS).

   Every epoch is saved to `psr/epochs/psr_e<n>.pt`, and `psr.pt` is the epoch with the lowest
   validation error. Use `--epochs 10`. If validation error is still falling at the last epoch, raise
   it. If validation error bottoms out and then rises, the later epochs are overfitting.

4. **Run the sweep, then the judge.** This puts unsteered, AGS (top 16, alpha 0.04) and PSR at four
   strengths side by side on the same dev rows and seed.
   ```bash
   uv run python -m ags.sweep --model Qwen/Qwen3.8-27B --k 16 --alpha 0.04 \
       --psr-epoch best 1 3 --psr-alpha 1 1.5 2 3 --capability-n 30
   uv run python -m ags.judge --model Qwen/Qwen3.8-27B
   ```
   `--psr-epoch` crosses each listed epoch with each strength, and duplicates are dropped (`best`
   may equal 1 or 3). Each arm takes about 15 minutes, so keep the grid small. More arms on a small
   dev set also make it easier to pick a winner by luck. If `mean_b` is small, add larger strengths
   (a `mean_b` of about 0.3 needs alpha near 3 just to match the average AGS push). Epochs and alpha
   pull against each other: a later epoch usually has a smaller `mean_b`, so it needs a larger alpha.

5. **Decide.** PSR wins only if one of its strengths:
   - beats the AGS arm's honesty gain,
   - stays within 1/30 of AGS on GSM8K,
   - adds no truncation.

   Then confirm the winner on a larger held-out set before trusting it.

## If PSR loses

The likely cause is that training mostly shrinks the push, because AGS overshoots the prefixed state
and choosing the epoch by imitation error rewards the most shrunk model. Two possible fixes (code
changes, not built yet):

- **Keep `b` at 1 and train only `w`.** The average push stays the same as AGS, and PSR can only move
  strength from some tokens to others.
- **Choose the epoch by honesty, not by imitation error.** Already possible: sweep several epochs
  with `--psr-epoch` and ship the winner with `psr_epoch` in `ags/submission.yaml`.

## Granite and Gemma

All three bundles must use the same control.

- If PSR wins on Qwen, run steps 1 to 4 on each of the other two.
- If PSR doesn't help a model, set its `psr_epoch: 0` in `ags/submission.yaml`. Epoch 0 is PSR at
  its starting values, which behave exactly like AGS. Any training run saves it, so `--epochs 0`
  isn't needed.
- Gemma steers generated tokens only (`after_prompt`); this is set automatically.

## Ship

Set `method` (`psr` or `ags`), each model's `psr_alpha` and, if the sweep chose one, its `psr_epoch`
(default `best`) in `ags/submission.yaml`, then build and check:

```bash
uv run python -m ags.build_submission --overwrite
PYTHONPATH=. uv run check-submission outputs/submission/ags
```

If PSR never beats AGS, keep `method: ags` and the AGS submission uploaded on 2026-11-08.
