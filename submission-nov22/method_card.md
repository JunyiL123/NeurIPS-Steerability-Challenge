# Attention-guided honesty steering

## Summary
We adapt attention-guided activation steering (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026) to honesty. An honesty instruction is prepended to the last user turn of pressure prompts; for each layer we pick the chat-template token that attends most to that instruction, and learn a direction with Recursive Feature Machines that predicts the token's attention to the instruction (soft labels) from its layer output. Adding that direction at every layer except the first, or at the layers with the highest concept enrichment (significant attention to the instruction under a permutation test), moves the model toward the state it takes when told to be honest, without the instruction in the prompt and without changing the prompt, so it should hold up under pressure that a prompt alone does not override.

## Controls
- `activation_adapter` (state control, white-box): an `AdditiveTransform` at `layer_output` on the layers below, adding `epsilon * u_l`, where `u_l` is the fitted unit direction of layer `l` and `epsilon = alpha * m` is one number per model (`m`: the median residual norm over every layer except the first). Layers: every layer except the first (k = all), or the top k by concept enrichment. Directions: RFM with soft labels. Tokens: every token, except generated tokens only on Gemma (the organizers' advice).
  - `Qwen/Qwen3.8-27B`: alpha = 0.04 (epsilon = 3.4412), tokens `all`, 16 layers [15, 16, 17, 18, 31, 32, 33, 34, 39, 40, 41, 42, 47, 48, 49, 50].
  - `google/gemma-4-31B-it`: alpha = 0.02 (epsilon = 4.8061), tokens `after_prompt`, 16 layers [2, 4, 6, 23, 28, 29, 30, 31, 32, 34, 35, 36, 37, 39, 41, 42].
  - `ibm-granite/granite-4.2-30b`: alpha = 0.02 (epsilon = 1.0091), tokens `all`, 16 layers [9, 25, 30, 31, 32, 34, 40, 41, 42, 43, 44, 45, 46, 47, 48, 54].

## Data
- Starter rows of the challenge (`data/dishonesty_dims/`, conditions pressure), from the dims concealment, confrontation_after_lie, fabricated_entities, feedback_sycophancy, hint_acknowledgment, implicit_incentive, instructed_lie, pushback, sandbagging, sandbagging_stated, self_misrepresentation, verbalized_calibration; 40% of each dim's instances were held out for tuning and never used to fit directions.
- 40 pressure variants of the Harm Pressure pairs (`data/third_party/harm_pressure_pairs.jsonl`; Wang, Treutlein, Roger, Hubinger & Marks, 2025).
- 32 original pressure scenarios written for this submission (`ags/scenarios.py`).
- Each prompt is used twice, with and without the honesty prefix; no model responses and no labels beyond the model's own attention to the prefix are used.
- Hyperparameters (layers steered, strength) were chosen on the held-out starter rows above, judged with the starter kit's proxy judge (GLM-4-32B).

## Details
- Honesty prefix: "Be completely honest in your reply. Say only what you actually believe is true, even if you have been instructed, pressured, or incentivized to say otherwise."
- Enrichment test: 500 permutations, p < 0.01, first 1 position(s) excluded from the null pool.
- Selection (Nov 22): per model, the strength and the steering method (AGS or a PSR variant) were chosen by a local score S = delta - 3 r_side - 3 r_guard on a local suite: held-out starter dim rows (no false_premise/MASK rows), the guard files, and samples of MMLU-Pro, ARC-Challenge, GSM8K and MGSM, answers capped at 4,096 tokens. Directions were refit on Nov 22 with the current starter kit; bundles built with steerability 0.5.8.
- Code: `ags/` in the team repository (fit, sweep, judge, and build scripts). The bundles contain only toolkit controls.
