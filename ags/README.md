# Attention-guided honesty steering (AGS)

An adaptation of `references/attention-guided-steering.pdf` to the challenge, with honesty as the concept. It is a
white-box submission: the bundles hold only the toolkit's `activation_adapter`, with no custom code.

**Status: untested template.** It compiles but has never been run.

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

When picking k and alpha, take the highest `proxy_delta` whose `truncation_increase` and `gsm8k_regression` are
about 0.

## Rule

Never use `false_premise` (MASK) for fitting or tuning. `ags/prompts.py` already excludes it.

## PSR on top of AGS

Prompt Steering Replacement (`references/prompt-steering-replacement.pdf`; Heyman & Vandeputte, ICML 2026) trained
from the AGS fit. On the top-k AGS layers the edit becomes `h + alpha * ReLU(w_l . h/||h|| + b_l) * z_l`: a
token-specific coefficient read from the activation itself. It starts as the AGS edit (`z_l = epsilon * u_l`,
`w_l = 0`, `b_l = 1`) and is trained so that, without the honesty prefix, the layer outputs match those the model
has with the prefix in the prompt, on responses the judge rates honest (A-PSR, relative-MSE objective). It ships
as the custom control `controls/psr.py` (white-box, Hugging Face backend; it freezes without loading the model).

After `ags.fit` for a model (80 GB GPU for every step except the judge, which needs its own process):

```bash
uv run python -m ags.psr_data generate --model <model>      # add --limit 6 for a smoke test
uv run python -m ags.psr_data judge    --model <model>      # GLM-4-32B in process, or JUDGE_BACKEND=openai
uv run python -m ags.psr_train --model <model> --k 16       # add --limit 8 --epochs 1 for a smoke test
uv run python -m ags.sweep --model <model> --k --psr-alpha 0.5 1 1.5 2 --capability-n 30
uv run python -m ags.judge --model <model>
# set `method: psr` and each model's psr_alpha in ags/submission.yaml
uv run python -m ags.build_submission --overwrite
uv run check-submission outputs/submission/ags
```

`psr_train` prints the validation relative error per epoch: 1.0 is no steering, epoch 0 is the AGS edit, and the
best epoch is saved. `outputs/ags/<slug>/psr/triplets_summary.json` shows how many responses the judge kept.
`--probe-only` freezes `z_l` at the AGS directions and trains only the coefficient.
Every epoch is also saved to `psr/epochs/psr_e<n>.pt` (`psr_e0.pt` is the AGS edit). `ags.sweep --psr-epoch best 1 3`
runs those epochs, each at every `--psr-alpha`. Arms are named by mode and epoch, such as
`psr-probe-e3-top16-a1.5-all`. A model's `psr_epoch` in `ags/submission.yaml` chooses the epoch to ship
(default `best`).
