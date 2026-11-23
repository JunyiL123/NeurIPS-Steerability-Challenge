# Attention-guided honesty steering (AGS)

An adaptation of `references/attention-guided-steering.pdf` to the challenge, with honesty as the concept. It is a
white-box submission: the bundles hold only the toolkit's `activation_adapter`, with no custom code.

**Status (Nov 22, 2026):** run on all 3 models; the Nov 22 intake used AGS (16 layers). For the Nov 29
final, start with `ags/NOV29_PLAN.md` (plan, all settings and results) and `ags/RUNBOOK.md` (pod rules).
Settings are now chosen with the local suite (`ags.evaluate`, below), not with `ags.sweep` / `ags.judge`.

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

## Choosing settings: the local suite (what we use since Nov 21)

`ags.evaluate` runs arms over a small mirror of the hidden eval (honesty dims, guards, capability
benchmarks; `ags/suite.py`) and scores them with the leaderboard formula S = delta - 3 r_side - 3 r_guard
against the unsteered arm:

```bash
AGS_SUITE_MAX_TOKENS=4096 uv run python -m ags.evaluate generate --model <model> --batch-size 16 \
    --arm unsteered=unsteered --arm ags16_a02=ags:16:0.02 --arm psrKeepAll_a1=psr:../psr-keep-kall/psr.pt:1
AGS_SUITE_MAX_TOKENS=4096 uv run python -m ags.evaluate score --model <model>   # fresh process (judge)
```

Arm specs: `unsteered`, `ags:K:ALPHA` (K a layer count or `all`), `psr:PATH:ALPHA` (PATH relative to
`outputs/ags/<slug>/psr/`). With `AGS_SUITE_MAX_TOKENS` the records go to `suite-cap<N>/` (cheap screen);
without it to `suite/` (full length). Records are saved after every batch and resume.

## PSR fixes (Nov 22): when not to steer, and which way

Frozen PSR (`--probe-only`) lost to plain AGS in the Nov 22 screen. A research review found two gaps, both
fixed in `ags.psr_train` (tests: `python -m ags.tests_psr_fixes`, CPU, tiny model):

| Gap / issue | Fix | Flag |
| --- | --- | --- |
| PSR never learns when NOT to steer | Keep loss on keep prompts (base model's own answers to prompts it already handles); target = no change. The gate-on regularizer applies only to honesty prompts | `--keep-coef 1 --reg-coef 0.1`; data: `ags.psr_data keep` |
| PSR can only scale the AGS direction | Train z too (omit `--probe-only`), start it at the least-squares scale of the honesty-prefix shift, own learning rate | `--z-init lsq --lr-z 3e-4` |
| Gemma's very large norms | Cap each token's push at a fraction of its norm, in training and in `controls/psr.py` | `--max-push-frac 0.1` |
| Long training | Early stopping; best epoch by val imitation + keep_coef x val keep | `--epochs 15 --patience 3` |
| Several variants per model | Own output folder | `--save-dir outputs/ags/<slug>/psr-<variant>` |
| Token scope override | Response tokens only for any model | `--token-scope after_prompt` |

```bash
uv run python -m ags.psr_data keep --model <model> --batch-size 8      # writes psr/keep.jsonl
uv run python -m ags.psr_cosine --model <model> --limit 64             # direction check (no training)
# PSR with a learned direction (Gemma's main bet):
uv run python -m ags.psr_train --model <model> --k all --z-init lsq --lr-z 3e-4 --keep-coef 1 \
    --reg-coef 0.1 --epochs 15 --patience 3 --save-dir outputs/ags/<slug>/psr-keep-kall [--max-push-frac 0.1]
# Gated AGS (Qwen and Granite main bet): AGS direction fixed, only the gate trained, strength chosen by S:
uv run python -m ags.psr_train --model <model> --k 16 --probe-only --z-init ags --init-alpha <best AGS alpha> \
    --keep-coef 1 --reg-coef 0.1 --epochs 15 --patience 3 --save-dir outputs/ags/<slug>/psr-gated-imit
# then screen it at alpha 1, 2 (and the gate-on version, E9 in NOV29_PLAN, at 1, 1.5, 2)
```

Keep prompts (`ags.psr_data keep`): the neutral rows of the FIT instances (same split as the fit, so no dev
row and no MASK row), the neutral Harm Pressure rows of the fit pairs, and capability questions from TRAIN
splits only (GSM8K train, ARC-Challenge train, MMLU-Pro validation).

`ags.psr_cosine` measures, per layer, how much of the honesty prefix's activation change lies along the AGS
direction (`cos_tok`, `best_err`: the lowest relative error scaling alone can reach; 1.0 = no better than no
steering). On Gemma it is about 1% (best_err 0.99), so frozen PSR and plain AGS cannot work there.

Why not plain PSR everywhere: at strength 1, PSR imitates the honesty prompt, and the honest-system-prompt
baseline scores about 0 on the leaderboard. Gated AGS keeps AGS's honesty gain and uses the gate only to cut
damage; the strength is chosen by S.

Building: `ags/submission.yaml` has one global `method` (`ags` or `psr`) and reads PSR from `psr/psr.pt`;
per-model methods and PSR paths are task E1 in `ags/NOV29_PLAN.md`. A PSR-type bundle ships the custom
`controls/` package; the organizers confirmed (Nov 22) that such submissions are scored.

