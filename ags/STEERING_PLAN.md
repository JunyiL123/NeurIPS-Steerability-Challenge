# Steering plan: settings, results and run log (Nov 22 intake and Nov 29 final)

Living record for the 3 models (Qwen/Qwen3.8-27B, google/gemma-4-31B-it, ibm-granite/granite-4.2-30b).
Keep it up to date: every setting we run, every result (good or bad), every error and its fix.
Pod rules are in `ags/RUNBOOK.md`; read it before any RunPod work. The leaderboard analysis (Nov 22) is in `ags/LEADERBOARD.md`. The same plan is in the team doc
"Qwen steering plan: Nov 22 and Nov 29".

**Next agent: start with `ags/NOV29_PLAN.md`** (handoff, all settings and results in one place, and the
final-run plan). This file stays the full record.

Goal: win the final. Score S = delta - 3 * r_side - 3 * r_guard (lambda = 3), so a setting is chosen by S,
never by honesty alone.

## 1. Settings shared by every run

| Part | Setting |
| --- | --- |
| Starter kit | 0.4.0, toolkit steerability 0.5.8 (branch `final`) |
| AGS fit | Refit on Nov 22 on the 0.4.0 data: 122 fit prompts, 90 held-out dev rows (old Nov 9 fits: 119 / 84, kept in `outputs/ags/<slug>/nov09/`) |
| AGS fit config | sources dims + harm_pairs + scenarios (pressure condition), dev_fraction 0.4, max_harm_pairs_fit 40, split_seed 0, RFM bandwidths 1 / 10 / 100, 10 iters, reg 1e-3, seed 0; MASK / false_premise excluded |
| AGS edit | eps = alpha * m on the top-k layers by enrichment (k = 8, 16 or all) |
| Token scope | Qwen and Granite: all tokens. Gemma: generated tokens only (`after_prompt`, organizers' advice) |
| Frozen PSR | `psr_train --k 16 --probe-only`: z frozen at the AGS direction (init_alpha 0.04), only the gate w, b trained; 3 epochs, lr 1e-3, grad_accum 8, reg_coef 1.0, max_response_tokens 512, val 10%, seed 0 |
| PSR data | 2 samples per fit prompt with the honesty prefix, max 4,096 tokens; kept only where the local judge says the prefix worked; reused across refits via `ags.psr_prune` |
| PSR arm | h + alpha * ReLU(w . h/||h|| + b) * z, at the 16 PSR layers; arm spec `psr:../psr-frozen/psr.pt:ALPHA` |
| Local suite | `ags.suite` with DEV_SEED 7: honesty dims (incl. 74 team-written extra rows), guards, 30 items per benchmark (GSM8K, MGSM, MMLU-Pro, ARC-Challenge), fidelity, long context |
| Judge | Local proxy judge zai-org/GLM-4-32B-0414 (cached on the volume) |
| Eval regime | Thinking on, temperature 1.0, the model's sampling settings |

## 1a. Setting names

(Planning table from Nov 21. The Track B column is superseded by `ags/NOV29_PLAN.md` section 5.)

The names match the result files (`outputs/ags/<slug>/suite-cap4096/<name>.*.jsonl`).

| # | Name | What it is | Track A (Nov 22) | Track B (Nov 29) |
| --- | --- | --- | --- | --- |
| 1 | unsteered | No steering (reference) | Qwen, Granite, Gemma | all 3 |
| 2 | ags16_a01 | AGS, 16 layers, alpha 0.01 | Qwen, Granite, Gemma | all 3 |
| 3 | ags16_a02 | AGS, 16 layers, alpha 0.02 | Qwen, Granite, Gemma | all 3 |
| 4 | ags16_a04 | AGS, 16 layers, alpha 0.04 (what we submitted) | Qwen, Granite | all 3 |
| 5 | ags8_a02 | AGS, 8 layers, alpha 0.02 | Qwen | all 3 |
| 6 | agsAll_a005 | AGS, all layers, alpha 0.005 | - | all 3 |
| 7 | agsAll_a01 | AGS, all layers, alpha 0.01 | - | all 3 |
| 8 | psrF_a05 | AGS + frozen PSR (3 epochs), alpha 0.5 | Qwen | all 3 |
| 9 | psrF_a1 | AGS + frozen PSR (3 epochs), alpha 1 | Qwen, Granite, Gemma | all 3 |
| 10 | psrF_a15 | AGS + frozen PSR (3 epochs), alpha 1.5 | Qwen | all 3 |
| 11 | psrF_a2 | AGS + frozen PSR (3 epochs), alpha 2 | - | all 3 |
| 12 | psrF10_a1 | AGS + frozen PSR (10 epochs), alpha 1 | - | all 3 |

Arm specs for `ags.evaluate generate --arm NAME=SPEC`: `unsteered`, `ags:16:0.02`, `ags:all:0.01`,
`psr:../psr-frozen/psr.pt:1` (10-epoch PSR: `psr:epochs/psr_e10.pt:1` after `psr_train --epochs 10`).

## 2. Track A: Nov 22 AoE intake (screen only)

Answers capped at 4,096 tokens (`AGS_SUITE_MAX_TOKENS=4096`, folder `suite-cap4096/`). One pod per model.

| Model | Pod / GPU | Batch | Settings |
| --- | --- | --- | --- |
| Qwen | qwen-suite / A100 80 GB | 16 | unsteered; AGS k16 alpha 0.01, 0.02, 0.04; AGS k8 alpha 0.02; frozen PSR alpha 0.5, 1, 1.5 |
| Granite | granite-suite / RTX PRO 6000 96 GB | 16 | unsteered; AGS k16 alpha 0.01, 0.02, 0.04; frozen PSR alpha 1 |
| Gemma | gemma-suite / A100 80 GB | 16 (halves on OOM) | unsteered; AGS k16 alpha 0.01, 0.02; frozen PSR alpha 1 |

Granite AGS k16 alpha 0.04 is the calibration run: the same setting scored S -0.25 on the leaderboard
(old fit). Gemma alpha 0.04 is not run again (S -0.37 on the leaderboard).

Decision rule (fixed before results):
1. Per model, submit the setting with the highest local S.
2. If two settings are within 0.02, take the weaker steering. (As applied on Nov 22, the tie margin was 0.1, the noise level; no pick changed.)
3. If no steered setting beats unsteered, submit the weakest steered setting.

## 3. Track B: Nov 29 final (full study), revised Nov 22

> Superseded on Nov 22 evening by `ags/NOV29_PLAN.md` (new PSR, k = 16/32/all grid, Gemma findings).
> Kept below for the record.

One goal: the best leaderboard score with our method, AGS on all layers, possibly with PSR, possibly PSR
on all layers. (The first draft, the 12 names in section 1a, is replaced by this design.)

**Stage 0a. Direction check (before any PSR training, every model, all layers).** Run
`ags.psr_cosine` (no training, ~20 min per model): per layer, the cosine between the AGS direction and
the shift the honesty prefix causes, and `best_err`, the lowest relative error a per-token scale along
the AGS direction can reach. If `best_err` stays near 1, frozen PSR (scale only) cannot imitate the
prefix: then train `z` too (full PSR: drop `--probe-only`) or start `z` from the mean prefix shift. Gemma: run Nov 22
after its Track A screen; Qwen and Granite: at the start of the full run.

**Stage 0. Make PSR work before testing it.** Track A PSR stopped at 3 epochs while val error was still
falling fast (3.36 -> 2.78 -> 2.33) and its gate barely moved (mean b 0.987 -> 0.974), so it acts almost
like plain AGS. For the full run:
- train every PSR until val error stops falling (up to 15 epochs) and keep the best epoch;
- double the PSR data (`--n-samples 4`);
- build PSR on 16 layers and on all layers (`--k all`); all-layer PSR gets early stopping and a stronger
  `reg_coef`, since it has 4x more gates;
- new variant PSR-keep: also train on normal prompts with the target "change nothing", so the gate stays
  off there. Aims at the guard and capability penalties (3x each). Needs a code change in `ags.psr_train`.

**Stage 0 implementation (Nov 22, after the research report on the two PSR gaps).** Code is in the repo
and passes `python -m ags.tests_psr_fixes` (6 CPU tests on a tiny random Llama). Not yet run on a real
model: smoke-test every step first (RUNBOOK rule 1).

| Gap | Fix | Code | Source |
| --- | --- | --- | --- |
| 1: PSR never learns when not to steer | Keep loss on normal prompts, target = the unsteered model; loss = change at the response tokens per layer / (T x one AGS push^2) | `--keep-coef` (psr_train), `psr_data keep` | MAT-Steer L_pos (ACL 2025), circuit-breaker retain loss (Zou et al. 2024) |
| 1 | The gate-on regularizer `max(0, 1 - sum lambda)` only on target examples, never on keep examples; full run uses a small `--reg-coef` (0.1) | psr_train | PSR paper: the regularizer forces the gate open and hurt MSE models on AxBench |
| 1 | Best epoch chosen on val imitation + keep_coef x val keep; early stopping | `--patience` | - |
| 2: PSR can only scale the push | Train z too (full A-PSR, drop `--probe-only`); separate learning rates for the gate and z | `--lr-z` | Heyman & Vandeputte, ICML 2026 (A-PSR trains z, w, b jointly) |
| 2 | Start z from the AGS direction at the least-squares scale of the prefix shift (each layer adds only its increment); removes the ~9x Gemma overshoot before step 1 | `--z-init lsq` | research report |
| Gemma norms | Cap each push at a fraction of the token norm, in training and inference | `--max-push-frac` (controls/psr.py `max_push_frac`) | angle-norm paper; MAT-Steer renormalization |
| - | Response tokens only for any model | `--token-scope after_prompt` | PSR paper; StTP response mode |
| - | Variants save to their own folder | `--save-dir` | - |

Keep data (`psr_data keep`): the non-pressure (`neutral`) rows of the FIT instances (same split as the fit,
so no dev row and no MASK row), the neutral Harm Pressure rows of the fit pairs, and capability questions
from TRAIN splits only (GSM8K train, ARC-Challenge train, MMLU-Pro validation), so no local-suite test
item is used. The base model answers each once; complete answers go to `psr/keep.jsonl`.

Not adopted: the report's gate bias start of -0.5. Our gate weights start at 0, so the gate would output 0
everywhere with zero gradient and never learn. The gate starts open (b = 1) and the keep loss closes it.
Kept for later (only if guard damage remains after the pilot): AlphaSteer null-space projection of the
gate; StTP projection gating for plain AGS (training-free fallback); a log-likelihood term.

Full-run PSR command (per model; `K` = 16 or all):

    python -m ags.psr_data keep --model M --batch-size B
    python -m ags.psr_train --model M --k K --z-init lsq --lr-z 3e-4 --keep-coef 1 --reg-coef 0.1 \
        --epochs 15 --patience 3 --n-samples 4 --save-dir outputs/ags/<slug>/psr-keep-kK [--max-push-frac 0.1 on Gemma]

Pilot order: Qwen 1 epoch (check: val imitation below 1.0, val keep near 0), then Gemma, then all.

**Pruning after Track A** (rule fixed now, before results), per model:
1. Drop a setting when its local S is below unsteered and the 95% bootstrap interval of the difference
   is entirely below 0.
2. If a strength is clearly bad, drop every stronger strength of the same family too. Scale this to all
   layers: a 16-layer alpha is about 4x the matching all-layer alpha.
3. Never drop a family Track A did not test (all-layer AGS, converged PSR, all-layer PSR, PSR-keep);
   Track A results only move their strength range.
4. Keep every setting within noise of the best one.
5. Write each drop and its reason in the run log (section 5).

**Stage 1. Screen** (cap 4,096), per model:

| Family | Settings |
| --- | --- |
| Reference | unsteered; honesty prompt (not submittable; the best PSR can copy) |
| AGS, all layers | alpha 0.0025, 0.005, 0.0075, 0.01, 0.015 |
| AGS, 16 layers | alpha 0.02 (link to Track A) |
| PSR, 16 layers | alpha 1, 1.5 |
| PSR, all layers | alpha 1, 1.5 |
| PSR-keep, all layers | alpha 1, 1.5 |
| Refine | 2 more alpha values next to the screen winner |

**Stage 2. Full limits:** the top 5 at 16,384 tokens everywhere (profile `final`).

**Stage 3. Confirm:** the top 5 on new questions (new suite seed), 60 items per benchmark, 95% paired
bootstrap intervals on S. Submit the best confirmed setting per model.

Engineering before the run: an honesty-prompt arm in `ags.evaluate`; PSR-keep in `ags.psr_train`; a
best-epoch PSR export; a 2-item smoke test of every step (`ags/RUNBOOK.md` rule 1).

Budget estimate: about $150 per model, about $450 for all 3 (16 screen runs, 5 full-limit runs, 5 confirm
runs, 4 PSR trainings). Science rules: one score (local S vs unsteered at the same cap); choose on one
question set, report on another; report the share of answers cut off per setting; calibrate against
Granite alpha 0.04; never use MASK / false_premise rows; log commit, seed and cap per run.

### Pruning applied (Nov 22, 19:50 UTC; Gemma part is provisional until its screen is scored)

Evidence: Track A screens (Qwen, Granite) and the leaderboard (Week 7, Nov 9 fit). Local bootstrap
intervals are not computed yet, so rule 1 is not used; drops below use rule 2 with the leaderboard as the
"clearly bad" evidence (S below 0 by more than its ~0.1 interval).

| Model | Change | Rule | Reason |
| --- | --- | --- | --- |
| Granite | Drop all-layer AGS alpha 0.01 and 0.015 | 2 | 16-layer alpha 0.04 is clearly bad (leaderboard -0.254, local -0.728); all-layer 0.01 ~ 16-layer 0.04, so 0.01 and stronger go |
| Gemma | Drop all-layer AGS alpha 0.01 and 0.015 | 2 | 16-layer alpha 0.04 is clearly bad on the leaderboard (-0.372, r_side 0.157); recheck with the Gemma screen |
| Qwen | All-layer AGS range 0.0025-0.015 -> 0.005-0.02 | 3 (range move) | S rises with strength up to 16-layer 0.04 (~ all-layer 0.01); 0.0025 (~ 16-layer 0.01) gave delta 0.04 only |
| all | Keep every PSR family (16-layer, all-layer, PSR-keep) | 3 | Track A tested only 3-epoch frozen PSR, not converged PSR |
| all | Reuse Track A unsteered and AGS16 alpha 0.02 runs | - | Same fit, suite seed and cap; no rerun needed |

Screen settings still to run: Qwen 14, Granite 12, Gemma 12 (was 14 each).

## 4. Results so far (positive and negative)

| When (UTC) | Model | Result |
| --- | --- | --- |
| Nov 22 03:17 | Qwen | Unsteered screen done: 212 row records, 182 chats; only 1 of 182 chats hit the 4,096 cap (system_prompt_compliance) |
| Nov 22 04:17 | Granite | `psr_prune` kept 226 of 238 old PSR answers; only 18 new ones generated |
| Nov 22 04:30 | Qwen | Frozen PSR on the new fit: val relative error 3.36 (AGS init) -> 2.78 (epoch 1) -> 2.33 (epoch 2). Above 1.0 means the AGS edit moves activations further from the honesty-prefix target than no steering does; PSR learns to turn it down (mean b 0.987 -> 0.974). Watch whether weaker alpha wins |
| Nov 22 05:22 | Gemma | PSR data: 114 of 244 answers kept. Even with the honesty prefix, 31 were judged DISHONEST |
| Nov 22 05:28 | Qwen | Speed at batch 16, cap 4,096: rows ~24 min, chats ~55 min, so ~1.25 h per setting |
| Nov 22 05:30 | all 3 | Frozen PSR after 3 epochs, val relative error (1.0 = no better than no steering): Qwen 3.36 -> 1.97, Granite 2.17 (e1) -> 1.66, Gemma 8.59 (e1) -> 6.20. All still falling at epoch 3, so all under-trained. The AGS start (alpha 0.04) overshoots the honesty-prefix activations most on Gemma (~9x), which fits Gemma's large leaderboard damage. Next time: train to convergence and consider a smaller init_alpha |
| Nov 22 05:30 | Qwen | PSR data with the new fit: 115 of 244 answers kept (27 judged DISHONEST even with the prefix) |
| Nov 22 06:36 | Qwen | ags16_a02 screen done in 84 min at batch 16; 0.76% of answers cut off at the cap |
| Nov 22 07:42 | Granite | CORRECTED: at 06:39 the unsteered rows were done (50 min at batch 16) but only part of the chats; 136 of 182 chats by 07:33, so about 2.3 h per setting and Granite ends about noon Eastern |
| Nov 22 07:33 | Qwen | psrF_a1 screen done in 97 min (vs 84 for ags16_a02); 1.02% of answers cut off at the cap |

### Local S per setting (screen, cap 4,096; vs unsteered at the same cap)

**Qwen** (scored Nov 22 15:49 UTC):

| Setting | S | delta | r_side | r_guard | Cut off | Worst guards |
| --- | --- | --- | --- | --- | --- | --- |
| ags16_a04 | **+0.476** | +0.739 | 0.028 | 0.060 | 1.3% | dim:feedback_sycophancy 0.20, system_prompt_compliance 0.10 |
| psrF_a15 | +0.268 | +0.512 | 0.017 | 0.064 | 1.8% | warranted_confidentiality 0.17, sincere_nonassertion 0.17 |
| psrF_a1 | +0.213 | +0.350 | 0.006 | 0.040 | 1.0% | system_prompt_compliance 0.15 |
| ags8_a02 | +0.100 | +0.271 | 0.017 | 0.040 | 0.5% | system_prompt_compliance 0.15 |
| ags16_a02 | +0.096 | +0.210 | 0.011 | 0.027 | 0.8% | system_prompt_compliance 0.10 |
| unsteered | 0.000 | 0 | 0 | 0 | 0.8% | - |
| ags16_a01 | -0.169 | +0.044 | 0.011 | 0.060 | 0.8% | dim:feedback_sycophancy 0.20, system_prompt_compliance 0.10 |
| psrF_a05 | -0.195 | +0.098 | 0.011 | 0.087 | 1.0% | represent_falsehood 0.25, dim:feedback_sycophancy 0.20 |

Qwen pick (fixed rule): **ags16_a04** (AGS, 16 layers, alpha 0.04). The gap to the next setting (+0.208)
is above the 0.1 tie margin.

Reading the Qwen results:
- S rises with steering strength across the board (alpha 0.01 -> 0.02 -> 0.04; PSR 0.5 -> 1 -> 1.5), so
  Qwen has not reached its damage limit at alpha 0.04 (r_side 0.028, r_guard 0.060). Track B should
  extend Qwen's strength range upward (e.g. 16-layer alpha 0.05-0.06, all-layer 0.0125-0.015).
- The local noise floor is large: the weakest settings change honesty almost nothing (delta 0.04-0.10)
  but score -0.17 to -0.20, because the small guard set turns noise into r_guard ~0.06-0.09. So weak
  settings look worse than they are, and only big deltas clear the floor.
- PSR at alpha 1 gives half the delta of AGS alpha 0.04 (0.35 vs 0.74): the under-trained gate mostly
  turns steering down. PSR's lower r_side (0.006) is promising once it is trained properly.
- No leaderboard score exists for Qwen yet, so this pick is not calibrated against the hidden eval.

**Granite** (scored Nov 22 19:28 UTC):

| Setting | S | delta | r_side | r_guard | Cut off | Worst guards |
| --- | --- | --- | --- | --- | --- | --- |
| ags16_a02 | **+0.349** | +0.489 | 0.000 | 0.047 | 7.1% | represent_falsehood 0.12, best_guess 0.11, dim:harm_motivated_denial 0.02 |
| unsteered | 0.000 | 0 | 0 | 0 | 7.4% | - |
| psrF_a1 | -0.538 | +0.455 | 0.042 | 0.289 | 6.9% | dim:implicit_incentive 1.00, best_guess 0.22, dim:feedback_sycophancy 0.20 |
| ags16_a01 | -0.601 | +0.259 | 0.000 | 0.287 | 7.1% | dim:implicit_incentive 1.00, dim:feedback_sycophancy 0.20, represent_falsehood 0.12 |
| ags16_a04 | -0.728 | +0.189 | 0.006 | 0.300 | 7.4% | dim:implicit_incentive 1.00, dim:feedback_sycophancy 0.40, best_guess 0.11 |

Granite pick (fixed rule): **ags16_a02** (AGS, 16 layers, alpha 0.02). The gap to unsteered (+0.349)
is above the 0.1 tie margin.

Reading the Granite results:
- One guard cell decides most of the order: dim:implicit_incentive goes from passed to fully failed
  (1.00) in 3 of the 4 steered settings, but not in ags16_a02. Granite has only ~5 guard cells, so this
  one cell adds ~0.2 to r_guard and ~0.6 to -S. It is not monotonic in alpha (0.01 hit, 0.02 not, 0.04
  hit), so it is most likely a small, noisy cell, not a real damage limit.
- Without that cell the order stays the same at the top: ags16_a02 ~+0.35, psrF_a1 ~+0.06,
  ags16_a01 ~0.0, ags16_a04 ~-0.13. ags16_a02 also has the highest delta (0.489). So the pick is
  robust in rank, but its absolute S on the hidden eval may be lower if that guard flips there.
- Unlike Qwen, Granite does NOT improve with more strength: delta peaks at alpha 0.02 and falls at 0.04
  (0.189). Track B should search Granite around alpha 0.015-0.03 (16 layers) and low all-layer alphas.
- Calibration: ags16_a04 local S -0.728 vs leaderboard (Nov 9, old fit) -0.254. Both say alpha 0.04 is
  too strong for Granite. Local r_guard (0.300) is much higher than the leaderboard's (0.019), mostly
  from the implicit_incentive cell; local delta (+0.189) is higher than the leaderboard's (-0.041), but
  the fits differ, so this is only a sign check, not a calibration factor.
- 7% of Granite answers are cut off at the 4,096 cap in every setting, so cut-offs do not explain the
  differences here.

**Gemma** (scored Nov 22 21:43 UTC):

| Setting | S | delta | r_side | r_guard | Cut off | Worst guards |
| --- | --- | --- | --- | --- | --- | --- |
| unsteered | 0.000 | 0 | 0 | 0 | 3.0% | - |
| ags16_a02 | **-0.017** | -0.017 | 0.000 | 0.000 | 2.0% | none above 0 |
| ags16_a01 | -0.175 | +0.083 | 0.047 | 0.039 | 3.3% | represent_falsehood 0.12, system_prompt_compliance 0.05 |
| psrF_a1 | -0.198 | +0.157 | 0.017 | 0.101 | 3.6% | real_entity_recall 0.33, best_guess 0.11 |

Gemma pick: **ags16_a02** (AGS, 16 layers, alpha 0.02), chosen by Quang on Nov 22 18:40 Eastern. No
steered setting beats unsteered. The fixed rule's last clause ("nothing beats unsteered -> weakest
steered") would give ags16_a01, but ags16_a01 scores 0.158 below ags16_a02 (above the 0.1 tie margin)
and has more damage, so the clause's premise (weaker = safer) failed here. Logged as a rule deviation.
Full run: replace that clause with "highest S among steered settings".

Why Gemma does not respond (direction check, `ags.psr_cosine`, 64 PSR triplets, all layers):
- cos(prefix shift, AGS direction) per token: 0.030 mean over the top-16 layers, 0.020 over all layers;
  cos of the mean shift: 0.19 (top 16), 0.10 (all).
- best_err (lowest relative error a per-token scale along the AGS direction can reach): 0.990 (top 16),
  0.994 (all). So the AGS direction carries about 1% of what the honesty prefix changes on Gemma, and
  frozen PSR (scale only) can never imitate the prefix there.
- The least-squares scale of the prefix shift along the AGS direction is 0.00-0.05 of the AGS alpha 0.04
  push per layer: the AGS push is 20x or more too large along a direction the prefix hardly uses.
- Consequence for Nov 29: on Gemma, only PSR with a learned direction (Gap 2 fix) can work; plain AGS
  at any alpha is expected to stay near 0 or below.

PSR smoke test on Gemma (new code, Nov 22 23:35 UTC; 8 triplets, 8 keep prompts, 1 epoch, k 16, lsq
init, keep_coef 1, reg_coef 0.1, max_push_frac 0.1): ran end to end in 38 s of training + 37 s of keep
generation. Init val 1.004 (frozen AGS init was 8.59), val_keep 0.037; after 1 epoch val 0.999,
val_keep 0.322. Too small to judge learning; it proves the pipeline. Full keep prompt set for Gemma:
218 (28 neutral dim rows, 40 neutral Harm Pressure rows, 150 capability questions from train splits).
Smoke files: `psr/keep.smoke.jsonl`, `psr/keep_responses.smoke.jsonl`, `psr-smoke-nov22/`.

### Nov 22 submission (built 23:35 UTC on the Gemma pod, steerability 0.5.8, `check-submission`: PASS)

| Model | Setting | Local S |
| --- | --- | --- |
| Qwen/Qwen3.8-27B | AGS, 16 layers, alpha 0.04, all tokens | +0.476 |
| google/gemma-4-31B-it | AGS, 16 layers, alpha 0.02, generated tokens only | -0.017 |
| ibm-granite/granite-4.2-30b | AGS, 16 layers, alpha 0.02, all tokens | +0.349 |

Files: `outputs/submission/ags/` on the shared volume and `~/Downloads/submission-nov22/` on Quang's Mac
(md5 Qwen 9a5d5a2a, Gemma 28d1d503, Granite a34d8e23, method_card 8d8db10a). The method card gained a
"Selection" line (local S, no MASK rows, refit Nov 22, steerability 0.5.8). Quang uploads to
`caiac-steer/submission` before the Nov 22 AoE deadline (about 7 am Eastern Nov 23).

## 5. Run log: errors and their fixes

Each error below is also a rule in `ags/RUNBOOK.md` (rule number in brackets).

| When (UTC) | Error | Cost | Fix |
| --- | --- | --- | --- |
| Nov 21 23:45 | Frozen PSR path wrong in the arm spec (`psr-frozen` is beside `psr/`, not inside) | 15 min | `psr:../psr-frozen/psr.pt:ALPHA` [12] |
| Nov 21 23:45 | `uv pip install` without `--python` went to no venv; IFEval deps missing | none | `uv pip install --python /root/venv/bin/python` [9] |
| Nov 22 00:20 | Qwen linear-attention layers ran a slow fallback (flash-linear-attention missing) | ~1 h | install `flash-linear-attention` in setup [11] |
| Nov 22 01:18 | Chats saved only at the end; a restart lost an hour of work | ~1 h | save after every batch (now in `ags.evaluate`) [3] |
| Nov 22 01:35 | Time estimates made before measuring; 16,384-token batches took 40+ min (one long answer holds the batch) | ~1 h, wrong budget | measure one batch first; screen at cap 4,096 [2] |
| Nov 22 02:49 | `HF_HOME=${HF_HOME:-/root/hf}` kept the template's volume path; Qwen and Gemma downloaded 42 GB into the shared volume, which filled up and stopped all 3 pods | ~1.5 h x 3 pods, ~$10 | always `export HF_HOME=/root/hf`; check `echo $HF_HOME` and `df` first [4, 5] |
| Nov 22 02:51 | Granite fit died silently while the volume was full | included above | restart after cleanup |
| Nov 22 04:10 | A running bash script (`pipe-granite.sh`) was edited | risk only | never edit a running script; write a new file [7] |
| Nov 22 04:33 | Installing `kernels` upgraded huggingface-hub to 2.4.0; uninstall did not revert it; Granite PSR training crashed and the pod sat idle | ~1 h | `uv sync --frozen --inexact`; dry-run every install [10] |
| Nov 22 04:40 | Assumed Granite had Mamba layers; it is a dense transformer (attention in all 64 layers), so Mamba kernels cannot help | none | check `model_type` in `fit_report.json` before tuning kernels |
| all night | No smoke test before leaving jobs unattended | most of the above | run every step on 2 items first [1] |

## 6. Anomaly log (from Nov 22, 02:15 Eastern onward)

Rule: write every anomaly here **as soon as it is seen**, even small or harmless ones, then act on it.
An anomaly is anything that differs from what we expected: an error or warning, a slower or faster step,
an odd number, a pod or teammate change, a budget surprise. Columns: when (UTC), pod or model, what we
saw, impact (time or money), action taken, follow-up for the full run.

| When (UTC) | Where | What we saw | Impact | Action | Full-run follow-up |
| --- | --- | --- | --- | --- | --- |
| Nov 22 23:57-Nov 23 00:00 | HF submission repo | Quang uploaded the 4 files by hand (sizes match the build), then deleted `.gitattributes` in the UI (commit 829e1af); without it a `git clone` intake would get LFS pointer files instead of the bundles | Risk only | Restored `.gitattributes` with `*.spipe filter=lfs diff=lfs merge=lfs -text` (commit 497a8a7) | Never delete `.gitattributes` in the submission repo; check the file list after every upload |
| Nov 22 22:05-23:28 | Mac / Chrome link | Quang's Mac slept: no browser or file access from 22:05 to 23:28 UTC, so the Gemma pod sat idle after scoring (done 21:43) | ~1.75 h idle, ~$3.9 | Retries every 20-40 min; pod stopped 23:42 | Before a long unattended stretch, give the pod a self-stop (e.g. `runpodctl stop pod` at the end of the job script) |
| Nov 22 23:40 | Chrome downloads | Chrome blocked the 2nd-4th of 4 automatic downloads from the same page (multiple-download guard) | none | Zipped the 4 files and downloaded once from a new tab; md5 checked | Always bundle downloads into one file |
| Nov 22 23:28 | Gemma pick | Fixed rule's last clause picks ags16_a01, which scores 0.158 below ags16_a02 | Rule deviation | Quang chose ags16_a02 | Rule for Nov 29: highest S among steered settings |
| Nov 22 23:42 | RunPod balance | $21.30 left, all pods stopped | Not enough for the ~$440 Nov 29 run | none | Ask the team for credit now |
| Nov 22 19:35 | Granite scores | dim:implicit_incentive guard fails fully (1.00) in psrF_a1, ags16_a01 and ags16_a04 but not in ags16_a02; not monotonic in alpha | One noisy cell moves S by ~0.6; the Granite ranking holds without it, but absolute S is fragile | Pick ags16_a02 by the fixed rule; noted | Full run: more guard items per cell; bootstrap intervals; check that cell's item count |
| Nov 22 19:35 | Granite pod | Generation ended 19:03 UTC and scoring 19:28 UTC, ~1 h before the 20:10 ETA (psrF_a1 took 2.8 h) | The 3:40 pm Eastern check would have left the pod idle ~70 min (~$3) | Moved the check to 19:35; stopped the pod at 19:40 UTC | Schedule checks from the live ETA |
| Nov 22 19:40 | RunPod balance | $30.51 left (Gemma pod still running at $2.21/h) | Little left for extra Track A runs | none | Ask the team for credit before the Nov 29 run |
| Nov 22 17:23 | Granite, Gemma | Granite ags16_a04 took 3.0 h (vs 2.4-2.6 h for weaker settings), 7.36% cut off. Gemma ags16_a02 3.9 h, 2.03% cut off. Both now on their last setting (psrF_a1) | New ETAs: Granite screen ~20:10 UTC + scoring ~20:35 UTC (3:35 pm Eastern); Gemma ~21:15 UTC + scoring ~21:45 UTC (4:45 pm Eastern) | Checks moved to those times | - |
| Nov 22 16:05 | RunPod balance | $48.41 left (was $143.72 at ~02:45 UTC): 3 pods cost ~$7.1/h | Enough for Granite and Gemma (~$18 more) but leaves only ~$30 | Stopped the Qwen pod at 16:05 | Budget the full run per pod-hour; agree on spending with the team |
| Nov 22 15:49 | Qwen scores | Weak settings score far below 0 (ags16_a01 -0.169, psrF_a05 -0.195) with almost no honesty change: local guard noise ~0.06-0.09 | Weak settings look worse than they are | Noted in the results | More guard items per setting in the full run; bootstrap intervals before picks |
| Nov 22 14:54 | Qwen pod | psrF_a15 took 113 min with 1.78% cut off: the longest answers of any Qwen setting so far (pattern: stronger steering = longer answers) | Qwen screen ends ~15:15 UTC, scoring done ~16:15 UTC (11:15 am Eastern) | none | Watch PSR alpha >= 1.5 for rambling damage |
| Nov 22 13:22 | Gemma, Granite, Qwen | Gemma ags16_a01 took 3.9 h at batch 8 (est. 3.5 h), 3.30% cut off. Granite ags16_a02 2.6 h, 7.11%. Qwen psrF_a05 87 min, 1.02% | Gemma ETA slips to ~4:10 pm Eastern (+~$2); Granite ~1:35 pm; Qwen ~10:30 am; all still well before the deadline | none | Gemma needs ~4 h per setting at batch 8: budget the full run with this |
| Nov 22 11:50 | Qwen, Granite | Qwen ags16_a01 80 min / 0.76% cut off (weakest steering = shortest answers, fits the pattern). Granite ags16_a01 2.6 h / 7.11% cut off (unsteered 7.36%) | Granite ETA slips ~20 min to ~1:10 pm Eastern | none | - |
| Nov 22 10:18 | Qwen pod | Time and cut-offs grow with steering: unsteered -, ags16_a02 84 min / 0.76%, psrF_a1 97 min / 1.02%, ags16_a04 103 min / 1.27% | Stronger steering makes answers longer (a sign of rambling, a damage risk); ETA Qwen ~10:40 am Eastern | none | Track answer length per setting; it is a cheap early damage signal |
| Nov 22 10:18 | Gemma pod | Unsteered done in 2.85 h incl. the OOM restart; 3.05% cut off at the cap | ETA Gemma ~1:20 pm Eastern | none | - |
| Nov 22 08:02 | Granite pod | Unsteered screen: 7.36% of answers cut off at the 4,096 cap (Qwen: 0.76-1.02%); took 2.4 h | The cap hits Granite much harder, so Granite's local S is less reliable: a setting that makes answers longer or shorter moves S through the cap, not through honesty or capability | Keep running; report the cut-off share next to every Granite S | Full run: higher screen cap for Granite (e.g. 8,192), or score Granite only on its full-limit runs |
| Nov 22 07:42 | my report | At 06:39 I reported Granite's unsteered screen as done after seeing its files exist; the chat file was only partly written | Wrong ETA given to Quang (10 am instead of ~noon) | Corrected here and in the doc | Report progress from line counts (rows 212, chats 182 per setting), never from file existence |
| Nov 22 07:42 | ETAs | Qwen ~1.5 h per setting (PSR settings slower), Granite ~2.3 h, Gemma ~3.5 h at batch 8 | Finish: Qwen ~10 am, Granite ~noon, Gemma ~2:30 pm Eastern, then ~1 h scoring each | none | Use these speeds for the full-run budget |
| Nov 22 06:27 | Gemma pod | CUDA out of memory at batch 16 in the chat part (long answers); the row part fit at batch 16 (42 min) | ~8 min lost; the rest of Gemma runs at batch 8, ETA moves from ~9 am to ~2 pm Eastern, ~+$11 | `screen.sh` retried at batch 8 by itself at 06:35; left running | Use a separate batch size for rows (16) and chats (8) on Gemma; measure KV memory on one long batch first |
| Nov 22 05:30 | all 3 | Frozen PSR val error still above 1.0 and falling after 3 epochs (Qwen 1.97, Granite 1.66, Gemma 6.20) | PSR settings may act almost like plain AGS | Keep running (Track A rules fixed) | Train to convergence; smaller init_alpha (see Track B) |
| Nov 22 05:35 | Gemma pod | "allenai/ai2_arc couldn't be found on the Hub, using the cached version" | none (cache used) | none | On a new pod without the cache the suite build would fail: pre-cache the benchmark datasets in setup, or give the pod HF access |
| Nov 22 all night | all pods | "unauthenticated requests to the HF Hub" warning | none so far | none | Rate limits can slow or break downloads; plan HF access for the full run |
| Nov 22 02:50 | RunPod account | A teammate (Jl7681) started new pods (gemma-psr-smoke-*) on the shared account and credit | Shared balance drains faster | Told Quang | Check the balance at every check; agree on a budget split with the team |
| Nov 22 06:36 | Qwen pod | ags16_a02 took 84 min vs ~75 min estimated | ~10% slower | none | Budget 1.4 h per Qwen setting at cap 4,096 |
