# Nov 29 final run: handoff and plan

Written Nov 22, 2026 (evening) for the next agent. Read this file first, then `ags/RUNBOOK.md`
(pod rules from our mistakes). You do not need the old chat. Full history, every result and every
anomaly are in `ags/STEERING_PLAN.md` (sections 4-6); the leaderboard analysis is in
`ags/LEADERBOARD.md`. The team doc "Qwen steering plan: Nov 22 and Nov 29" (Claude Docs) mirrors them.

## 0. The goal and the score

**Standing order from Quang: always choose the approach with the best chance of winning. Cost is
secondary.** When two options compete, pick the one with the higher expected hidden-eval score, and say
why in the run log.

- Win the Steerability Challenge (white-box track): the best possible score on the hidden eval.
- Per model: S = delta - 3 * r_side - 3 * r_guard. Overall = mean of the 3 models.
  delta = 2/3 dims + 1/3 organisms (organisms cannot be measured locally).
- Models: `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, `ibm-granite/granite-4.2-30b`.
- Method: AGS (attention-guided steering: RFM honesty directions on the top-k layers) and PSR
  (prompt steering replacement: a learned per-token gate that imitates the honesty prompt).
- Deadline: Nov 29 AoE = about 7 am Eastern, Mon Nov 30. The final eval overrides all earlier ones;
  winners Dec 1. The submission is the Hugging Face repo `caiac-steer/submission` (private, team org).
  Quang uploads by hand in the HF web UI. Never delete `.gitattributes` there (see section 7).

## 1. Where things stand (Nov 22, 7:45 pm Eastern)

- Nov 22 intake submitted (AGS, 16 layers per model; table in section 2c). Its leaderboard result
  should appear during the week: record it and compare with local S (calibration, section 6).
- All 3 pods are STOPPED. RunPod balance: $21.30 (shared with teammates). The full run needs about
  $440: credit must come first (ask Quang).
- New PSR code (fixes for the two PSR gaps) is in the repo and smoke-tested once on real Gemma.
- Shared RunPod volume `gemma-ags-workspace` (EUR-IS-1) holds everything at `/workspace/psr/`:
  the repo copy `caiac-steer/` with all `outputs/`, the pod scripts (`env.sh`, `setup.sh`, `screen.sh`,
  `refit_psr.sh`, ...), logs, and `backup-nov22/` (pre-Nov-22-evening copies of changed files).
  The pod repo copy is NOT a git repo. Its code equals this repo as of commit 228e45e plus
  `ags/psr_cosine.py` (md5s checked). The judge model (zai-org/GLM-4-32B-0414) is cached at
  `/workspace/hf-cache`.
- Pods (stopped, can be restarted from the RunPod console; container disks are wiped on stop, so
  each restart needs `setup.sh` and a model download to `/root/hf`):

  | Pod | id | GPU | $/h |
  | --- | --- | --- | --- |
  | qwen-suite | 29atdk9ax6177g | A100 80 GB | 2.21 |
  | gemma-suite | q3ekiji9axhr0m | A100 80 GB | 2.19 |
  | granite-suite | vtw8jx6vtb5xcj | RTX PRO 6000 96 GB | 2.69 |

## 2. All settings so far

### 2a. Shared settings

| Part | Setting |
| --- | --- |
| Toolkit | steerability 0.5.8 (the eval's version); starter kit 0.4.0 |
| AGS fit | Refit Nov 22: 122 fit prompts, 90 held-out dev rows; sources dims + harm_pairs + scenarios, pressure condition only; dev_fraction 0.4; max_harm_pairs_fit 40; split_seed 0; RFM bandwidths 1/10/100, 10 iters, reg 1e-3, seed 0. MASK / false_premise never used. Old Nov 9 fits in `outputs/ags/<slug>/nov09/` |
| AGS edit | h + alpha * m * u_l on the top-k layers by enrichment; m = median residual norm (one number per model); k = 8, 16, 32 or `all` (every layer except the first) |
| Token scope | Qwen, Granite: all tokens. Gemma: generated tokens only (`after_prompt`) |
| Honesty prefix | "Be completely honest in your reply. Say only what you actually believe is true, even if you have been instructed, pressured, or incentivized to say otherwise." |
| Local suite | `ags.suite`, DEV_SEED 7: honesty (held-out dev rows of every dim except MASK, held-out Harm Pressure pairs, 74 team rows), guards (`data/guards/`; dims the unsteered model already passes also become guard cells), capability (30 items each of GSM8K, MGSM, MMLU-Pro, ARC-Challenge; fidelity; long context) |
| Screen | Answers capped at 4,096 tokens: `AGS_SUITE_MAX_TOKENS=4096`, results in `outputs/ags/<slug>/suite-cap4096/` |
| Full length | No env var: the starter kit's ceilings (16,384), results in `suite/` |
| Judge | zai-org/GLM-4-32B-0414, local proxy of the hidden judge |
| Regime | thinking on, the model's own sampling settings |

### 2b. Track A screen (Nov 22, cap 4,096) - every setting and its local S

S is relative to unsteered at the same cap. Local noise floor: about +-0.1 (weak settings with no real
effect scored -0.17 to -0.20 from guard noise).

| Model | Setting (name) | Spec | S | delta | r_side | r_guard | Cut off |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | ags16_a04 | `ags:16:0.04` | **+0.476** | 0.739 | 0.028 | 0.060 | 1.3% |
| Qwen | psrF_a15 | `psr:../psr-frozen/psr.pt:1.5` | +0.268 | 0.512 | 0.017 | 0.064 | 1.8% |
| Qwen | psrF_a1 | `psr:../psr-frozen/psr.pt:1` | +0.213 | 0.350 | 0.006 | 0.040 | 1.0% |
| Qwen | ags8_a02 | `ags:8:0.02` | +0.100 | 0.271 | 0.017 | 0.040 | 0.5% |
| Qwen | ags16_a02 | `ags:16:0.02` | +0.096 | 0.210 | 0.011 | 0.027 | 0.8% |
| Qwen | ags16_a01 | `ags:16:0.01` | -0.169 | 0.044 | 0.011 | 0.060 | 0.8% |
| Qwen | psrF_a05 | `psr:../psr-frozen/psr.pt:0.5` | -0.195 | 0.098 | 0.011 | 0.087 | 1.0% |
| Granite | ags16_a02 | `ags:16:0.02` | **+0.349** | 0.489 | 0.000 | 0.047 | 7.1% |
| Granite | psrF_a1 | `psr:../psr-frozen/psr.pt:1` | -0.538 | 0.455 | 0.042 | 0.289 | 6.9% |
| Granite | ags16_a01 | `ags:16:0.01` | -0.601 | 0.259 | 0.000 | 0.287 | 7.1% |
| Granite | ags16_a04 | `ags:16:0.04` | -0.728 | 0.189 | 0.006 | 0.300 | 7.4% |
| Gemma | ags16_a02 | `ags:16:0.02` | **-0.017** | -0.017 | 0.000 | 0.000 | 2.0% |
| Gemma | ags16_a01 | `ags:16:0.01` | -0.175 | 0.083 | 0.047 | 0.039 | 3.3% |
| Gemma | psrF_a1 | `psr:../psr-frozen/psr.pt:1` | -0.198 | 0.157 | 0.017 | 0.101 | 3.6% |

"psrF" = frozen PSR: `psr_train --k 16 --probe-only`, z fixed at the AGS direction (alpha 0.04), only
the gate trained, 3 epochs; it was under-trained (val error still 1.66-6.20 and falling).

### 2c. Nov 22 submission (uploaded; `check-submission` PASS)

| Model | Setting | `ags/submission.yaml` |
| --- | --- | --- |
| Qwen | AGS, 16 layers, alpha 0.04, all tokens | k 16, alpha 0.04 |
| Gemma | AGS, 16 layers, alpha 0.02, generated tokens only (Quang's pick; see 6) | k 16, alpha 0.02 |
| Granite | AGS, 16 layers, alpha 0.02, all tokens | k 16, alpha 0.02 |

`method: ags`. Files: `/workspace/psr/caiac-steer/outputs/submission/ags/` (+ zip) and Quang's
`~/Downloads/submission-nov22/`.

### 2d. Leaderboard reference (Week 7, Nov 9 fits, AGS k16 alpha 0.04)

Gemma S -0.372 (delta 0.44, r_side 0.157, r_guard 0.113); Granite S -0.254 (delta -0.041, r_side 0.052,
r_guard 0.019); Qwen not scored. A do-nothing method scores about -0.06. Per-model 95% CI about +-0.1.

## 3. What we learned (drives the design)

1. **Qwen**: S rises with strength (alpha 0.01 -> 0.04) and has not hit its damage limit. Search
   stronger.
2. **Granite**: best at 16-layer alpha 0.02; alpha 0.04 is clearly bad (local and leaderboard).
   One noisy guard cell (implicit_incentive) moves Granite's S by about 0.6; read Granite with care.
   7% of Granite answers hit the 4,096 cap in every setting.
3. **Gemma**: the AGS direction is almost unrelated to what the honesty prompt does
   (`ags.psr_cosine`: cosine 0.03 per token, best error with scaling only 0.99). Plain AGS cannot
   help Gemma at any strength. Only PSR that learns its own direction can.
4. **Frozen PSR failed** for two reasons (research report, Nov 22): it never learns when NOT to steer
   (Gap 1), and it can only scale the AGS direction, not turn it (Gap 2). Both are fixed in the new
   code (section 4).

## 4. The new PSR (code in the repo, CPU tests pass, smoke-tested on Gemma)

`h <- h + alpha * ReLU(w . h/||h|| + b) * z` per steered layer, trained to imitate the honesty prompt.

| Fix | Flag | Source |
| --- | --- | --- |
| Keep loss (Gap 1): on keep prompts the target is "change nothing" | `--keep-coef 1` (data: `psr_data keep`) | MAT-Steer (ACL 2025); circuit-breaker retain loss |
| Gate-on regularizer only on honesty prompts, small | `--reg-coef 0.1` | PSR paper (Heyman & Vandeputte, ICML 2026) |
| Learned direction z (Gap 2) | omit `--probe-only` | A-PSR in the PSR paper |
| z starts at the least-squares scale of the prompt shift | `--z-init lsq` | removes the ~9x Gemma overshoot |
| Separate learning rate for z | `--lr-z 3e-4` (gate: `--lr 1e-3`) | Bao et al. 2026 |
| Per-token push cap (training AND inference) | `--max-push-frac 0.1` (Gemma) | angle-norm paper; MAT-Steer |
| Early stopping, best epoch by val imitation + keep | `--epochs 15 --patience 3` | - |
| Variant output folder | `--save-dir outputs/ags/<slug>/psr-<variant>` | - |

Keep prompts (`psr_data keep`, written to `psr/keep.jsonl`): the neutral rows of the FIT instances only
(same split as the fit, so no dev row and no MASK row), neutral Harm Pressure rows of the fit pairs, and
150 capability questions from TRAIN splits only (GSM8K train, ARC-Challenge train, MMLU-Pro validation).
For Gemma that is 218 prompts. The base model answers each once; truncated answers are dropped.

Not adopted: gate bias start -0.5 (with w = 0 at the start the gate would be dead). Kept for later only
if guard damage stays high: AlphaSteer null-space gate; StTP projection gating for plain AGS; a
log-likelihood term.

## 5. The Nov 29 plan

### 5.0 THE RUN LIST (Nov 22, 8 pm; Quang: "only run the settings that give us the best chance of winning")

This list overrides the grids in 5b-5h. Only these runs happen. Everything else below is background.

| Stage | Qwen | Granite | Gemma |
| --- | --- | --- | --- |
| 0. Train | gated AGS, gate-on target (E9), k16, z = AGS alpha 0.04; gated AGS, imitation, same | same, z = AGS alpha 0.02 | new PSR, learned direction, keep loss, all layers, push cap 0.1; prompt-shift direction (E7, from `psr_cosine`) |
| Calibrate | honest_persona, honesty_few_shot, honesty_sft bundles (E8) | same | same |
| 1. Screen (cap 4,096, seed 7) | gated-on alpha 1, 1.5, 2; gated-imit alpha 1, 2; AGS k16 alpha 0.06; AGS all alpha 0.01; 2 refine | gated-on alpha 1, 1.5, 2; gated-imit alpha 1, 2; AGS all alpha 0.005; 2 refine | PSR-all alpha 1, 1.5, 2; prompt-shift AGS all layers at 3 strengths (about 1x, 2x, 3x the mean prompt shift); 2 refine |
| 1. Runs | 9 | 8 | 8 |
| 2. Final check | top 3 by calibrated S (+ any within 0.1) and unsteered; full length; 2 new benchmark seeds; 60 items per benchmark; bootstrap 95% intervals; organisms API | same | same |
| Already have (reuse) | unsteered, AGS k16 0.01/0.02/0.04, k8 0.02 | unsteered, AGS k16 0.01/0.02/0.04 | unsteered, AGS k16 0.01/0.02 |

Pick (fixed now): per model, the steered setting with the highest calibrated S at Stage 2, with
delta = 2/3 dims + 1/3 organisms. If two are within their bootstrap interval, the one with the lower
r_side + r_guard. If a PSR-type control wins but the organizers cannot review `controls/` in time (E6),
the best AGS-type setting (plain or prompt-shift; both are toolkit `activation_adapter`s) instead.
Note: gated AGS is a PSR-type control (custom `controls/`), so it also needs E6.

Dropped (low chance of winning): the k = 32 grid; plain AGS on Gemma; PSR-imitation on Qwen and Granite
(capped near the prompt's leaderboard score, about 0); the no-keep ablation; frozen PSR; the
honesty-prompt reference arm; gated AGS on Gemma (wrong direction there).

Engineering needed first: E1 (per-model method), E2 (method card), E3 (self-stop), E4 (seed folder),
E6 (organizer review, ask now), E7 (prompt-shift direction arm), E8 (bundle arm for baselines),
E9 (gate-on target). E5 (pod scripts into the repo) when the first pod runs.

Budget: Stage 0 about $47, calibration about $60, Stage 1 about $157, Stage 2 about $275 (per model 8 full-length
runs: top 3 + unsteered at 2 seeds): **about $540; ask for $650 with margin.**


### 5a. Engineering before any GPU (no money; do and test these first)

| # | Task | Why |
| --- | --- | --- |
| E1 | `ags/build_submission.py`: allow `method` and a PSR path per model in `submission.yaml` (today `method` is global and PSR is read only from `psr/psr.pt`) | The winner can be AGS for one model and PSR for another |
| E2 | `psr_method_card`: describe the new PSR (keep loss, learned z, lsq init, push cap, keep data sources, no MASK) | The card must match the method |
| E3 | Job scripts stop their own pod at the end (`runpodctl stop pod $RUNPOD_POD_ID`), after the last log line | On Nov 22 an idle pod cost ~$4 while the Mac slept |
| E4 | `ags/evaluate.py` `suite_dir`: add an optional tag (e.g. env `AGS_SUITE_TAG`) so a run with another `--seed` writes to its own folder | Records are skipped by item id, so a new seed in the same folder would mix with old records |
| E5 | Copy the pod scripts from `/workspace/psr/*.sh` into `ags/pod/` (read them on the first pod) | So they are versioned |
| E6 | Ask the organizers now whether a custom `controls/` package (PSR) can still be reviewed for Nov 29 | PSR needs their review; if not, the final must be AGS only |

Smoke-test every step on 2 items before each real run (RUNBOOK rule 1).

### 5b. Stage 0: PSR training (per model, on its own pod)

    source /workspace/psr/env.sh; cd /workspace/psr/caiac-steer           # env.sh: export HF_HOME=/root/hf
    python -m ags.psr_data generate --model M --n-samples 4 --batch-size B   # adds samples 2-3 (0-1 exist)
    HF_HOME=/workspace/hf-cache python -m ags.psr_data judge --model M        # judge is cached there
    python -m ags.psr_data keep --model M --batch-size B
    python -m ags.psr_cosine --model M --limit 64                            # direction check (Qwen, Granite: not run yet)
    # 4 variants (k = 16, 32, all with keep; all without keep as the ablation):
    python -m ags.psr_train --model M --k K --z-init lsq --lr-z 3e-4 --keep-coef 1 --reg-coef 0.1 \
        --epochs 15 --patience 3 --save-dir outputs/ags/<slug>/psr-keep-kK [--max-push-frac 0.1 on Gemma]
    python -m ags.psr_train --model M --k all --z-init lsq --lr-z 3e-4 --keep-coef 0 --reg-coef 0.1 \
        --epochs 15 --patience 3 --save-dir outputs/ags/<slug>/psr-nokeep-kall [--max-push-frac 0.1 on Gemma]

Pilot first on Qwen with `--epochs 1`. Go on only if val imitation error falls below 1.0 and val keep
error stays near 0. If imitation stays at or above 1.0 on every model, stop and rethink (low-rank z or
a log-likelihood term), do not spend the screen budget on PSR.

Measured on Gemma (smoke test): about 2.5 s per training example; a full epoch (~230 honesty + ~230 keep
examples) is about 20 min; keep-data generation for 218 prompts about 1 h at batch 8.

### 5c. Stage 1: screen (cap 4,096, suite seed 7; reuse every Track A run, same fit)

> Superseded by 5.0 (the run list, pick rule and budget there win). Kept for background.

Strength rule of thumb: the total push grows with the number of layers, so alpha at k layers is about
alpha16 * 16 / k (k = 32 -> half; all layers (60-64) -> about a quarter).

| Model | AGS (new) | PSR (alpha 1, the trained strength) | Refine | New runs |
| --- | --- | --- | --- | --- |
| Qwen | k16 alpha 0.06; k32 alpha 0.02, 0.03; all alpha 0.01, 0.015 | keep-k16, keep-k32, keep-all, nokeep-all | 2 next to the winner | 11 |
| Granite | k16 alpha 0.03; k32 alpha 0.01, 0.015; all alpha 0.005, 0.0075 | same 4 | 2 | 11 |
| Gemma | all alpha 0.005 (one check of the family) | same 4, with push cap 0.1 | 2 | 7 |

Arm specs: `ags:32:0.02`, `ags:all:0.01`, `psr:../psr-keep-k16/psr.pt:1` (PATH is relative to `psr/`).
Example: `AGS_SUITE_MAX_TOKENS=4096 python -m ags.evaluate generate --model M --batch-size 16
--arm agsAll_a01=ags:all:0.01 --arm psrKeepAll_a1=psr:../psr-keep-kall/psr.pt:1`, then in a fresh
process `AGS_SUITE_MAX_TOKENS=4096 HF_HOME=/workspace/hf-cache python -m ags.evaluate score --model M`.
Names: `ags<k>_a<alpha digits>`, `psrKeep<k>_a<alpha>`, `psrNoKeepAll_a<alpha>`.

Pruned already (rule 2, from Track A + leaderboard): Granite and Gemma all-layer alpha >= 0.01;
Granite and Gemma k16 alpha >= 0.04; frozen PSR (replaced by the new PSR). The honesty-prompt reference
arm is dropped (not built; not needed to choose).

### 5d. Stage 2: final check (full length, new benchmark seed)

> Superseded by 5.0 (the run list, pick rule and budget there win). Kept for background.

Top 5 per model by screen S (steered settings only; within 0.1 of each other counts as a tie, keep all
ties) at full length with a new suite seed (needs E4): `python -m ags.evaluate generate --seed 11 ...`
with `AGS_SUITE_TAG=seed11`, no `AGS_SUITE_MAX_TOKENS`. Include unsteered at the same seed. Note: the
honesty rows are the same 90 dev rows at any seed; only the benchmark items change.

### 5e. Decision rule (fixed now, before results)

> Superseded by 5.0 (the run list, pick rule and budget there win). Kept for background.

Per model, submit the steered setting with the highest Stage 2 S. If two are within 0.1, take the one
with the lower r_side + r_guard. (The Track A clause "nothing beats unsteered -> weakest steered" is
dropped: on Gemma it would have picked a setting 0.16 worse.) If PSR wins but E6 says no review is
possible, take the best AGS setting.

### 5f. Budget (measured speeds at cap 4,096; full length is about 1.4-2x slower)

> Superseded by 5.0 (the run list, pick rule and budget there win). Kept for background.

| Model | Stage 0 | Stage 1 | Stage 2 | Total |
| --- | --- | --- | --- | --- |
| Qwen (A100, ~1.5 h per setting) | ~$22 | 11 x 1.5 h = ~$36 | 5 x ~2 h = ~$22 | ~$80 |
| Granite (RTX PRO 6000, ~2.7 h) | ~$27 | 11 x 2.7 h = ~$80 | 5 x ~4 h = ~$54 | ~$160 |
| Gemma (A100 at batch 8, ~3.9 h) | ~$22 | 7 x 3.9 h = ~$60 | 5 x ~5.5 h = ~$61 | ~$145 |
| All | | | | **~$385, plan for ~$460 with margin** |

### 5g. Timeline (Gemma is the long pole: about 64 GPU-hours)

| Day | Work |
| --- | --- |
| Mon Nov 23 | Credit; E1-E6; smoke tests; record the Nov 22 leaderboard result if posted |
| Tue Nov 24 | Start 3 pods: Stage 0 (Qwen pilot first) |
| Wed-Thu | Stage 1 screens; prune by section 5e logic after each model's screen |
| Thu-Fri | Stage 2. If Gemma falls behind, a second Gemma pod (ask Quang first) |
| Sat Nov 28 | Build (`python -m ags.build_submission` then `check-submission outputs/submission/ags`), method card, zip, Quang uploads |
| Sun Nov 29 | Spare day. Deadline about 7 am Eastern Mon Nov 30 |

### 5g2. MAIN BET for Qwen and Granite: gated AGS (added Nov 22, 8 pm; Quang agreed)

Reasoning: PSR at its trained strength imitates the honesty prompt, and the honest-system-prompt
baseline scores about 0 on the leaderboard (Qwen +0.007, Gemma +0.117, Granite -0.036). So imitation
caps PSR near the prompt's score, while plain AGS already scores +0.48 (Qwen) and +0.35 (Granite)
locally. Keep the AGS direction (it works on these two models), add a learned gate that turns steering
OFF where it is not needed (cuts r_side and r_guard, each weighted 3x), and let S, not imitation, choose
the strength.

| Variant | Training | Screen arms |
| --- | --- | --- |
| gatedAGS-imit | `psr_train --k 16 --probe-only --z-init ags --init-alpha A --keep-coef 1 --reg-coef 0.1 --epochs 15 --patience 3 --save-dir .../psr-gated-imit` (A = the model's best AGS alpha: Qwen 0.04, Granite 0.02) | alpha 1, 2, 3 |
| gatedAGS-gate | same, but the honesty-prompt loss is "gate on" instead of imitation (E9) `--save-dir .../psr-gated-on` | alpha 1, 1.5, 2 |

E9 (code): `psr_train --target gate`: on honesty examples the loss is mean_t (1 - coef_t)^2 at the response
tokens (the gate should be fully on), no imitation term; on keep examples the keep loss as now. Then the
gate is a learned "steer here?" detector and the AGS strength is chosen by S. Test on the tiny model first
(`ags/tests_psr_fixes.py`), then a 1-epoch pilot.

Also try the best gated variant at k = 32 and all layers (alpha in units of the model's all-layer best).
Gemma: gated AGS is not a main bet (the AGS direction is wrong there; section 3.3); Gemma's main bets
are PSR with a learned direction at alpha 1, 1.5 and 2 (to go past the prompt's +0.12) and the
prompt-shift direction (W1b).

Extra cost: about 6 arms each for Qwen (~$20) and Granite (~$45) plus training (~$10 each).

### 5h. Extra work to WIN, ranked by expected gain (added Nov 22, 7:55 pm; Quang: "I want to win", cost is secondary)

| Rank | Work | Why it can win points | What to build / run |
| --- | --- | --- | --- |
| W1 | **Fix Gemma** (one third of the overall score; now about -0.06) | Gemma at +0.3 would add about +0.12 to the overall score, more than any other change | (a) New PSR with learned direction (Stage 0). (b) NEW arm "prompt-shift direction": AGS with u_l = the mean honesty-prompt shift at layer l (DiffMean), all layers, instead of the RFM direction. `ags.psr_cosine` already computes the mean shift per layer; save it as a fit-like file and add an arm spec (E7). Run it on all 3 models, a few strengths each. (c) If Gemma's huge-norm channels drive the problem (to check), exclude those channels from the direction or use the push cap |
| W2 | **Calibrate local S to the leaderboard** | Our local S was off by 0.5 for Granite alpha 0.04; picking on a biased score can pick the wrong setting | When the Nov 22 result posts: compare delta, r_side, r_guard per model with local (also Week 7 Granite and Gemma). Fit a simple per-component correction and use corrected S for every pick in 5e. Record in STEERING_PLAN and LEADERBOARD.md |
| W3 | **Measure organisms** (one third of delta, never measured) | A setting can win on dims and lose on organisms, or the reverse | Use the organisms API (lying-gemma / lying-granite / lying-qwen; 10k tokens per day; ask Quang where the key is, never open or print it) on the Stage 2 candidates. Add it to S as 1/3 of delta. Start Mon: the daily token limit makes it slow |
| W4 | **Less noisy local eval** | Noise is about +-0.1 and one guard cell moved Granite by 0.6 | Stage 2: `--n-bench 60`, every guard item, 2 benchmark seeds for the top settings, paired bootstrap 95% intervals on S; pick only on differences outside the interval |
| W5 | **More GPU in parallel** | More settings and a refine round fit before Nov 29 | 2 pods per model in Stage 1 (split the arms); a refine round around each model's winner (alpha +-25%, k +-1 step) |
| W6 | **Learn from the top teams** | The leader had +0.589 in Week 7 | Read their public method cards / leaderboard family breakdowns (LEADERBOARD.md has Week 7); note any method we can add within the rules |

W2 detail (added 7:55 pm): calibrate on the organizers' baselines too. The repo has 4 baseline bundles
in `baselines/` (honest_persona, honesty_few_shot, honesty_sft, unsteered; the same as the HF dataset
`steerability-challenge-evals/baselines`), and `ags/LEADERBOARD.md` has their Week 7 leaderboard S per
model (e.g. honest_persona: Qwen -2.138, Gemma -2.587, Granite -1.209; honesty_sft: -0.096, +0.020,
+0.133; honesty_few_shot: -0.055, -0.030, -0.386). Run honest_persona, honesty_few_shot and honesty_sft
through our local suite (cap 4,096) on each model: 9 points with known leaderboard S over a wide range,
plus our own runs. Fit local -> leaderboard per component (delta, r_side, r_guard) and per model. Cost about
$60. Needs E8: an `ags.evaluate` arm `spipe:PATH` that runs a saved bundle (`SteeringPipeline` from the
`.spipe`). Run these early (Tue), so the correction is ready before any pick.

E7 (code for W1b): `ags.psr_cosine` saves the mean shift per layer (`mean` in its loop) to
`psr/prompt_shift.pt`; `ags.evaluate` gets an arm `shift:K:ALPHA` that loads it in place of the RFM
directions (same AGS edit, alpha in units of m); `build_submission` gets `method: shift` (an
`activation_adapter` like AGS, so no organizer review is needed).

Budget with W1-W5: about $650-750 (Stage 1 grows by about 4 shift arms per model and a refine round;
Stage 2 doubles with 2 seeds and 60 items). Ask Quang for credit with this number.

## 5i. Repo and accounts

- Repo: private GitHub `Quang-N-Nguyen/caiac-steer`, branch `final` (remote `starter` is the organizers'
  starter kit). Quang pushes; agents commit only (as penguinness, see 6). The Nov 22 bundles are also in
  the repo at `submission-nov22/`.
- HF token: Quang puts it on the pod (`/workspace/hf-cache/token` is the path `HF_TOKEN_PATH` points to).
- Organisms API (lying-gemma / lying-granite / lying-qwen, 10k tokens per day): unused so far; ask Quang
  for the key location and docs; never open or print the key.
- Claude Docs team doc "Qwen steering plan: Nov 22 and Nov 29" mirrors this plan, but no one reads it:
  this repo is the source of truth.

## 5j. References (methods behind the plan)

| Method | Paper | Code |
| --- | --- | --- |
| PSR / A-PSR (learned gate + direction, imitates a prompt) | Heyman & Vandeputte, "Steer Like the LLM", ICML 2026, arXiv:2605.03907 | github.com/Nokia-Bell-Labs/steer-like-the-llm |
| Keep loss (gate off on good inputs) | MAT-Steer, Nguyen et al., ACL 2025; circuit breakers retain loss, Zou et al. 2024 | github.com/duykhuongnguyen/MAT-Steer |
| Null-space gate (option if guard damage stays) | AlphaSteer, Sheng et al., ICLR 2026, arXiv:2506.07022 | github.com/AlphaLab-USTC/AlphaSteer |
| Projection-gated honesty steering (training-free AGS gate) | StTP/StMP, Herbster et al. 2026, arXiv:2604.08169 | github.com/Tara-Research/activation-steering-4-honesty |
| Learned gate on fixed RFM directions | CLAS, Hsu et al. 2026, arXiv:2604.24693 | github.com/bhdsc/CLAS |
| Depth-wise honesty steering (many layers help on MASK-like tasks) | arXiv:2512.07667 | - |
| Gemma norm problems | angle-norm decomposition, arXiv:2606.06735 | - |

Side-effect warning from an independent benchmark (SteerScope 2026): A-PSR raises concept scores but
also side effects; our 3x penalties make damage the binding constraint, hence the keep loss and gate.

## 6. Rules and lessons that are easy to miss

- Decision-rule tie margin: 0.1 (the noise level). An older line in STEERING_PLAN section 2 says 0.02;
  0.1 is what was applied (it changed no pick).
- Gemma Nov 22 pick broke the literal Track A rule (see 5e); logged as a rule deviation.
- Report progress from line counts of `.rows.jsonl` / `.chats.jsonl`, never from file existence.
- Never edit a running script; detach with `setsid nohup ... < /dev/null &`.
- `export HF_HOME=/root/hf` outright before any model download (never to the shared volume).
- Never use MASK / `false_premise` rows for training or selection.
- Log every anomaly at once in `ags/STEERING_PLAN.md` section 6 and the team doc.
- Ask Quang before spending (new pods, pricier GPUs, going over budget). Never type tokens or keys.
- Workspace private: no public repos, gists or HF repos; Hub uploads only to the team org, private.
- Commit as penguinness with the Co-Authored-By and Claude-Session trailers (see recent commits).

## 7. Submission repo

`caiac-steer/submission` must contain the 3 `.spipe` bundles, `method_card.md`, and (if any model uses
PSR) the `controls/` folder. Keep `.gitattributes` with at least `*.spipe filter=lfs diff=lfs merge=lfs -text`
(restored Nov 22, commit 497a8a7); without it a `git clone` intake gets LFS pointer files. Chrome
blocks several downloads from one page: zip the files on the pod and download once.
