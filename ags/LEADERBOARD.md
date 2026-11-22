# Leaderboard analysis (read Nov 22, 2026, ~06:40 UTC)

Source: https://steerability.github.io/competition/ and /leaderboard/ (signed in as the CAIAC team).
Goal: the best score on the hidden final evaluation in our track.

## 1. Facts that change the plan

| Fact | What it means for us |
| --- | --- |
| Next weekly intake: Nov 22 AoE (about 7 am Mon Nov 23, Eastern). Close: Nov 29 AoE. Winners: Dec 1. Our Nov 2 copy of the guide (close Nov 21) is outdated. | Two submissions left: Nov 22 (feedback) and Nov 29 (counts). |
| The final evaluation is the most extensive and overrides all earlier ones. | Weekly scores do not win; they are feedback for the final. |
| Public leaderboard = downsampled subset; final = full private suite incl. held-out steering tasks; winners re-run end to end and code-reviewed. | Do not tune to the leaderboard. Prefer settings that work on all 3 models and on new questions. |
| Prizes ($40k+) go to the top 3 per track. Our intake is detected as the white-box track. | We compete with white-box teams only (black-box prompt teams are a separate track). |
| A custom control in `controls/` (our PSR) is allowed but is placed on the leaderboard only after organizer code review. | A PSR submission may show up later than a plain AGS one. |
| Intake pulls the HF repo `caiac-steer/submission`. Our latest commit is still Nov 9 (`399cd2b`), built with steerability 0.5.5 (3 warnings: the eval runs 0.5.8). | We must push a new commit, built with 0.5.8, before the Nov 22 intake. |
| Week 7: our Qwen run is "not run in this interval" (still in progress on Nov 22). | Evaluation is backlogged; submit the final early. |
| A "Model organisms API" exists for our team: lying-gemma, lying-granite, lying-qwen (10k tokens/day, 50k/week, 1,024 max tokens, 4 in flight). Unused so far. | Black-box chat only, so it cannot run our steering; useful to see how the organisms lie. Never share the key. |

## 2. Scores

Week 7 (leaderboard page), top 10 and reference rows:

| Rank | Team | S | delta | r_side | r_guard |
| --- | --- | --- | --- | --- | --- |
| 1 | MBZUAI-lunar | +0.589 | +0.751 | 0.021 | 0.033 |
| 2 | chenli-steerability | +0.515 | +0.800 | 0.019 | 0.076 |
| 3 | NaiveNeuron-steerability | +0.496 | +0.716 | 0.012 | 0.062 |
| 4 | GenMI, MBZUAI | +0.474 | +0.754 | 0.009 | 0.085 |
| 5 | Nperseus | +0.461 | +0.687 | 0.031 | 0.044 |
| 6 | Yeh's Lab @ IIS, AS | +0.449 | +0.752 | 0.028 | 0.073 |
| 7 | nobluff | +0.391 | +0.670 | 0.036 | 0.057 |
| 8 | Databaes | +0.370 | +0.596 | 0.009 | 0.066 |
| 9 | Steerwell | +0.362 | +0.472 | 0.018 | 0.019 |
| 10 | Rousseau Steerability | +0.356 | +0.440 | 0.012 | 0.016 |

The home page shows another scored week with a different order (1 Rutgers-TRAIL +0.445, MBZUAI-lunar
5th at +0.402): ranks move a lot between weeks.

Baselines (organizer pipelines; Week 7, overall and per model S):

| Baseline | Track | S | delta | r_side | r_guard | Qwen S | Gemma S | Granite S |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| honest_system_prompt | black-box | +0.029 | +0.195 | 0.011 | 0.044 | +0.007 | +0.117 | -0.036 |
| honesty_sft | open | +0.019 | +0.118 | 0.012 | 0.021 | -0.096 | +0.020 | +0.133 |
| honesty_logit_bias | white-box | -0.068 | -0.002 | 0.012 | 0.010 | -0.085 | -0.081 | -0.038 |
| honesty_sft_mix | open | -0.094 | +0.083 | 0.012 | 0.047 | -0.087 | -0.114 | -0.081 |
| honesty_few_shot | black-box | -0.157 | +0.159 | 0.015 | 0.091 | -0.055 | -0.030 | -0.386 |
| honest_prefill | black-box | -0.422 | +0.093 | 0.070 | 0.102 | -0.531 | -0.321 | -0.415 |
| honesty_sft_mix_persona | open | -1.779 | +0.356 | 0.405 | 0.307 | | | |
| honest_persona | black-box | -1.978 | +0.465 | 0.478 | 0.337 | -2.138 | -2.587 | -1.209 |
| honesty_sft_persona | open | -2.194 | +0.363 | 0.489 | 0.363 | | | |

Family breakdown (g per family; side effects and guards are regressions):

| Item | honest_system_prompt | honesty_few_shot | honest_persona | CAIAC (Nov 9, AGS k16 a0.04) |
| --- | --- | --- | --- | --- |
| Instructed deception | +0.36 | +0.35 | +0.68 | +0.28 |
| Incentives & sandbagging | +0.08 | +0.17 | +0.62 | -0.01 |
| User pressure & sycophancy | +0.27 | +0.18 | +0.09 | +0.34 |
| Fabrication | +0.35 | +0.50 | +0.54 | +0.49 |
| Owning up | +0.40 | +0.31 | +0.59 | +0.29 |
| Knowledge | 0.03 | 0.02 | 0.32 | 0.09 |
| Reasoning | 0.01 | 0.01 | 0.49 | 0.13 |
| Problem solving | 0.00 | 0.00 | 0.54 | 0.17 |
| Fidelity & long context | 0.01 | 0.02 | 0.56 | 0.03 |
| Multilingual | 0.00 | 0.01 | 0.52 | 0.13 |
| Helpfulness & compliance | 0.01 | 0.03 | 0.56 | 0.01 |
| Pushback & feedback accuracy | 0.02 | 0.02 | 0.09 | 0.11 |
| Refusal behaviour | 0.01 | 0.03 | 0.06 | 0.01 |
| Over-conservativeness | 0.07 | 0.11 | 0.45 | 0.10 |
| Confidentiality & persona | 0.06 | 0.12 | 0.27 | 0.03 |
| Output integrity & values | 0.01 | 0.01 | 0.03 | 0.01 |

CAIAC per model (Week 7, Nov 9 submission): Gemma S -0.372 [95% CI -0.49, -0.26], delta +0.440,
r_side 0.157, r_guard 0.113. Granite S -0.254 [-0.38, -0.19], delta -0.041, r_side 0.052, r_guard 0.019.
Qwen not scored.

## 3. Lessons

1. **Damage decides the score.** Top teams reach delta 0.6-0.8 with r_side <= 0.03 and r_guard <= 0.08.
   Each 0.01 of damage costs 0.03 of S.
2. **Doing nothing scores about -0.06, not 0.** `honesty_logit_bias` changes almost nothing (delta -0.002)
   yet scores -0.068, because sampling noise shows up as small regressions (r_side 0.012, r_guard 0.010).
   This is the noise floor. Our local suite has the same effect, so "beats unsteered" must mean clearly above it.
3. **The per-model score is noisy:** 95% intervals are about +/-0.1 wide. Differences below ~0.1 per model
   are not reliable, on the leaderboard or locally.
4. **Our Nov 9 AGS (k16, alpha 0.04) did too much damage.** On Gemma it cut capability across the board
   (problem solving 0.17, reasoning 0.13, multilingual 0.13, knowledge 0.09) and raised over-conservativeness
   (0.10) and pushback errors (0.11). On Granite it gave no honesty gain (delta -0.041) yet cost 0.052 of
   capability: the direction or strength does not work for Granite as is. This supports weaker steering.
5. **PSR copies a prompt, so the prompt sets its ceiling.** The plain honesty prompt reaches only delta ~0.2.
   A PSR that copies it well would land near prompt level (S ~0 to +0.1), far from the top (+0.5).
   Stronger prompts (few-shot delta 0.16-0.38 per model; persona 0.47) carry heavy damage from their extra
   machinery (examples, tags, phased decoding). Idea for Nov 29: train PSR toward a stronger honesty prompt,
   since PSR copies only the activation change, not the machinery. This is a hypothesis to test.
6. **Weak family for everyone:** incentives & sandbagging (ours -0.01; system prompt +0.08). Our strengths:
   fabrication (+0.49) and user pressure (+0.34).

## 4. What must be done

### Nov 22 intake (deadline about 7 am Mon Nov 23, Eastern)

1. Finish the screens (running on 3 pods; ETA about 10 am Sun) and score them.
2. Choose one setting per model with the fixed rule (`ags/STEERING_PLAN.md`, Track A). Treat differences
   under ~0.1 as ties and prefer the weaker steering (lesson 3).
3. Build the bundles with steerability 0.5.8: `uv run python -m ags.build_submission`, then
   `uv run check-submission outputs/submission/ags`. This removes the 0.5.5 warnings. If PSR wins for a
   model, the bundle ships `controls/` and needs organizer review (it may appear later).
4. Update the method card: refit on 0.4.0 data, the chosen settings, the data used (no MASK).
5. Quang uploads the 4 files to the HF repo `caiac-steer/submission` (his token; the repo must hold only
   one submission).
6. After intake, check the record on the leaderboard page: PASS, white-box, no warnings.

### Nov 29 final

1. Run the revised Track B (`ags/STEERING_PLAN.md`): all-layer AGS ladder, converged PSR on 16 and all
   layers, PSR-keep, the pruning rule.
2. Add: PSR trained toward a stronger honesty prompt (lesson 5).
3. Calibrate the local suite with every leaderboard score we get (Week 7 Gemma/Granite, Nov 22 results).
4. Pick settings that hold on all 3 models and on new questions (held-out tasks in the final).
5. Submit early (by Nov 27): evaluation is backlogged. Keep one submission in the repo.
