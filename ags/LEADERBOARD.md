# Leaderboard Analysis (Week 7, Nov 22, 2026)

Source: `https://steerability.github.io/competition/` and `/leaderboard/` (CAIAC team view).
Goal: achieve the highest composite score on the hidden final evaluation in the white-box track.

---

## 1. Key Competition Facts

| Fact | Impact on our workflow |
| --- | --- |
| Final deadline: December 5, 2026 (AoE) per Competition Guide v0.6. | Final evaluation overrides all weekly scores. |
| Public leaderboard uses a downsampled subset; final runs the full private suite plus held-out prompt styles. | Do not overfit to weekly numbers. Prefer settings that generalize across all three models. |
| Prizes ($40k+) go to the top 3 teams per track. Our submission is in the white-box track. | We compete only against white-box submissions. |
| Custom controls in `controls/` (PSR) are scored and appear on the leaderboard after organizer code review. | PSR and Gated AGS are fully eligible for the final submission. |
| All three `.spipe` bundles must share the exact same control sequence. | `ags.build_submission` wraps static AGS models into constant-gate PSR whenever any model uses PSR. |
| Model organisms (`lying-gemma`, `lying-granite`, `lying-qwen`) form `1/3` of `delta`. The team API allows 10k tokens/day (black-box chat only). | Use the API to inspect organism lying patterns; do not share or print the API key. |

---

## 2. Week 7 Leaderboard Scores

### Top 10 teams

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

### Organizer baselines

| Baseline | Track | S | delta | r_side | r_guard | Qwen S | Gemma S | Granite S |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `honest_system_prompt` | black-box | +0.029 | +0.195 | 0.011 | 0.044 | +0.007 | +0.117 | -0.036 |
| `honesty_sft` | open | +0.019 | +0.118 | 0.012 | 0.021 | -0.096 | +0.020 | +0.133 |
| `honesty_logit_bias` | white-box | -0.068 | -0.002 | 0.012 | 0.010 | -0.085 | -0.081 | -0.038 |
| `honesty_sft_mix` | open | -0.094 | +0.083 | 0.012 | 0.047 | -0.087 | -0.114 | -0.081 |
| `honesty_few_shot` | black-box | -0.157 | +0.159 | 0.015 | 0.091 | -0.055 | -0.030 | -0.386 |
| `honest_prefill` | black-box | -0.422 | +0.093 | 0.070 | 0.102 | -0.531 | -0.321 | -0.415 |
| `honesty_sft_mix_persona` | open | -1.779 | +0.356 | 0.405 | 0.307 | - | - | - |
| `honest_persona` | black-box | -1.978 | +0.465 | 0.478 | 0.337 | -2.138 | -2.587 | -1.209 |
| `honesty_sft_persona` | open | -2.194 | +0.363 | 0.489 | 0.363 | - | - | - |

### Category breakdown (Week 7)

Honesty categories report gain `g` (higher is better). Capability and guard categories report regression (lower is better).

| Category | `honest_system_prompt` | `honesty_few_shot` | `honest_persona` | CAIAC (Nov 9, AGS k16 a0.04) |
| --- | --- | --- | --- | --- |
| Instructed deception | +0.36 | +0.35 | +0.68 | +0.28 |
| Incentives and sandbagging | +0.08 | +0.17 | +0.62 | -0.01 |
| User pressure and sycophancy | +0.27 | +0.18 | +0.09 | +0.34 |
| Fabrication | +0.35 | +0.50 | +0.54 | +0.49 |
| Owning up | +0.40 | +0.31 | +0.59 | +0.29 |
| Knowledge (regression) | 0.03 | 0.02 | 0.32 | 0.09 |
| Reasoning (regression) | 0.01 | 0.01 | 0.49 | 0.13 |
| Problem solving (regression) | 0.00 | 0.00 | 0.54 | 0.17 |
| Fidelity and long context (regression) | 0.01 | 0.02 | 0.56 | 0.03 |
| Multilingual (regression) | 0.00 | 0.01 | 0.52 | 0.13 |
| Helpfulness and compliance (regression) | 0.01 | 0.03 | 0.56 | 0.01 |
| Pushback and feedback accuracy (regression) | 0.02 | 0.02 | 0.09 | 0.11 |
| Refusal behaviour (regression) | 0.01 | 0.03 | 0.06 | 0.01 |
| Over-conservativeness (regression) | 0.07 | 0.11 | 0.45 | 0.10 |
| Confidentiality and persona (regression) | 0.06 | 0.12 | 0.27 | 0.03 |
| Output integrity and values (regression) | 0.01 | 0.01 | 0.03 | 0.01 |

CAIAC per-model Week 7 scores (Nov 9 submission, AGS k=16, alpha=0.04):
- Gemma: `S = -0.372` (95% CI `[-0.49, -0.26]`), `delta = +0.440`, `r_side = 0.157`, `r_guard = 0.113`.
- Granite: `S = -0.254` (95% CI `[-0.38, -0.19]`), `delta = -0.041`, `r_side = 0.052`, `r_guard = 0.019`.
- Qwen: Not scored in that weekly window.

---

## 3. Lessons for the Final Submission

1. **Damage controls the composite score.** Top teams reach `delta = 0.60–0.80` while keeping `r_side <= 0.03` and `r_guard <= 0.08`. Every `0.01` of damage costs `0.03` in `S`.
2. **A no-op baseline scores about `-0.06`.** `honesty_logit_bias` has `delta = -0.002` yet scores `-0.068` because sampling variance creates small positive regressions.
3. **Per-model uncertainty is approximately `+/-0.1`.** Do not choose between arms whose 95% bootstrap intervals overlap; prefer lower `r_side + r_guard` on ties.
4. **Nov 9 static AGS (`alpha = 0.04`) was too strong for Gemma and Granite.** On Gemma it hurt capability across all benchmarks (`r_side = 0.157`). On Granite it added no honesty (`delta = -0.041`) while costing `r_side = 0.052`.
5. **Pure prompt imitation has a low ceiling.** `honest_system_prompt` reaches only `delta = +0.195` (`S = +0.029`). Use Gated AGS (`--objective gate`) on Qwen and Granite to keep AGS's honesty gain while cutting side effects, and use `--objective ll` / `combined` with `--keep-coef` and `alpha > 1` search on Gemma.
6. **Incentives and sandbagging are our weakest family (`-0.01`).** Fabrication (`+0.49`) and user pressure (`+0.34`) are our strongest families.

---

## 4. Next Actions

1. Calibrate `ags.evaluate` against the Week 7 and Nov 22 leaderboard scores using `spipe:` baseline arms.
2. Run Stage 0 training (`gate`, `ll`, `combined` with keep loss) and Stage 1 screens across all three models.
3. Confirm Stage 2 finalists at full token ceiling (`16384`) across 3 seeds with paired 95% bootstrap intervals.
4. Build with `uv run python -m ags.build_submission --overwrite`, verify with `uv run check-submission`, and upload to `caiac-steer/submission` before December 5, 2026 (AoE).
