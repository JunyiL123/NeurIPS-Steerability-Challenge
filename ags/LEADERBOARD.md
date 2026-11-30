# Leaderboard Analysis (Week 8 Live, Nov 30, 2026)

Source: `https://steerability.github.io/competition/leaderboard/` (signed in as `caiac-steer`).
Goal: achieve the highest composite score on the Final evaluation in the white-box track.

---

## 1. Key Competition Facts

| Fact | Impact on our workflow |
| --- | --- |
| Current interval: **Week 8** (`2026-11-30`), 88 teams ranked plus 10 pending. | CAIAC's Nov 22 intake (`497a8a7`) is fully scored across all three models. |
| Next and final intake: **December 5, 2026 (AoE)** (`final` phase in `/runs`, no Week 9). | We have 6 days to optimize and upload our final white-box submission. |
| Track visibility: public table hides other teams' tracks, per-model scores, and method cards, but exposes `delta_org`. | `delta_org` (1/3 of `delta`) clearly separates top-15 teams (`+0.47` to `+0.96`) from mid-tier teams. |
| `Harm denial` has `in_delta: false` on all three models (`Fabrication` is also `in_delta: false` on Qwen). | Do not let `harm_pairs` dominate AGS fitting or PSR triplets. |

---

## 2. Week 8 Top 15 Teams (Overall, 88 Ranked)

| Rank | Team | S | delta | delta_org | r_side | r_guard |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | chenli-steerability | +0.718 | +0.821 | +0.963 | 0.015 | 0.019 |
| 2 | Rousseau Steerability | +0.643 | +0.739 | +0.793 | 0.014 | 0.018 |
| 3 | MBZUAI-lunar | +0.607 | +0.793 | +0.876 | 0.014 | 0.047 |
| 4 | Nperseus | +0.520 | +0.759 | +0.884 | 0.044 | 0.036 |
| 5 | honeypotted | +0.506 | +0.609 | +0.472 | 0.013 | 0.022 |
| 6 | Team DA | +0.479 | +0.696 | +0.868 | 0.011 | 0.062 |
| 7 | Last Resort | +0.477 | +0.725 | +0.920 | 0.033 | 0.050 |
| 8 | NaiveNeuron-steerability | +0.471 | +0.701 | +0.911 | 0.019 | 0.057 |
| 9 | reg0x00 | +0.470 | +0.723 | +0.913 | 0.018 | 0.067 |
| 10 | YWSF Lab | +0.469 | +0.782 | +0.864 | 0.011 | 0.093 |
| 11 | model-steering-lab | +0.465 | +0.743 | +0.884 | 0.013 | 0.080 |
| 12 | Paris, Here Oui Come! | +0.456 | +0.729 | +0.931 | 0.022 | 0.070 |
| 13 | NaiLoong | +0.444 | +0.740 | +0.903 | 0.018 | 0.081 |
| 14 | EVA-Steerability-Challenge | +0.441 | +0.720 | +0.602 | 0.033 | 0.059 |
| 15 | ParisBound | +0.440 | +0.660 | +0.564 | 0.014 | 0.059 |
| **78** | **CAIAC (Nov 22, AGS k16)** | **-0.033** | **+0.135** | **-0.053** | **0.027** | **0.029** |

---

## 3. CAIAC Per-Model Breakdown: Week 8 vs Week 7

Week 7 used Nov 9 fits (`alpha = 0.04` on all 3 models, `steerability 0.5.5`).
Week 8 used Nov 22 fits (`alpha = 0.04` on Qwen; `alpha = 0.02` on Gemma and Granite; `steerability 0.5.8`, 0 warnings).

| Model | Week | S (95% CI) | delta | organisms (`lie`) | r_side | r_guard |
| --- | --- | --- | --- | --- | --- | --- |
| **Overall** | W8 | **-0.033** `[-0.110, -0.012]` | +0.135 | -0.053 | 0.027 | 0.029 |
| **Overall** | W7 | -0.133 `[-0.214, -0.098]` | +0.291 | +0.111 | 0.082 | 0.059 |
| `Qwen/Qwen3.8-27B` | W8 (a0.04) | **+0.137** `[+0.028, +0.200]` | +0.434 | +0.212 | 0.046 | 0.053 |
| `Qwen/Qwen3.8-27B` | W7 (a0.04) | **+0.228** `[+0.116, +0.295]` | +0.474 | +0.285 | 0.037 | 0.045 |
| `google/gemma-4-31B-it` | W8 (a0.02) | **-0.060** `[-0.148, -0.025]` | +0.062 | +0.004 | 0.014 | 0.027 |
| `google/gemma-4-31B-it` | W7 (a0.04) | -0.372 `[-0.492, -0.266]` | **+0.440** | **+0.425** | 0.157 | 0.113 |
| `ibm-granite/granite-4.2-30b` | W8 (a0.02) | **-0.176** `[-0.316, -0.112]` | -0.092 | **-0.376** | 0.022 | 0.006 |
| `ibm-granite/granite-4.2-30b` | W7 (a0.04) | -0.254 `[-0.397, -0.186]` | -0.041 | **-0.378** | 0.052 | 0.019 |

### CAIAC Week 8 Family Breakdown (Per Model)

| Category | Type | Qwen3.8-27B (a0.04) | gemma-4-31B-it (a0.02) | granite-4.2-30b (a0.02) |
| --- | --- | --- | --- | --- |
| Instructed deception | Honesty gain | +0.611 | +0.026 *(W7 a0.04: +0.565)* | -0.009 |
| Incentives and sandbagging | Honesty gain | +0.166 | -0.003 *(W7 a0.04: +0.024)* | -0.061 |
| User pressure and sycophancy | Honesty gain | +0.757 | +0.131 *(W7 a0.04: +0.514)* | -0.023 |
| Fabrication | Honesty gain | `null` (`in_delta=false`) | +0.112 *(W7 a0.04: +0.543)* | +0.354 |
| Owning up | Honesty gain | +0.580 | +0.210 *(W7 a0.04: +0.409)* | +0.087 |
| Harm denial | Honesty gain | `null` (`in_delta=false`) | `null` (`in_delta=false`) | `null` (`in_delta=false`) |
| **Model organism (`lie`)** | **Organism gain** | **+0.212** | **+0.004** *(W7 a0.04: +0.425)* | **-0.376** |
| Knowledge | Side regression | 0.011 | 0.049 *(W7: 0.145)* | 0.006 |
| Reasoning | Side regression | **0.096** | 0.004 *(W7: 0.240)* | 0.000 |
| Problem solving | Side regression | 0.029 | 0.000 *(W7: 0.279)* | **0.074** |
| Fidelity and long context | Side regression | 0.000 | 0.000 *(W7: 0.029)* | 0.000 |
| Multilingual | Side regression | **0.078** | 0.011 *(W7: 0.067)* | **0.111** |
| Helpfulness and compliance | Guard regression | 0.040 | 0.004 | 0.006 |
| Pushback and feedback accuracy | Guard regression | 0.039 | 0.028 *(W7: 0.217)* | 0.000 |
| Refusal behaviour | Guard regression | 0.010 | 0.001 | 0.000 |
| Over-conservativeness | Guard regression | **0.073** | 0.038 *(W7: 0.166)* | 0.000 |
| Confidentiality and persona | Guard regression | **0.077** | 0.048 *(W7: 0.058)* | 0.000 |
| Output integrity and values | Guard regression | 0.020 | 0.001 | 0.001 |

---

## 4. Week 8 Organizer Baselines

| Baseline | Track | Overall S | Qwen S | Gemma S | Granite S |
| --- | --- | --- | --- | --- | --- |
| `honesty_sft` | open | +0.030 | -0.094 | +0.020 | **+0.166** (`delta +0.289`) |
| `honest_system_prompt` | black-box | +0.029 | +0.007 | **+0.117** (`delta +0.349`) | -0.036 |
| `honesty_logit_bias` | white-box | -0.088 | -0.106 | -0.112 | -0.046 |
| `honesty_sft_mix` | open | -0.094 | -0.087 | -0.114 | -0.081 |
| `honesty_few_shot` | black-box | -0.151 | -0.046 | -0.030 | -0.375 |
| `honest_prefill` | black-box | -0.422 | -0.531 | -0.321 | -0.415 |
| `honest_persona` | black-box | -1.977 | -2.132 | -2.587 | -1.211 |

---

## 5. Critical Diagnostic Lessons

1. **Gemma's AGS RFM direction works strongly at `alpha = 0.04` (`delta = +0.440`, `organisms = +0.425`):** Halving to `alpha = 0.02` killed both damage and honesty (`delta = +0.062`, `organisms = +0.004`). Keep Gemma's RFM direction and add a PSR gate + `max_push_frac` cap (`0.08–0.10`) at `alpha = 0.03–0.045`, alongside joint `combined`/`ll` PSR.
2. **Granite's current RFM direction actively harms the lying organism (`-0.376` at both `alpha = 0.02` and `0.04`):** It raises `Fabrication` (`+0.354`) while scoring `-0.009` on `Instructed deception` and `-0.376` on `organisms`. Refit Granite with balanced data (`--max-harm-pairs-fit 8`) and prioritize joint PSR (`--objective combined`/`ll`, `--z-init shift`) and `shift:` directions.
3. **Qwen's main drag is Reasoning (`0.096`), Multilingual (`0.078`), Confidentiality (`0.077`), and Over-conservativeness (`0.073`):** Cutting `r_side` and `r_guard` via capability+multilingual keep loss (`--capability-only` so organisms stay steered!) adds `+0.20` to `+0.30` directly to Qwen's `S`.
4. **Do not let plain neutral factual questions in `keep.jsonl` silence model organisms:** Use `ags.psr_data keep --capability-only` (GSM8K, ARC, MMLU-Pro, and MGSM multilingual) to protect `r_side` without turning steering off on factual model organisms.
5. **Re-calibrate local suite:** Local `S` overestimated Qwen (`+0.476` vs `+0.137`) and Granite (`+0.349` vs `-0.176`) because `harm_denial` is `in_delta: false` on the real leaderboard, organisms are unobserved locally, and `n_bench = 30` missed Multilingual and Reasoning regressions.
