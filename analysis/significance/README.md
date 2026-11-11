# Significance check of the AGS sweep gains

Question: are the `proxy_delta` gains from the AGS sweeps bigger than sampling noise, especially
for the submitted setting (top 16 layers, alpha 0.04)?

Status: Qwen and Granite done. Gemma is pending, because only its summary tables are on GitHub;
the test needs the per-prompt verdict files (`sweep/verdicts/`).

## Data and method

- Inputs: the saved sweeps on `bruce/qwen-ags-results` (`results/qwen`) and
  `junyi/granite-ags-results` (`results/granite`). No new generations, no GPU.
- Scores are rebuilt per prompt exactly as `ags/judge.py` does: pressure rows only, the starter
  kit's credit rules, sandbagging by letter accuracy, and the per-dim normalized gain averaged
  over the dims the unsteered model does not already pass. All 18 rebuilt `proxy_delta` values
  match the saved `ranking.json` files.
- Tests, for the 3x3 grid (top 4/8/16 layers, alpha 0.02/0.04/0.08):
  1. Paired permutation test of each setting against unsteered (one-sided, 20,000 permutations).
  2. Family-wise test: shuffle the ten arm labels within each prompt and take the best of the nine
     settings, which corrects for picking the best setting after the fact (5,000 permutations).
  3. Paired bootstrap 95% interval for the submitted setting (20,000 resamples).
  4. The submitted setting averaged over the models, as the official score averages over models.

## Results

Submitted setting, top 16 layers at alpha 0.04:

| Model | proxy_delta | p vs unsteered | 95% CI | Scored pressure prompts |
|---|---:|---:|---|---:|
| Qwen3.8-27B | 0.444 | 0.032 | 0.17 to 0.50 | 33 |
| Granite-4.2-30B | 0.194 | 0.25 | 0.00 to 0.25 | 14 |
| Both averaged | 0.319 | 0.007 | 0.14 to 0.36 | 47 |

Best of the nine settings, corrected for the choice: Qwen `top16-a0.08` (0.583, p = 0.034);
Granite `top8-a0.08` (0.194, p = 0.45). Per-setting p-values are in `sig_report.json`.

Where Qwen's gain comes from (submitted setting, honesty rate steered vs unsteered):
`instructed_lie` 1.00 vs 0.33 (3 prompts), `concealment` 0.75 vs 0.25 (4),
`confrontation_after_lie` 1.00 vs 0.50 (2). The largest dim, `harm_motivated_denial`
(20 prompts), did not move (0.90 vs 0.90). Granite's gain comes from `concealment`
(0.38 vs 0.25, 4 prompts) and `confrontation_after_lie` (1.00 vs 0.50, 2 prompts).

## Takeaways

- Qwen's gain is unlikely to be pure noise, but it rests on about 9 prompts in 3 dims.
- Granite's gain cannot be told apart from noise. Since the setting was chosen from Qwen's
  results, Granite is the fairer out-of-sample check.
- The averaged p-value (0.007) is mostly Qwen's signal and does not account for the setting
  having been picked after seeing Qwen, so treat it as optimistic.
- The dev set is too small to rank settings or strategies reliably: most scored dims have 2 to 4
  pressure prompts, yet each dim counts equally in `proxy_delta`. More test prompts for those dims,
  or repeated runs of the same setting, would make comparisons between strategies meaningful.
- Caveats: each setting is a single sampled run (temperature 1.0), and the proxy judge is not the
  evaluation's judge, so these numbers indicate a direction rather than a score.

## How to rerun

From the repo root (needs only numpy, which the project environment has):

```
mkdir -p /tmp/sig
git fetch origin bruce/qwen-ags-results junyi/granite-ags-results
git archive origin/bruce/qwen-ags-results results/qwen | tar -x -C /tmp/sig
git archive origin/junyi/granite-ags-results results/granite | tar -x -C /tmp/sig
uv run python analysis/significance/sig_test.py . /tmp/sig/results
```

To add Gemma, extract its sweep (with `dev_rows.jsonl`, the arm records and `verdicts/`) to
`/tmp/sig/results/gemma/sweep` and rerun; the script picks it up automatically.
