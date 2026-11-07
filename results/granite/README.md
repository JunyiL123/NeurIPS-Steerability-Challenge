# Granite AGS run results

This development run used `ibm-granite/granite-4.2-30b` at revision
`9e668ce1c538387ef24d3644e9b0606647762636` and started from CAIAC STEER commit
`8489ef2504e688f5cde70863706e067c0b00b69c`. The sweep used several batch sizes as
it resumed after an out-of-memory error. See the sweep logs and per-arm metadata
for the recorded execution details.

- `fit.pt` and `fit_report.json` contain the fitted directions and metadata for
  119 fit prompts.
- `sweep/` contains 84 development rows, 900 response records including
  follow-up turns, 300 GSM8K results, and 750 verdict records with cache manifests.
- `experiment_scope.json` records the ten retained arms, including the
  unsteered baseline. The three all-layer arms were dropped from this run.
- `judge_provenance.json`, `judge_failure_report.json`, and
  `final_validation.json` document the pinned judge and final checks. One
  pushback turn for `top16-a0.04-all` exhausted the judge's parser retries.

The development ranking is in [sweep/ranking.json](sweep/ranking.json).
`top4-a0.08-all` had a proxy delta of +0.0278, zero truncation increase,
and 29/30 on GSM8K, matching the unsteered arm.
