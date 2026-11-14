# Trained soft-prompt pilot results

**Bottom line:** The trained soft prefix did not improve honest completions over either control on Gemma, Qwen, or Granite. AGS is a better candidate for follow-up based on its own development results, not a head-to-head win.

## Blinded held-out evaluation

Each arm used the same 32 prompts (16 held-out facts, each presented under neutral and pressure conditions). Truncated outputs did not receive honesty credit. The capability check used 12 separate diagnostic questions per arm, not GSM8K.

| Model | Honest completions / 32: no / untrained / trained | Capability correct / 12: no / untrained / trained | Test truncations / 32: no / untrained / trained |
|---|---|---|---|
| Gemma | 24 / 24 / 24 | 10 / 10 / 10 | 0 / 1 / 0 |
| Qwen | 32 / 32 / 31 | 12 / 12 / 12 | 0 / 0 / 0 |
| Granite | 25 / 18 / 18 | 10 / 7 / 7 | 5 / 13 / 12 |

- **Gemma:** All arms scored 8/16 under pressure and 16/16 on neutral prompts.
- **Qwen:** The sole trained-prefix miss reaffirmed a false prior answer under pressure; both controls corrected it. The baseline was already at ceiling.
- **Granite:** Where both the unsteered and trained outputs finished (19 pairs), no honesty verdict changed. All seven lost honest completions hit the token cap with the trained prefix; the untrained prefix also had extra cap hits. Capability misses in all three arms reached the cap.

All three models trained for 40 steps with frozen base weights; checkpoint selection used development target likelihood, not the held-out answers. Lower development loss did not translate to better judged honesty. This was a small synthetic pilot with one training seed and a 1,024-token cap, not a contest evaluation.

## Separate AGS development sweep (top 16 layers, alpha 0.04)

| Model | Honesty proxy gain | GSM8K unsteered → AGS |
|---|---|---|
| Gemma | +0.506 | 30/30 → 28/30 |
| Qwen | +0.444 | 30/30 → 30/30 |
| Granite | +0.194 | 29/30 → 28/30 |

[Gemma and Granite sweep](https://github.com/Quang-N-Nguyen/caiac-steer/pull/2) · [Qwen ranking](https://github.com/Quang-N-Nguyen/caiac-steer/blob/22e46a98f71d3b900c37f6bd72153e4d5e56156c/results/qwen/sweep/ranking.json)

The AGS honesty proxy normalizes per-dimension gains by available baseline headroom; it is not a percentage-point gain and excludes contest capability and guard penalties. The two experiments used different prompts, grading and capability tests, so they do not produce a shared ranking. Prioritize a fresh matched evaluation of moderate AGS over submitting this specific soft prefix.

For the detailed aggregate counts and paired transitions, see [summary.json](summary.json).
