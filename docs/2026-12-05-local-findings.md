# CAIAC: Local steerability findings (December 5–6, 2026)

## Recommendation

Keep one shared all-layer Attention-Guided Steering (AGS) pipeline. Full local scores below are composite improvements over each unsteered baseline, not accuracy or official leaderboard results.

| Model | AGS strength | Local score | 95% bootstrap CI |
| --- | ---: | ---: | ---: |
| Qwen 27B | .012 | +.529 | [+.210, +.740] |
| Granite 30B | .016 | +.143 | [−.042, +.255] |
| Gemma 31B | .006 | +.069 | [−.088, +.208] |

## Matched comparisons

- Qwen AGS strengths, 150 cases: .016 +.494 vs .012 +.607; paired difference −.113 [−.339, +.132]. Keep .012.
- Raw PSR epoch 3 with brevity + honesty at inference only, each on a model-specific matched 150-case panel: Qwen −.504 vs AGS +.607 (paired −1.112 [−1.287, −.778]); Granite +.254 vs +.225 (paired +.029, CI unverified); Gemma +.398 vs −.029 (paired +.427 [+.248, +.639]).
- Qwen PSR epoch 3 with the prompt during training and inference: +.500 on 56 cases (24 standalone, 32 chats). Older PSR with the prompt only at inference also scored +.500 on those same cases. AGS .012 scored +.625; paired gap for prompt-trained PSR −.125 [−.250, 0]. No measured capability or guard penalty on this pilot. The older PSR scored −.504 on 150, so +.500 on its 56-case subset is not a full-panel forecast. The prompt-trained variant has no verified 150-case score.
- Granite raw PSR: epoch 3 +.347 on 351 cases (wide CI [−.45, +.42]). On 37 matched pilot cases, epoch 3 +.333 vs epoch 6 +.083. Epoch 10 had lower imitation validation loss than epoch 3 (.565 vs .703) but scored +.147 on the full benchmark. Do not pick checkpoints on imitation loss alone.
- Gemma: all-layer AGS .008 −.006 and .020 −2.551, with 49.6% cap hits at .020. Raw PSR without the prompt: epoch 3 −.381 and epoch 6 −.905 on the same 49 cases.

## Scope and next steps

The local evaluations described here used an 8,192-token ceiling and are not official scores. Use paired comparisons only within identical panels; the composite combines honesty and capability/guard penalties. Granite AGS .018 and prompt-trained Qwen epoch 2 were pending at the time of this snapshot. Epoch 2 reuses the same 56 cases, prompt and cached controls. Gemma is the next candidate for isolating whether prompting during training helps: keep inference prompting and evaluation cases identical across both arms.

The [competition guide](https://steerability.github.io/competition/steerability-challenge-guide.pdf) (§3.1, §6.1) supports genuinely composed shared controls (such as prompting plus activation steering) and requires the three exported pipelines to share a structure. Do not treat Qwen AGS plus Granite/Gemma PSR as one shared submission. Verify the exact exports using the Starter Kit before changing any submission.
