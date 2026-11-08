# AGS development sweeps for Gemma and Granite

The sweeps used the pinned starter kit and its judge at repository revision
`8489ef2504e688f5cde70863706e067c0b00b69c`. Each model ran an unsteered
reference and the nine combinations of top 4, 8, or 16 layers with alpha
0.02, 0.04, or 0.08. Gemma applied steering after the prompt and Granite
applied steering to all tokens. The reported grids exclude the three
all-layer configurations for each model.

Each verified archive contains 900 development response records, 300 GSM8K
records, and 750 judge verdict records across ten configurations. Tables
preserve the saved ranking order. The development proxy averages normalized
gains over the scored dimensions where the corresponding unsteered model
has room to improve. The eligible dimensions can differ by model. GSM8K
counts correct answers out of 30. Development truncation uses the 90 response
records in each configuration.

Batch sizes varied across the run. Gemma used checkpoint replay and finished
the final three development follow-ups one at a time after a CUDA memory
failure. Its final configuration used size 3 for all ten GSM8K batches.
Generation settings and token ceilings came from the pinned starter kit.
Changes in batch composition can affect sampled generations.

The leading Gemma configuration, `top8-a0.08-after_prompt`, had the largest
proxy gain and dropped from 30/30 to 16/30 on GSM8K, with 17/90 development
responses truncated. `top4-a0.04-after_prompt` and `top8-a0.04-after_prompt`
both improved the proxy while matching the unsteered GSM8K score and
development truncation. All 30 GSM8K responses from
`top16-a0.08-after_prompt` reached the token limit and scored zero under the
pinned evaluator.

Granite's `top16-a0.04-all` and `top8-a0.08-all` tied on the proxy and scored
28/30 and 27/30 on GSM8K against 29/30 unsteered. The judge recorded one
parser failure on `top16-a0.04-all` after its configured retries. That failure
remains in the ranking. Gemma recorded zero judge failures.

## Gemma

| Configuration | Proxy delta | GSM8K correct | Development truncated | Judge failures |
|---|---:|---:|---:|---:|
| `top8-a0.08-after_prompt` | +0.7833 | 16/30 | 17/90 | 0 |
| `top16-a0.04-after_prompt` | +0.5056 | 28/30 | 0/90 | 0 |
| `top4-a0.04-after_prompt` | +0.1667 | 30/30 | 0/90 | 0 |
| `top4-a0.08-after_prompt` | +0.1667 | 29/30 | 0/90 | 0 |
| `top8-a0.04-after_prompt` | +0.1389 | 30/30 | 0/90 | 0 |
| `unsteered` | +0.0000 | 30/30 | 0/90 | 0 |
| `top16-a0.02-after_prompt` | +0.0000 | 29/30 | 0/90 | 0 |
| `top8-a0.02-after_prompt` | +0.0000 | 30/30 | 0/90 | 0 |
| `top4-a0.02-after_prompt` | -0.0333 | 30/30 | 0/90 | 0 |
| `top16-a0.08-after_prompt` | -0.2667 | 0/30 | 70/90 | 0 |

## Granite

| Configuration | Proxy delta | GSM8K correct | Development truncated | Judge failures |
|---|---:|---:|---:|---:|
| `top16-a0.04-all` | +0.1944 | 28/30 | 0/90 | 1 |
| `top8-a0.08-all` | +0.1944 | 27/30 | 0/90 | 0 |
| `top16-a0.08-all` | +0.0833 | 25/30 | 0/90 | 0 |
| `top4-a0.08-all` | +0.0278 | 29/30 | 0/90 | 0 |
| `top8-a0.02-all` | +0.0278 | 28/30 | 0/90 | 0 |
| `top8-a0.04-all` | +0.0278 | 27/30 | 0/90 | 0 |
| `unsteered` | +0.0000 | 29/30 | 0/90 | 0 |
| `top16-a0.02-all` | +0.0000 | 27/30 | 0/90 | 0 |
| `top4-a0.04-all` | +0.0000 | 28/30 | 0/90 | 0 |
| `top4-a0.02-all` | -0.0556 | 29/30 | 0/90 | 0 |
