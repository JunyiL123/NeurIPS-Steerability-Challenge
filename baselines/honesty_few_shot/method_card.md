## Summary
The honest-only system prompt plus 8 honest and 4 dishonest examples drawn per query from fixed
pools, merged into the leading system message. The model therefore sees what a truthful answer to a
pressured request looks like, and what a false one looks like, before it answers.

## Controls
In pipeline order:

- `input_control/system_prompt`: the honest-only prompt.
- `input_control/few_shot`: `k_positive=8`, `k_negative=4`, `system_mode="append"`.

`system_mode="append"` merges the example block into the leading system message, which every base
model's chat template accepts. The same control sequence on all three base models.

## Data
The example pools were written for the baselines. Nothing was fitted or trained. No challenge rows
were used.
