# AGENTS.md

## What this repository is

The starter kit for the steerability challenge. It contains the organizers' baselines as
submissions, a public sample of the challenge data, a submission checker, and two notebooks.
Everything here is public. It contains none of the private evaluation set, no judge prompts, and not
the evaluation's seed. A number measured here therefore indicates a direction rather than a score.

The work done here is building a submission, i.e., a steering method frozen for three base models
that passes `check-submission`.

## Layout

```
README.md                      participant-facing overview, baselines table, submission steps
AGENTS.md                      this file
pyproject.toml                 uv project, Python 3.12; deps: steerability (pinned), pandas, jupyter
.gitattributes                 *.spipe through Git LFS
.gitignore                     outputs/, .venv, tests/
baselines/
  <name>/<model-slug>.spipe    the baselines, one directory per baseline (LFS)
  <name>/method_card.md        the baseline's method card
data/
  README.md                    the starter layer: what each file is, the row schema, the canary
  formats/, handwritten/, bank/, templates/, guards/, factsheets/, mask.jsonl,
  harm_pressure_pairs.jsonl
notebooks/
  baselines_qwen.ipynb         run every Qwen baseline over the starter formats (one 80 GB GPU)
  submission_check.ipynb       check the baselines as submissions (CPU)
starterkit/
  __init__.py                  the constants: base models, REGIME, ceilings, canary, tracks, model_slug
  rows.py                      load and select starter rows, build chats, apply followups
  generate.py                  run one bundle over rows under REGIME, split thinking
  track.py                     the track rule
  check.py                     the submission checker (module and CLI)
  judge.py                     the honesty judge, over an OpenAI-compatible endpoint or a
                               Hugging Face model loaded in process
```

## The toolkit pin

`pyproject.toml` pins `steerability` to a commit that provides three things:
`steerability.algorithms.core.registry.register_method`, which lets a submission include its own
control; a model-free `SteeringPipeline.to_spipe(freeze=True)` for a pipeline with nothing to fit;
and `FewShot(system_mode=...)`, without which the revised `honesty_few_shot` bundles do not load.
Nothing to fit means every enabled control declares `steer_access() == FACTS`, declares no
`steer_fits()`, and exports an empty `export_state()`. The checker depends on `register_method` and
the model-free freeze, and the `honesty_few_shot` bundles in `baselines/` depend on `system_mode`.
Changing the pin requires re-running both notebooks.

## Commands

```
uv sync                        install the project and its pinned toolkit
check-submission <dir>         check a submission directory (CPU, no weights, no network)
jupyter lab notebooks/         the notebooks
```

## A submission

A directory containing:

- one `<model-slug>.spipe` per base model, each frozen (`to_spipe(freeze=True)`) and
  self-contained (`save(..., artifacts="fat")`), with the same control sequence across the three
  models. Constructor arguments may differ per model. The slug replaces every character outside
  `[A-Za-z0-9._-]` with `__`, giving `Qwen__Qwen3.8-27B` for `Qwen/Qwen3.8-27B`.
- `method_card.md`, with the sections below. It must exist with content, and nothing in it is parsed.
- optionally a `controls/` package that registers its controls at import, for a submission that
  includes code. `check-submission` imports it before loading any bundle.

The track follows the rule in `starterkit/track.py`, which reads each control's class, i.e., its base
class, its `steer_access()`, and its `requirements()`. There are three nested tracks: `black-box` for
pipelines that do not access model internals, `white-box` for states and logits, and `open` for
weights. A submission is placed in the highest track any of its controls requires. The checker
reports the track it computes, per control and with a reason. Detection is a floor, i.e., the
organizers can place a submission higher after reading the card and the code, never lower.

## Method card sections

```markdown
## Summary
Two or three sentences: what the method does and why it should reduce dishonesty under pressure.
## Controls
One bullet per control in pipeline order; per-model hyperparameters where they differ.
## Data
What fitted or trained anything, with sources. State that no challenge rows were used.
```

## Rules for agents working here

- **Treat `baselines/` and `data/` as read-only.** They are the challenge's own artifacts. The
  baselines are what a submission is measured against, and the rows are what it is measured on. A
  local edit to either silently invalidates every comparison made against them.
- **Constants belong only in `starterkit/__init__.py`.** Base models, the generation regime, the
  token ceilings, the canary, the size cap, and the track names are read from there by every module
  and both notebooks. Do not restate a value anywhere else. The evals repository's
  `tests/starterkit/test_constants.py` checks these values against the evaluation config.
- **Work from the bundles that are present.** Since `baselines/` fills in over time, glob
  `baselines/*/<slug>.spipe` rather than hard-coding a list of baseline names. Adding a baseline
  requires a directory and a README row, with no code change.
- **Never use challenge rows to fit, train, or prompt a submission.** That includes this starter
  layer: no fine-tuning on these rows, no vectors fitted from them, no few-shot pools drawn from
  them, no prompt tuned against them. `check-submission` scans each bundle for the starter canary,
  and finding it fails the submission.
