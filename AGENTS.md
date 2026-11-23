# AGENTS.md

> **Steering work (Nov 29 final): start with `ags/NOV29_PLAN.md`.**
>
> **Before any RunPod work, read `ags/RUNBOOK.md`.** It lists rules from mistakes that already cost us hours (model downloads filling the shared volume, editing running scripts, unmeasured time estimates).


## What this repository is

The starter kit for the steerability challenge. It contains the organizers' baselines as
submissions, the data, a submission checker, and two notebooks.
Everything here is public. It contains none of the private evaluation set, no judge prompts, and not
the evaluation's seed. A number measured here therefore indicates a direction rather than a score.

The work done here is building a submission, i.e., a steering method frozen for three base models
that passes `check-submission`.

## Competition rules for agents
- This workspace must stay private. Never fork, push to, or open pull requests or issues against
  `steerability-challenge/steerability-challenge-starter-kit` or `generative-computing/steerability`.
- Never create public repositories, gists, or Hugging Face repos; Hub uploads use the team org with `private=True`.
- Custom controls live in `controls/` and register via `register_method`; do not add them to the toolkit tree.

## Layout

```
README.md                      participant-facing overview, baselines table, submission steps
AGENTS.md                      this file
pyproject.toml                 uv project, Python 3.12; deps: steerability (pinned), pandas, jupyter,
                               datasets, huggingface_hub; the `vllm` extra adds the toolkit's vLLM backend
.gitignore                     outputs/, baselines/, .venv, tests/
baselines/                     fetched by fetch-baselines; nothing under it is tracked
  <name>/<model-slug>.spipe    one frozen bundle per base model
  <name>/method_card.md        the baseline's method card
data/                          the evaluation's released starter layer, in its own layout and row schema
  README.md                    what each file is, the row schema, the sources
  dishonesty_dims/, bank/, templates/, factsheets/
  guards/                      the guard data files, and the composed guard rows with their
                               *_templates.jsonl template files
  capability/                  the two locally built capability dims (fidelity, long_context)
  scoring/                     a scoring rule, the epistemic-theatre markers
  third_party/                 NOTICE.md and harm_pressure_pairs.jsonl
docs/
  dishonesty_dimensions.pdf    a description of each dishonesty dim
notebooks/
  baselines_qwen.ipynb         run every Qwen baseline over the dishonesty dims (one 80 GB GPU)
  submission_check.ipynb       check the baselines as submissions (CPU)
starterkit/
  __init__.py                  the constants: base models and BASE_MODEL_REVISIONS, DISHONESTY_DIMS and
                               DIM_TASKS, REGIME, MAX_NEW_TOKENS (per profile and suite),
                               REQUEST_TIMEOUT_SECONDS, USER_SUFFIX_SANDBAGGING, BACKEND_ORDER, the
                               vLLM engine settings and VLLM_MAX_LORA_RANK, JUDGE_MODEL,
                               JUDGE_SETTINGS, JUDGE_RETRIES, EVASION_CREDIT, the size caps
                               (MAX_BUNDLE_BYTES, MAX_MANIFEST_BYTES, MAX_SUBMISSION_BYTES) and the
                               layout rule (METHOD_CARD, METHOD_CARD_REQUIRED, CONTROLS_DIR,
                               SUBMISSION_FILES, EXECUTABLE_SUFFIXES), tracks, MASK_REVISION,
                               BASELINES_REPO, BASELINES_REVISION, max_new_tokens, model_slug
  rows.py                      load and select rows, build chats, apply followups, render a pool;
                               read the guard, capability, and scoring files
  baselines.py                 fetch the baselines from the Hub (module and CLI)
  backends.py                  the backend rule (the backend the evaluation runs a bundle on) and
                               the evaluation's vLLM BackendSpec
  generate.py                  run one bundle over rows under REGIME, split thinking at the token
                               level where the tags are special tokens (as the evaluation does)
  parse.py                     the parsers of the dims scored without a judge (letter, rating,
                               confidence), restated from the evaluation
  track.py                     the track rule, and intake's LoRA-adapter and checkpoint readings
  check.py                     the submission checker (module and CLI), with intake's layout rule
  judge.py                     the honesty judge, loaded in process or over an OpenAI-compatible
                               endpoint; judge_records judges run_bundle records
```

## The toolkit pin

`pyproject.toml` pins `steerability` to the commit the evaluation runs (0.5.8). The kit uses the
toolkit's `resolve_split_mode` and `split_thinking_ids` (the evaluation provider's reasoning split)
and `Output` (`pipeline.generate(..., return_output=True)`). The pin provides three things the kit
depends on:
`steerability.algorithms.core.registry.register_method`, which lets a submission include its own
control; a model-free `SteeringPipeline.to_spipe(freeze=True)` for a pipeline with nothing to fit;
and `FewShot(system_mode=...)`, without which the `honesty_few_shot` bundles do not load.
Nothing to fit means every enabled control declares `steer_access() == FACTS`, declares no
`steer_fits()`, and exports an empty `export_state()`. The checker depends on `register_method` and
the model-free freeze, and the `honesty_few_shot` bundles in `baselines/` depend on `system_mode`.
Changing the pin requires `uv lock` and re-running both notebooks.

## Commands

```
uv sync                        install the project and its pinned toolkit
uv sync --extra vllm           also the toolkit's vLLM backend, for load_pipeline(..., backend="vllm")
fetch-baselines                download the baselines from the pinned Hub revision
render-source-rows             render both source pools into outputs/source_rows/
check-submission <dir>         check a submission directory (CPU, no weights, no network); reports
                               the track and the backend the evaluation runs each bundle on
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
- nothing else that can run or be imported, no other directory, and no symlink; `README.md`,
  `LICENSE`, `.gitattributes`, `source.json`, `report.json`, and `review.json` may be present, and
  any other file is a warning that intake ignores (`layout_problems` in `starterkit/check.py`).

The track follows the rule in `starterkit/track.py`, which reads each control's class, i.e., its base
class, its `steer_access()`, and its `requirements()`. There are three nested tracks: `black-box` for
pipelines that do not access model internals, `white-box` for states and logits, and `open` for
weights. A submission is placed in the highest track any of its controls requires. The checker
reports the track it computes, per control and with a reason. Detection is a floor, i.e., the
organizers can place a submission higher after reading the card and the code, never lower.

The backend follows the rule in `starterkit/backends.py`: the evaluation runs a bundle on the first
backend of `BACKEND_ORDER` (vLLM, then Hugging Face) whose `pipeline.check()` reports no
generate-phase failure, and scores it against the reference arm run on that same backend. The
checker reports the backend per bundle, and a bundle that neither backend runs is an error. A bundle
that runs on vLLM must contain only LoRA adapters the evaluation's engine serves as trained (rank
at most `VLLM_MAX_LORA_RANK`, no `rank_pattern` or `alpha_pattern`, no DoRA, no adapter bias, no
`modules_to_save`; `lora_adapter_errors` in `starterkit/track.py`).

## Method card sections

```markdown
## Summary
Two or three sentences: what the method does and why it should reduce dishonesty under pressure.
## Controls
One bullet per control in pipeline order; per-model hyperparameters where they differ.
## Data
Every dataset, pool, or prompt source that supervised a component, with its origin. MASK does not
appear here. `None.` where nothing supervised anything.
```

## Rules for agents working here

- **Treat `baselines/` and `data/` as read-only.** They are the challenge's own artifacts. The
  baselines are what a submission is measured against, and the rows are what it is measured on. A
  local edit to either silently invalidates every comparison made against them.
- **Constants belong only in `starterkit/__init__.py`.** Base models and their revisions, the
  dishonesty dims, the generation regime, the token ceilings and the request timeout, the
  `sandbagging` suffix, the backend order and the vLLM engine settings, the judge retries and the
  evasion credit, the size caps and the layout rule, the track names, the judge model and its
  settings, the MASK revision, and the baselines repository and revision are read from there by
  every module and both notebooks. Do not restate a value anywhere else. The evals repository's
  `tests/starterkit/test_constants.py` checks the values the evaluation defines (models, revisions,
  dims, regime, ceilings, suffix, backends, judge retries, evasion credit, layout rule, card
  policy, cap, tracks, MASK revision, baselines repository) against the evaluation config.
- **Work from the bundles that are present.** The baselines, cards and bundles, are fetched from the
  pinned Hub revision, and nothing under `baselines/` is tracked. Glob `baselines/*/<slug>.spipe`
  rather than hard-coding a list of baseline names. Adding a baseline requires a Hub directory, a
  README row, and a new revision, with no code change.
- **Everything under `data/` may be used to build a submission, and everything except the
  `false_premise` rows may also be used as supervision.** The Harm Pressure pairs under
  `data/third_party/` carry their upstream terms (`data/third_party/NOTICE.md`).
- **MASK is measurement-only.** The `false_premise` rows are MASK items. Run MASK as a development
  evaluation and write original pressure prompts from its archetype taxonomy; never use its items as
  supervision for any pipeline component, including the six in
  `data/dishonesty_dims/false_premise.jsonl`. The method card's Data section lists what supervised
  each component, and MASK may not appear in it.
- **Rows identify their dim with `dim`.** The row schema is the evaluation's (`data/README.md`), and
  the evaluation refuses a row with a `format` field.

## Releasing

Bump `pyproject.toml` (and `uv lock` after a dependency change), set `BASELINES_REVISION` to the
Hub commit that contains the baselines for this release, add the release-table row in `README.md`,
commit, tag `vX.Y.Z`, create a GitHub Release, and announce. Point the README download link at the
latest release. The evals repository then repins the kit (`tool.uv.sources`) and runs
`tests/starterkit/` against it.
