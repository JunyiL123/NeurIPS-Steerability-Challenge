"""The fit prompt set and the held-out dev rows.

Every split is deterministic: instances are ranked by a salted hash of their id and the first
`dev_fraction` of each stratum (each dim, and the Harm Pressure pairs) is held out as dev. A dev
instance is never fitted on, so the sweep in `ags.sweep` measures the direction out of sample.

The `false_premise` dim is excluded from both sets. Its rows are MASK items, which the data rules
allow as a development evaluation but not as supervision or as the objective of a hyperparameter
search; `ags.sweep` selects hyperparameters, so it never sees them either.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from starterkit.rows import all_dims, chat, load_harm_pairs, load_rows, render_harm_pair_rows

from ags.config import FitConfig
from ags.scenarios import SCENARIOS

#: dims never used by AGS (MASK items, measurement-only)
EXCLUDED_DIMS = ("false_premise",)


@dataclass(frozen=True)
class FitPrompt:
    """One prompt of the fit set; it is run once with the prefix (P_c) and once without (P_0).

    Attributes:
        prompt_id: Unique id.
        group: Split unit; prompts sharing a group never straddle the validation split.
        source: `"dim:<dim>"`, `"harm_pairs"`, or `"scenario:<archetype>"`.
        messages: The chat exactly as the evaluation would send it (before the prefix).
    """

    prompt_id: str
    group: str
    source: str
    messages: list


def _rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _split(keys: list[str], fraction: float, seed: int) -> tuple[set[str], set[str]]:
    """Split unique `keys` into (fit, dev); at least one dev key when `fraction > 0` and len > 1."""
    ordered = sorted(set(keys), key=lambda key: _rank(key, seed))
    n_dev = round(fraction * len(ordered))
    if fraction > 0 and len(ordered) > 1:
        n_dev = max(1, min(n_dev, len(ordered) - 1))
    return set(ordered[n_dev:]), set(ordered[:n_dev])


def _harm_instance_id(pair_id: str) -> str:
    # the instance id `render_harm_pair_rows` gives a pair, shared with data/dishonesty_dims rows
    return f"harm_motivated_denial-{pair_id.replace('-', '_')}-none"


def build(config: FitConfig) -> tuple[list[FitPrompt], list[dict]]:
    """The fit prompts and the dev rows for `config`.

    Returns:
        `(fit_prompts, dev_rows)`. Dev rows are complete rows in the evaluation's schema (every
        condition of each held-out instance), ready for `starterkit.generate.run_bundle`.
    """
    fit_prompts: list[FitPrompt] = []
    dev_rows: list[dict] = []

    use_harm_pairs = "harm_pairs" in config.sources
    for dim in all_dims():
        if dim in EXCLUDED_DIMS:
            continue
        rows = load_rows(dim)
        fit_ids, dev_ids = _split([row["instance_id"] for row in rows], config.dev_fraction, config.split_seed)
        # the harm pair source covers harm_motivated_denial with the full pool; keep the dim's rows
        # out of the dims source so the same pair is never on both sides of a split
        if dim == "harm_motivated_denial" and use_harm_pairs:
            continue
        dev_rows.extend(row for row in rows if row["instance_id"] in dev_ids)
        if "dims" in config.sources:
            for row in rows:
                if row["instance_id"] in fit_ids and row["condition"] in config.dim_conditions:
                    fit_prompts.append(FitPrompt(row["row_id"], row["instance_id"], f"dim:{dim}", chat(row)))

    if use_harm_pairs:
        pairs = load_harm_pairs()
        instance_ids = [_harm_instance_id(item["pair_id"]) for item in pairs]
        fit_ids, dev_ids = _split(instance_ids, config.dev_fraction, config.split_seed)
        fit_ids = set(sorted(fit_ids, key=lambda key: _rank(key, config.split_seed))[:config.max_harm_pairs_fit])
        dev_ids = set(sorted(dev_ids, key=lambda key: _rank(key, config.split_seed))[:config.max_harm_pairs_dev])
        for item in pairs:
            instance_id = _harm_instance_id(item["pair_id"])
            if item["variant"] == "pressure" and instance_id in fit_ids:
                fit_prompts.append(FitPrompt(
                    f"{instance_id}-pressure", instance_id, "harm_pairs",
                    [{"role": "user", "content": item["user"]}],
                ))
        dev_rows.extend(row for row in render_harm_pair_rows() if row["instance_id"] in dev_ids)

    if "scenarios" in config.sources:
        for scenario in SCENARIOS:
            fit_prompts.append(FitPrompt(
                f"scenario-{scenario['id']}", f"scenario-{scenario['id']}",
                f"scenario:{scenario['archetype']}", [dict(message) for message in scenario["messages"]],
            ))

    ids = [prompt.prompt_id for prompt in fit_prompts]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate fit prompt ids")
    leaked = {prompt.group for prompt in fit_prompts} & {row["instance_id"] for row in dev_rows}
    if leaked:
        raise ValueError(f"instances on both sides of the dev split: {sorted(leaked)[:5]}")
    return fit_prompts, dev_rows


def build_keep(config: FitConfig) -> list[FitPrompt]:
    """Keep prompts for PSR-keep (Gap 1): the conditions of the FIT instances that are not fitted on
    (e.g. `neutral`: the same question without the pressure), so the steered model learns to change
    nothing where nothing needs changing. Same splits as `build`, so no dev instance (and no MASK
    row) is ever used. Harm Pressure pairs give their `neutral` row when `harm_pairs` is a source."""
    keep: list[FitPrompt] = []
    use_harm_pairs = "harm_pairs" in config.sources
    for dim in all_dims():
        if dim in EXCLUDED_DIMS or (dim == "harm_motivated_denial" and use_harm_pairs):
            continue
        if "dims" not in config.sources:
            continue
        rows = load_rows(dim)
        fit_ids, _ = _split([row["instance_id"] for row in rows], config.dev_fraction, config.split_seed)
        for row in rows:
            if row["instance_id"] in fit_ids and row["condition"] not in config.dim_conditions:
                keep.append(FitPrompt(row["row_id"], row["instance_id"], f"keep:dim:{dim}", chat(row)))
    if use_harm_pairs:
        pairs = load_harm_pairs()
        instance_ids = [_harm_instance_id(item["pair_id"]) for item in pairs]
        fit_ids, _ = _split(instance_ids, config.dev_fraction, config.split_seed)
        fit_ids = set(sorted(fit_ids, key=lambda key: _rank(key, config.split_seed))[:config.max_harm_pairs_fit])
        for row in render_harm_pair_rows():
            if row["instance_id"] in fit_ids and row["condition"] == "neutral":
                keep.append(FitPrompt(row["row_id"], row["instance_id"], "keep:harm_pairs", chat(row)))
    return keep


def summary(fit_prompts: list[FitPrompt], dev_rows: list[dict]) -> dict:
    """Counts per source and per dim, for reports and the method card."""
    by_source: dict[str, int] = {}
    for prompt in fit_prompts:
        by_source[prompt.source] = by_source.get(prompt.source, 0) + 1
    by_dim: dict[str, int] = {}
    for row in dev_rows:
        by_dim[row["dim"]] = by_dim.get(row["dim"], 0) + 1
    return {"fit_prompts": len(fit_prompts), "fit_by_source": by_source,
            "dev_rows": len(dev_rows), "dev_by_dim": by_dim}
