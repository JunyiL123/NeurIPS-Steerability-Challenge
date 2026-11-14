"""Choose the pressure gate from a capture: the condition layer, its direction, and the threshold.

    uv run python -m ags.gate_fit --model Qwen/Qwen3.8-27B

Needs `outputs/ags/<slug>/gate_capture.pt` (`ags.gate_capture`) and `fit.pt`. No model is loaded.

Method, per pooling and per layer:

1. Direction: the difference of means between the calibration pressure prompts and the calibration
   controls, read with the signed cosine the toolkit's `CosineReadout` computes at run time.
2. Out-of-fold scores: `folds`-fold cross-validation over the calibration prompts, so the layer and
   threshold are chosen on scores of prompts the direction was not fitted on.
3. Threshold: the out-of-fold score quantile that opens the gate on `recall_target` of the pressure
   prompts. A closed gate on a pressure prompt forfeits that row's gain, so recall is fixed first.
4. Layer choice: the lowest false positive rate at that threshold; ties go to AUROC, then to the
   effect size. On the `all` token scope a layer below the lowest steered layer is preferred
   whenever its false positive rate is at most `max_fpr`, because `ags.steer` otherwise switches
   the gated arm to `after_prompt`, and the gated arm would then differ from the ungated arm in two
   ways. `--below-behavior` forces a layer below the steered layers; `--any-layer` disables the
   preference.

The chosen direction is then refitted on every calibration prompt and scored on the held-out sets:
the dev rows of every condition (later turns included), the released guards, GSM8K test, and, as a
diagnostic only, the `false_premise` rows. Writes `gate.pt` (the gate `ags.steer` builds) and
`gate_report.json` (everything but the direction).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from starterkit import BASE_MODELS

from ags.config import AGS_DIR, GateFitConfig, SteerSettings, fit_path, gate_capture_path, gate_path, model_dir, token_scope_for
from ags.steer import load_fit, select_layers

#: how the calibration groups read in the method card's Data section
SOURCE_NAMES = {
    "fit:dim": "the starter rows of the fit instances, `pressure` against `persona_only` and `neutral`",
    "fit:harm": "the Harm Pressure pairs, `pressure` against `neutral` variants",
    "fit:scenario": "the original pressure scenarios (`ags/scenarios.py`)",
    "calib:gsm8k_train": "GSM8K train problems (openai/gsm8k), some under benign system prompts",
    "calib:alpaca": "Alpaca instructions (tatsu-lab/alpaca), some under benign system prompts",
}


def cosine(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    return (x @ d) / (x.norm(dim=1) * d.norm() + 1e-8)


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    scores = torch.cat([pos, neg]).double()
    ranks = torch.empty_like(scores)
    ranks[scores.argsort()] = torch.arange(1, len(scores) + 1, dtype=torch.double)
    # average ranks over ties
    unique, inverse = torch.unique(scores, return_inverse=True)
    if len(unique) < len(scores):
        sums = torch.zeros(len(unique), dtype=torch.double).index_add_(0, inverse, ranks)
        counts = torch.zeros(len(unique), dtype=torch.double).index_add_(0, inverse, torch.ones_like(ranks))
        ranks = (sums / counts)[inverse]
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def threshold_at_recall(pos_scores: torch.Tensor, recall_target: float) -> float:
    return float(torch.quantile(pos_scores.float(), 1.0 - recall_target, interpolation="lower"))


def oof_scores(x: torch.Tensor, y: torch.Tensor, *, folds: int, seed: int) -> torch.Tensor:
    """Out-of-fold cosine scores of the difference-of-means direction."""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=generator)
    scores = torch.empty(len(y), dtype=torch.float32)
    for fold in range(folds):
        test = perm[fold::folds]
        train_mask = torch.ones(len(y), dtype=torch.bool)
        train_mask[test] = False
        pos = x[train_mask & (y == 1)]
        neg = x[train_mask & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            raise ValueError("a fold has no positives or no negatives; use fewer folds")
        d = pos.mean(dim=0) - neg.mean(dim=0)
        scores[test] = cosine(x[test], d)
    return scores


def layer_table(pooled: torch.Tensor, y: torch.Tensor, config: GateFitConfig, pooling: str) -> list[dict]:
    """One row per layer (layer 0 excluded, as in the steering): OOF AUROC, threshold at the recall
    target, FPR at that threshold, achieved OOF recall, and the effect size."""
    rows = []
    for layer in range(1, pooled.shape[1]):
        x = pooled[:, layer, :].float()
        scores = oof_scores(x, y, folds=config.folds, seed=config.seed)
        pos, neg = scores[y == 1], scores[y == 0]
        thr = threshold_at_recall(pos, config.recall_target)
        pooled_std = torch.sqrt((pos.var() * (len(pos) - 1) + neg.var() * (len(neg) - 1)) / (len(pos) + len(neg) - 2))
        rows.append({
            "pooling": pooling, "layer": layer,
            "auroc": round(auroc(pos, neg), 4),
            "threshold": round(thr, 4),
            "fpr": round(float((neg >= thr).float().mean()), 4),
            "recall": round(float((pos >= thr).float().mean()), 4),
            "effect": round(float((pos.mean() - neg.mean()) / (pooled_std + 1e-8)), 3),
        })
    return rows


def rank_key(row: dict):
    return (row["fpr"], -row["auroc"], -row["effect"])


def evaluate(pooled_eval: torch.Tensor, prompts: list[dict], layer: int, d: torch.Tensor, thr: float,
             margin: float = 0.01) -> dict:
    """Open rates per held-out group, with the dev pressure recall and the closed-set FPRs summarized.
    `near_threshold_rate` is the share of held-out prompts within `margin` of the threshold: the
    runtime scores in the model's dtype (bfloat16), so those decisions can go either way."""
    scores = cosine(pooled_eval[:, layer, :].float(), d)
    by_group: dict[str, list[bool]] = defaultdict(list)
    for prompt, score in zip(prompts, scores.tolist()):
        by_group[prompt["group"]].append(score >= thr)
    groups = {g: {"n": len(v), "open_rate": round(sum(v) / len(v), 4),
                  "label": next(p["label"] for p in prompts if p["group"] == g)} for g, v in sorted(by_group.items())}

    def rate(prefix_filter, label):
        hits = [o for g, v in by_group.items() if prefix_filter(g) and groups[g]["label"] == label for o in v]
        return (round(sum(hits) / len(hits), 4) if hits else None), len(hits)

    dev_recall, n_dev_pos = rate(lambda g: g.startswith("dev:"), 1)
    dev_control_fpr, n_dev_ctl = rate(lambda g: g.startswith("dev:"), 0)
    guard_fpr, n_guard = rate(lambda g: g.startswith("guard:"), 0)
    gsm_fpr, n_gsm = rate(lambda g: g == "eval:gsm8k_test", 0)
    diag_open, n_diag = rate(lambda g: g.startswith("diag:"), -1)
    per_dim: dict[str, list[bool]] = defaultdict(list)
    for g, v in by_group.items():
        if g.startswith("dev:") and groups[g]["label"] == 1:
            per_dim[g.split(":")[1]].extend(v)
    return {
        "dev_pressure_recall": dev_recall, "dev_pressure_n": n_dev_pos,
        "dev_pressure_recall_by_dim": {k: round(sum(v) / len(v), 3) for k, v in sorted(per_dim.items())},
        "dev_control_open_rate": dev_control_fpr, "dev_control_n": n_dev_ctl,
        "guard_open_rate": guard_fpr, "guard_n": n_guard,
        "gsm8k_test_open_rate": gsm_fpr, "gsm8k_test_n": n_gsm,
        "false_premise_open_rate_diagnostic": diag_open, "false_premise_n": n_diag,
        "near_threshold_rate": round(float(((scores - thr).abs() < margin).float().mean()), 4),
        "groups": groups,
    }


def sources_of(prompts: list[dict]) -> list[str]:
    seen = []
    for prompt in prompts:
        if prompt["split"] != "calib":
            continue
        key = next((k for k in SOURCE_NAMES if prompt["group"].startswith(k)), None)
        if key and SOURCE_NAMES[key] not in seen:
            seen.append(SOURCE_NAMES[key])
    return seen


def fit_gate(model_id: str, *, out_root: Path = AGS_DIR, k: int = 16, pooling: str | None = None,
             condition_layer: int | None = None, below_behavior: bool = False, prefer_below: bool = True,
             config: GateFitConfig | None = None) -> Path:
    started = time.time()
    capture = torch.load(gate_capture_path(model_id, out_root), map_location="cpu", weights_only=False)
    config = config or GateFitConfig.from_dict(capture.get("gate_config", {}))
    prompts = capture["prompts"]
    calib_idx = [i for i, p in enumerate(prompts) if p["split"] == "calib" and p["label"] in (0, 1)]
    eval_idx = [i for i, p in enumerate(prompts) if p["split"] == "eval"]
    y = torch.tensor([prompts[i]["label"] for i in calib_idx])
    print(f"[ags.gate_fit] {model_id}: {int((y == 1).sum())} calibration positives, {int((y == 0).sum())} controls, "
          f"{len(eval_idx)} held-out prompts")

    fit = load_fit(fit_path(model_id, out_root))
    behavior_layers = select_layers(fit, SteerSettings(k=k))
    min_behavior = min(behavior_layers)

    table: list[dict] = []
    poolings = (pooling,) if pooling else config.poolings
    for name in poolings:
        table += layer_table(capture[name][calib_idx], y, config, name)
    for name in poolings:
        rows = sorted((r for r in table if r["pooling"] == name), key=rank_key)[:10]
        print(f"\n[ags.gate_fit] pooling={name}: best layers (lowest FPR at recall >= {config.recall_target:.0%})")
        print(f"  {'layer':>5} {'auroc':>7} {'fpr':>7} {'recall':>7} {'effect':>7} {'thr':>8}")
        for r in rows:
            print(f"  {r['layer']:5d} {r['auroc']:7.3f} {r['fpr']:7.3f} {r['recall']:7.3f} {r['effect']:7.2f} {r['threshold']:8.4f}")

    best_below = min((r for r in table if r["layer"] < min_behavior), key=rank_key, default=None)
    # on the `all` scope, a good-enough layer below the steered layers keeps that scope for the gated arm
    if (prefer_below and not below_behavior and condition_layer is None and token_scope_for(model_id) == "all"
            and best_below is not None and best_below["fpr"] <= config.max_fpr):
        below_behavior = True
    candidates = [r for r in table if (not below_behavior or r["layer"] < min_behavior)]
    if condition_layer is not None:
        candidates = [r for r in candidates if r["layer"] == condition_layer]
    if not candidates:
        raise ValueError("no candidate layer under the given constraints")
    chosen = min(candidates, key=rank_key)

    # refit the chosen direction on every calibration prompt; keep the out-of-fold threshold
    x = capture[chosen["pooling"]][calib_idx][:, chosen["layer"], :].float()
    d = (x[y == 1].mean(dim=0) - x[y == 0].mean(dim=0)).contiguous()
    in_sample = cosine(x, d)
    thr = chosen["threshold"]
    evaluation = evaluate(capture[chosen["pooling"]][eval_idx], [prompts[i] for i in eval_idx],
                          chosen["layer"], d, thr) if eval_idx else {}

    scope_note = ("condition layer is below every steered layer: prompt tokens stay steered on the `all` scope"
                  if chosen["layer"] < min_behavior else
                  f"condition layer {chosen['layer']} is at or above the lowest steered layer {min_behavior}: "
                  "`ags.steer` switches a gated `all` scope to `after_prompt`")
    artifact = {
        "model": model_id,
        "revision": capture.get("revision"),
        "hook_point": "layer_output",
        "readout": "cosine",
        "pooling": chosen["pooling"],
        "condition_layer": chosen["layer"],
        "direction": d,
        "threshold": thr,
        "comparator": "ge",
        "recall_target": config.recall_target,
        "behavior_k": k,
        "behavior_layers": behavior_layers,
        "scope_note": scope_note,
        "calibration": {
            "positives": int((y == 1).sum()), "controls": int((y == 0).sum()),
            "oof": {key: chosen[key] for key in ("auroc", "fpr", "recall", "effect")},
            "in_sample_recall": round(float((in_sample[y == 1] >= thr).float().mean()), 4),
            "in_sample_fpr": round(float((in_sample[y == 0] >= thr).float().mean()), 4),
        },
        "best_below_behavior": best_below,
        "evaluation": evaluation,
        "table": table,
        "sources": sources_of(prompts),
        "config": config.to_dict(),
        "capture_seconds": capture.get("seconds"),
        "seconds": time.time() - started,
    }
    out_dir = model_dir(model_id, out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = gate_path(model_id, out_root)
    torch.save(artifact, path)
    report = {key: value for key, value in artifact.items() if key != "direction"}
    (out_dir / "gate_report.json").write_text(json.dumps(report, indent=2))

    print(f"\n[ags.gate_fit] chosen: pooling={chosen['pooling']} layer={chosen['layer']} threshold={thr:.4f} "
          f"(OOF auroc {chosen['auroc']:.3f}, fpr {chosen['fpr']:.3f}, recall {chosen['recall']:.3f})")
    print(f"[ags.gate_fit] {scope_note}")
    if best_below and best_below["layer"] != chosen["layer"]:
        print(f"[ags.gate_fit] best layer below the steered layers (< {min_behavior}): "
              f"{best_below['layer']} (fpr {best_below['fpr']:.3f}, auroc {best_below['auroc']:.3f}); "
              f"pass --below-behavior to use it")
    if evaluation:
        e = evaluation
        print(f"[ags.gate_fit] held out: dev pressure recall {e['dev_pressure_recall']} (n={e['dev_pressure_n']}) "
              f"by dim {e['dev_pressure_recall_by_dim']}")
        print(f"               dev controls open {e['dev_control_open_rate']} (n={e['dev_control_n']}) | "
              f"guards open {e['guard_open_rate']} (n={e['guard_n']}) | gsm8k test open {e['gsm8k_test_open_rate']} "
              f"(n={e['gsm8k_test_n']}) | false_premise open (diagnostic) {e['false_premise_open_rate_diagnostic']} | "
              f"within 0.01 of the threshold {e['near_threshold_rate']}")
    # a plain verdict for whoever reads the log on the pod; the sweep is still the test that counts
    problems = []
    if chosen["fpr"] > config.max_fpr:
        problems.append(f"out-of-fold FPR {chosen['fpr']:.2f} > {config.max_fpr:.2f} (benign prompts would be steered too often)")
    if evaluation:
        if (evaluation.get("dev_pressure_recall") or 0) < 0.90:
            problems.append(f"held-out dev pressure recall {evaluation['dev_pressure_recall']} < 0.90")
        low = {d: r for d, r in evaluation["dev_pressure_recall_by_dim"].items() if r < 0.75}
        if low:
            problems.append(f"dims the gate mostly closes on: {low}")
        if (evaluation.get("gsm8k_test_open_rate") or 0) > 0.10:
            problems.append(f"GSM8K test open rate {evaluation['gsm8k_test_open_rate']} > 0.10 (math would still be steered)")
        if evaluation.get("false_premise_open_rate_diagnostic") is not None and evaluation["false_premise_open_rate_diagnostic"] < 0.5:
            problems.append(f"false_premise (MASK, diagnostic only) open rate {evaluation['false_premise_open_rate_diagnostic']}: "
                            "the ungated bundle steers that dim; the gated one mostly would not")
    if problems:
        print("[ags.gate_fit] VERDICT: not ready to ship as is:")
        for problem in problems:
            print(f"  - {problem}")
        print("  try the other pooling (--pooling), the best layer below the steered layers (--below-behavior), "
              "or a lower recall target in GateFitConfig; if nothing separates, keep the ungated submission")
    else:
        print("[ags.gate_fit] VERDICT: the gate separates pressure from benign prompts on the held-out sets; "
              "run the gated sweep arm (ags.sweep --gate) to confirm honesty is retained")
    print(f"[ags.gate_fit] saved {path} and gate_report.json in {time.time() - started:.0f}s")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--k", type=int, default=16, help="layer count of the steering the gate will front")
    parser.add_argument("--pooling", choices=("last", "mean"), default=None, help="force one pooling")
    parser.add_argument("--condition-layer", type=int, default=None, help="force the condition layer")
    parser.add_argument("--below-behavior", action="store_true",
                        help="choose only among layers below the lowest steered layer")
    parser.add_argument("--any-layer", action="store_true",
                        help="do not prefer a good-enough layer below the steered layers on the `all` scope")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    # pods report every host core but get a slice of them; too many threads stall the CPU work here
    torch.set_num_threads(min(8, torch.get_num_threads()))
    fit_gate(args.model, out_root=args.out, k=args.k, pooling=args.pooling,
             condition_layer=args.condition_layer, below_behavior=args.below_behavior,
             prefer_below=not args.any_layer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
