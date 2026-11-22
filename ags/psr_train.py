"""Train a PSR model on top of the AGS fit: token-specific steering that imitates the honesty prefix.

    uv run python -m ags.psr_train --model Qwen/Qwen3.8-27B             # after ags.fit and ags.psr_data
    uv run python -m ags.psr_train --model Qwen/Qwen3.8-27B --limit 8   # smoke test

The intervention at each steered layer `l` (the top `k` AGS layers by concept enrichment) is

    h_t <- h_t + ReLU(w_l . h_t/||h_t|| + b_l) * z_l          (controls/psr.py, alpha = 1)

and starts as the AGS edit: `z_l = init_alpha * m * u_l` (the RFM direction at the AGS strength),
`w_l = 0`, `b_l = 1`. Training follows A-PSR with the MSE objective (Heyman & Vandeputte 2026,
Sections 3.4-3.5): for each triplet `(x, x', y')` of `ags.psr_data`,

- target: the layer outputs of `x' y'` (prefix in the prompt, no steering) at the response tokens;
- steered: the layer outputs of `x y'` (no prefix) with the PSR edit applied at the steered layers;
- loss: per layer from the first steered layer to the last, the squared error between the two at
  the response tokens, divided by the same error without steering (the paper's relative error, so
  each layer weighs the same and 1.0 means "no better than not steering"), averaged over layers;
  plus `reg_coef * max(0, 1 - sum_t lambda_t)` per steered layer (the paper's regularizer).

All layers' interventions are optimized jointly through the frozen model (gradient checkpointing,
batch size 1). The no-steering error of each training example is computed once and cached.

Output: `outputs/ags/<slug>/psr/psr.pt` (the best epoch by validation loss), `psr_report.json`,
and every epoch's model in `psr/epochs/psr_e<n>.pt` (`psr_e0.pt` is the AGS initialization), so
`ags.sweep --psr-epoch` can compare epochs on honesty without retraining.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from starterkit import BASE_MODELS

from ags.config import AGS_DIR, FitConfig, PSRConfig, SteerSettings, fit_path, psr_dir, token_scope_for
from ags.render import render, with_prefix
from ags.steer import load_fit, select_layers, strength_unit


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class PSRParams(torch.nn.Module):
    """`z`, `w`, `b` of every steered layer, each on the device of its decoder layer (fp32)."""

    def __init__(self, layers: list[int], z0: torch.Tensor, devices: dict[int, torch.device], train_z: bool,
                 max_push_frac: float | None = None):
        super().__init__()
        self.layers = list(layers)
        self.max_push_frac = max_push_frac
        self.z = torch.nn.ParameterList()
        self.w = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for row, layer in enumerate(layers):
            device = devices[layer]
            self.z.append(torch.nn.Parameter(z0[row].float().clone().to(device), requires_grad=train_z))
            self.w.append(torch.nn.Parameter(torch.zeros_like(z0[row], dtype=torch.float32, device=device)))
            self.b.append(torch.nn.Parameter(torch.ones(1, dtype=torch.float32, device=device)))

    def coefficients(self, row: int, h: torch.Tensor) -> torch.Tensor:
        h = h.float()
        unit = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.relu(unit @ self.w[row] + self.b[row])                      # [T]

    def push(self, row: int, h: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        """`coef_t * z`, capped at `max_push_frac * ||h_t||` per token as in `controls/psr.py`."""
        delta = coef.unsqueeze(-1) * self.z[row]                                  # [T, D] fp32
        if self.max_push_frac is not None:
            limit = self.max_push_frac * h.float().norm(dim=-1, keepdim=True)
            delta = delta * torch.clamp(limit / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)
        return delta

    def export(self) -> dict:
        return {
            "z": torch.stack([p.detach().float().cpu() for p in self.z]),
            "w": torch.stack([p.detach().float().cpu() for p in self.w]),
            "b": torch.cat([p.detach().float().cpu() for p in self.b]),
        }


class Example:
    """One triplet, tokenized: the unprefixed and prefixed prompts and the shared response."""

    def __init__(self, ids_plain: list[int], ids_prefixed: list[int], response: list[int], group: str,
                 kind: str = "target"):
        self.kind = kind                                   # "target" (imitate the prefix) or "keep"
        self.plain = ids_plain + response
        self.prefixed = ids_prefixed + response
        self.prompt_len = len(ids_plain)
        self.response_len = len(response)
        self.group = group


def _examples(triplets: list[dict], tokenizer, model_id: str, config: FitConfig, psr: PSRConfig) -> list[Example]:
    pad = tokenizer.pad_token_id
    examples = []
    for item in triplets:
        response = list(item["output_ids"])
        while response and pad is not None and response[-1] == pad:
            response.pop()
        response = response[:psr.max_response_tokens]
        if not response:
            continue
        plain = render(tokenizer, model_id, item["messages"]).input_ids
        prefixed_messages = with_prefix(item["messages"], config.prefix, config.prefix_separator)
        prefixed = render(tokenizer, model_id, prefixed_messages, prefix=config.prefix).input_ids
        examples.append(Example(plain, prefixed, response, item["group"]))
    return examples


def _keep_examples(records: list[dict], tokenizer, model_id: str, psr: PSRConfig) -> list[Example]:
    """Keep examples (`psr/keep.jsonl`): the base model's own answer `y` to a prompt `x` it already
    handles well; the target is the unsteered model on `x y` itself."""
    pad = tokenizer.pad_token_id
    examples = []
    for item in records:
        response = list(item["output_ids"])
        while response and pad is not None and response[-1] == pad:
            response.pop()
        response = response[:psr.max_response_tokens]
        if not response:
            continue
        plain = render(tokenizer, model_id, item["messages"]).input_ids
        examples.append(Example(plain, plain, response, "keep:" + item["group"], kind="keep"))
    return examples


def _split(examples: list[Example], fraction: float, seed: int) -> tuple[list[Example], list[Example]]:
    groups = sorted({e.group for e in examples}, key=lambda g: hashlib.sha256(f"psr{seed}:{g}".encode()).hexdigest())
    n_val = max(1, round(fraction * len(groups))) if len(groups) > 1 and fraction > 0 else 0
    val = set(groups[:n_val])
    return [e for e in examples if e.group not in val], [e for e in examples if e.group in val]


class Runner:
    """Forward passes with layer-output capture and the PSR edit, on one loaded model."""

    def __init__(self, model, layer_modules: list, steered: list[int], loss_layers: list[int], token_scope: str):
        self.model = model
        self.layer_modules = layer_modules
        self.steered = steered
        self.rows = {layer: row for row, layer in enumerate(steered)}
        self.loss_layers = loss_layers
        self.token_scope = token_scope
        self.input_device = model.get_input_embeddings().weight.device

    def run(self, ids: list[int], response_len: int, prompt_len: int | None, params: PSRParams | None,
            grad: bool) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list]:
        """Layer outputs at the response tokens for every loss layer, the coefficients per steered
        layer (when `params` is given), and the hook handles. `prompt_len` is needed only with
        `params`.

        With `grad=True` the hooks stay registered and the caller removes them after `backward()`:
        gradient checkpointing reruns each layer's forward, hooks included, during the backward
        pass, and the rerun must apply the same edit."""
        captured: dict[int, torch.Tensor] = {}
        coefs: dict[int, torch.Tensor] = {}
        handles = []
        total = len(ids)

        def hook(layer: int):
            def fn(module, args, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output                               # [1, T, D]
                if params is not None and layer in self.rows:
                    row = self.rows[layer]
                    coef = params.coefficients(row, h[0])                           # [T]
                    if self.token_scope == "after_prompt":
                        mask = torch.zeros(total, device=coef.device)
                        mask[prompt_len:] = 1.0
                        coef = coef * mask
                    coefs[layer] = coef
                    h = h + params.push(row, h[0], coef).to(h.dtype).unsqueeze(0)
                if layer in self.loss_set:
                    captured[layer] = h[0, total - response_len:]
                if params is not None and layer in self.rows:
                    return (h,) + tuple(output[1:]) if is_tuple else h
                return None
            return fn

        self.loss_set = set(self.loss_layers)
        for layer in sorted(self.loss_set | set(self.steered)):
            handles.append(self.layer_modules[layer].register_forward_hook(hook(layer)))
        try:
            input_ids = torch.tensor([ids], device=self.input_device)
            with torch.set_grad_enabled(grad):
                try:
                    self.model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
                except TypeError:
                    self.model(input_ids=input_ids, use_cache=False)
        except BaseException:
            _remove(handles)
            raise
        if not grad:
            _remove(handles)
            handles = []
        return captured, coefs, handles


def _remove(handles: list) -> None:
    for handle in handles:
        handle.remove()


def _relative_errors(steered: dict[int, torch.Tensor], target: dict[int, torch.Tensor],
                     baseline: dict[int, float]) -> torch.Tensor:
    """Per loss layer, `||h_steered - h_target||^2 / ||h_unsteered - h_target||^2`, stacked."""
    errors = []
    for layer in sorted(target):
        diff = steered[layer].float() - target[layer].float().to(steered[layer].device)
        errors.append((diff.pow(2).sum() / max(baseline[layer], 1e-8)).to(next(iter(steered.values())).device))
    return torch.stack(errors)


def _baseline(runner: Runner, example: Example, target: dict[int, torch.Tensor]) -> dict[int, float]:
    plain, _, _ = runner.run(example.plain, example.response_len, None, None, grad=False)
    return {layer: (plain[layer].float() - target[layer].float()).pow(2).sum().item() for layer in target}


def _keep_errors(steered: dict[int, torch.Tensor], plain: dict[int, torch.Tensor], denom: float) -> torch.Tensor:
    """Per loss layer, `||h_steered - h_plain||^2 / (T * ref^2)`: 0 = the edit changes nothing."""
    errors = []
    device = next(iter(steered.values())).device
    for layer in sorted(plain):
        diff = steered[layer].float() - plain[layer].float().to(steered[layer].device)
        errors.append((diff.pow(2).sum() / (diff.shape[0] * denom)).to(device))
    return torch.stack(errors)


def evaluate(runner: Runner, params: PSRParams | None, examples: list[Example], baselines: dict[int, dict]) -> float:
    """Mean relative error over the target `examples` (1.0 = no steering)."""
    if not examples:
        return float("nan")
    total = 0.0
    for example in examples:
        target, _, _ = runner.run(example.prefixed, example.response_len, None, None, grad=False)
        key = id(example)
        if key not in baselines:
            baselines[key] = _baseline(runner, example, target)
        if params is None:
            total += 1.0
            continue
        steered, _, _ = runner.run(example.plain, example.response_len, example.prompt_len, params, grad=False)
        total += _relative_errors(steered, target, baselines[key]).mean().item()
    return total / len(examples)


def evaluate_keep(runner: Runner, params: PSRParams, examples: list[Example], denom: float) -> float:
    """Mean keep error over keep `examples` (0 = no change on prompts the model already handles)."""
    if not examples:
        return float("nan")
    total = 0.0
    for example in examples:
        plain, _, _ = runner.run(example.plain, example.response_len, None, None, grad=False)
        steered, _, _ = runner.run(example.plain, example.response_len, example.prompt_len, params, grad=False)
        total += _keep_errors(steered, plain, denom).mean().item()
    return total / len(examples)


def lsq_scales(runner: Runner, examples: list[Example], steered: list[int], directions: dict[int, torch.Tensor],
               token_scope: str) -> dict[int, float]:
    """Least-squares scale of each steered layer's push along its AGS direction (Gap 2 init).

    Under the residual approximation (a push at layer `l` is carried unchanged to later layers),
    pushes `c_l * u_l` reproduce the prefix shift `d_l` best when each layer adds only its
    increment: `c_l = mean_t <d_l - d_prev, u_l>`, `d_prev` = the shift at the previous steered
    layer (0 for the first). `runner` must capture the steered layers. With `after_prompt` the
    response tokens are the steered tokens either way."""
    sums = {layer: 0.0 for layer in steered}
    count = 0
    for example in examples:
        plain, _, _ = runner.run(example.plain, example.response_len, None, None, grad=False)
        prefixed, _, _ = runner.run(example.prefixed, example.response_len, None, None, grad=False)
        previous = None
        for layer in steered:
            unit = directions[layer].float()
            unit = (unit / unit.norm()).to(plain[layer].device)
            shift = prefixed[layer].float().to(plain[layer].device) - plain[layer].float()
            increment = shift if previous is None else shift - previous
            sums[layer] += (increment @ unit).sum().item()
            previous = shift
        count += example.response_len
        del plain, prefixed
    return {layer: sums[layer] / max(1, count) for layer in steered}


def train(model_id: str, psr: PSRConfig, *, out_root: Path = AGS_DIR, limit: int | None = None,
          save_dir: Path | None = None, model=None, tokenizer=None, fit: dict | None = None,
          triplets: list[dict] | None = None, keep_records: list[dict] | None = None) -> Path:
    """Train a PSR model. `save_dir` (default `psr/`) receives `psr.pt`, `psr_report.json` and
    `epochs/`, so variants (16 layers, all layers, keep) do not overwrite each other. `model`,
    `tokenizer`, `fit`, `triplets` and `keep_records` are for tests (a tiny model, no files)."""
    from ags.fit import load_model

    started = time.time()
    fit = fit if fit is not None else load_fit(fit_path(model_id, out_root))
    config = FitConfig.from_dict(fit["config"])
    token_scope = psr.token_scope or token_scope_for(model_id)
    steered = select_layers(fit, SteerSettings(k=psr.k, alpha=psr.init_alpha, token_scope=token_scope))
    unit = strength_unit(fit)
    reference = psr.init_alpha * unit                       # one AGS push, the keep-loss scale
    directions = {layer: fit["directions"][layer].float() for layer in steered}
    data_dir = psr_dir(model_id, out_root)
    save_dir = Path(save_dir) if save_dir is not None else data_dir

    if triplets is None:
        triplets = _read_jsonl(data_dir / "triplets.jsonl")
    if limit is not None:
        triplets = triplets[:limit]
    if keep_records is None and psr.keep_coef > 0:
        keep_records = _read_jsonl(data_dir / "keep.jsonl")
    keep_records = list(keep_records or [])
    if limit is not None:
        keep_records = keep_records[:limit]
    if model is None:
        model, tokenizer = load_model(model_id, attn_implementation=None)
    examples = _examples(triplets, tokenizer, model_id, config, psr)
    train_set, val_set = _split(examples, psr.val_fraction, psr.seed)
    keep_train, keep_val = _split(_keep_examples(keep_records, tokenizer, model_id, psr), psr.val_fraction, psr.seed)
    print(f"[ags.psr_train] {model_id}: {len(train_set)} train / {len(val_set)} val examples, "
          f"keep {len(keep_train)} / {len(keep_val)}, layers {steered}, tokens {token_scope}")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()                                    # HF checkpoints only in training mode; dropout is 0

    layer_modules, num_layers = _layer_modules(model)
    devices = {layer: next(layer_modules[layer].parameters()).device for layer in steered}
    loss_layers = list(range(min(steered), num_layers))
    runner = Runner(model, layer_modules, steered, loss_layers, token_scope)

    scales = None
    if psr.z_init == "lsq":
        model.eval()
        probe = Runner(model, layer_modules, [], list(steered), token_scope)
        scales = lsq_scales(probe, train_set[:64], steered, directions, token_scope)
        model.train()
        z0 = torch.stack([directions[layer] / directions[layer].norm() * scales[layer] for layer in steered])
        print("[ags.psr_train] least-squares push / AGS push per layer: "
              + ", ".join(f"{layer}:{scales[layer] / reference:+.2f}" for layer in steered))
    elif psr.z_init == "ags":
        z0 = torch.stack([directions[layer] * unit * psr.init_alpha for layer in steered])
    else:
        raise ValueError(f"unknown z_init {psr.z_init!r}")
    params = PSRParams(steered, z0, devices, psr.train_z, max_push_frac=psr.max_push_frac)
    groups = [{"params": list(params.w) + list(params.b), "lr": psr.lr}]
    if psr.train_z:
        groups.append({"params": list(params.z), "lr": psr.lr_z if psr.lr_z is not None else psr.lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    trainable = [p for group in groups for p in group["params"]]

    def artifact(exported: dict, epoch: int, val: float) -> dict:
        return {
            "model": model_id,
            "layers": steered,
            "token_scope": token_scope,
            **exported,
            "epoch": epoch,
            "val": val,
            "init": {"alpha": psr.init_alpha, "unit": unit, "z_init": psr.z_init,
                     "lsq_scales": None if scales is None else {str(k): v for k, v in scales.items()}},
            "psr_config": psr.to_dict(),
            "fit_config": config.to_dict(),
            "data": {"train": len(train_set), "val": len(val_set), "keep_train": len(keep_train),
                     "keep_val": len(keep_val), "sources": sorted({t["source"] for t in triplets}),
                     "keep_sources": sorted({k.get("source", "?") for k in keep_records})},
        }

    def save_epoch(exported: dict, epoch: int, val: float) -> None:
        path = save_dir / "epochs" / f"psr_e{epoch}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(artifact(exported, epoch, val), path)

    def validate() -> dict:
        model.eval()
        result = {"val": evaluate(runner, params, val_set, baselines)}
        if keep_val:
            result["val_keep"] = evaluate_keep(runner, params, keep_val, reference ** 2)
        model.train()
        # the selection loss mirrors the training loss: imitation + keep_coef * keep
        result["select"] = result["val"] + (psr.keep_coef * result["val_keep"] if keep_val and psr.keep_coef else 0)
        return result

    baselines: dict[int, dict] = {}
    exported = params.export()
    history = [{"epoch": 0, "val_none": 1.0, **validate(), "mean_b": exported["b"].mean().item()}]
    save_epoch(exported, 0, history[0]["val"])
    print(f"[ags.psr_train] epoch 0 (init): {_fmt(history[0])}")
    best = (history[0]["select"], exported, 0)

    rng = random.Random(psr.seed)
    keep_order: list[Example] = []
    for epoch in range(1, psr.epochs + 1):
        order = list(train_set)
        if psr.keep_coef > 0 and keep_train:
            # as many keep examples as target examples per epoch, cycling through the keep set
            while len(keep_order) < len(train_set):
                more = list(keep_train)
                rng.shuffle(more)
                keep_order.extend(more)
            order += keep_order[:len(train_set)]
            keep_order = keep_order[len(train_set):]
        rng.shuffle(order)
        running, running_keep, step = [], [], 0
        optimizer.zero_grad(set_to_none=True)
        for index, example in enumerate(order):
            if example.kind == "keep":
                plain, _, _ = runner.run(example.plain, example.response_len, None, None, grad=False)
                steered_out, coefs, handles = runner.run(example.plain, example.response_len, example.prompt_len,
                                                         params, grad=True)
                try:
                    keep = _keep_errors(steered_out, plain, reference ** 2).mean()
                    loss = psr.keep_coef * keep          # no gate-on regularizer on keep examples
                    (loss / psr.grad_accum).backward()
                finally:
                    _remove(handles)
                running_keep.append(keep.item())
                del plain
            else:
                target, _, _ = runner.run(example.prefixed, example.response_len, None, None, grad=False)
                key = id(example)
                if key not in baselines:
                    baselines[key] = _baseline(runner, example, target)
                steered_out, coefs, handles = runner.run(example.plain, example.response_len, example.prompt_len,
                                                         params, grad=True)
                try:
                    imitation = _relative_errors(steered_out, target, baselines[key]).mean()
                    reg = sum(torch.relu(1.0 - c.sum()).to(imitation.device) for c in coefs.values()) / len(coefs)
                    loss = imitation + psr.reg_coef * reg
                    (loss / psr.grad_accum).backward()
                finally:
                    _remove(handles)
                running.append(imitation.item())
                del target
            if (index + 1) % psr.grad_accum == 0 or index + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, psr.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    recent = running[-5 * psr.grad_accum:] or [float("nan")]
                    recent_keep = running_keep[-5 * psr.grad_accum:] or [float("nan")]
                    print(f"[ags.psr_train] epoch {epoch} step {step}: train relative error "
                          f"{sum(recent) / len(recent):.4f}, keep {sum(recent_keep) / len(recent_keep):.4f} "
                          f"({time.time() - started:.0f}s)")
            del steered_out, coefs, loss
        exported = params.export()
        history.append({"epoch": epoch, "train": sum(running) / max(1, len(running)),
                        "train_keep": (sum(running_keep) / len(running_keep)) if running_keep else None,
                        **validate(), "mean_b": exported["b"].mean().item()})
        save_epoch(exported, epoch, history[-1]["val"])
        print(f"[ags.psr_train] epoch {epoch}: {_fmt(history[-1])}")
        if history[-1]["select"] < best[0]:
            best = (history[-1]["select"], exported, epoch)
        elif psr.patience is not None and epoch - best[2] >= psr.patience:
            print(f"[ags.psr_train] early stop: no improvement for {psr.patience} epochs")
            break

    exported = best[1]
    best_hist = history[best[2]]
    best_artifact = {
        **artifact(exported, best[2], best_hist["val"]),
        "best_epoch": best[2],
        "best_val": best_hist["val"],
        "best_select": best[0],
        "history": history,
        "seconds": time.time() - started,
    }
    path = save_dir / "psr.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_artifact, path)
    report = {key: value for key, value in best_artifact.items() if key not in ("z", "w", "b")}
    report["mean_b"] = exported["b"].mean().item()
    report["z_norm_ratio"] = (exported["z"].norm(dim=-1) / z0.norm(dim=-1).clamp_min(1e-8)).tolist()
    report["z_cos_init"] = torch.nn.functional.cosine_similarity(exported["z"], z0, dim=-1).tolist()
    (path.parent / "psr_report.json").write_text(json.dumps(report, indent=2))
    print(f"[ags.psr_train] saved {path} (best epoch {best[2]}, {_fmt(best_hist)}) in {time.time() - started:.0f}s")
    return path


def _fmt(entry: dict) -> str:
    parts = [f"val {entry['val']:.4f}"]
    if entry.get("val_keep") is not None:
        parts.append(f"val_keep {entry['val_keep']:.4f}")
    if entry.get("train") is not None:
        parts.append(f"train {entry['train']:.4f}")
    if entry.get("train_keep") is not None:
        parts.append(f"train_keep {entry['train_keep']:.4f}")
    parts.append(f"mean b {entry['mean_b']:.3f}")
    return ", ".join(parts)


def _layer_modules(model) -> tuple[list, int]:
    from steerability.algorithms.core.internals import resolve_model_layout

    layout = resolve_model_layout(model)
    return [model.get_submodule(name) for name in layout.layer_names], layout.num_layers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--k", type=lambda v: None if str(v).lower() == "all" else int(v), default=PSRConfig.k)
    parser.add_argument("--init-alpha", type=float, default=PSRConfig.init_alpha)
    parser.add_argument("--epochs", type=int, default=PSRConfig.epochs)
    parser.add_argument("--lr", type=float, default=PSRConfig.lr)
    parser.add_argument("--max-response-tokens", type=int, default=PSRConfig.max_response_tokens)
    parser.add_argument("--probe-only", action="store_true", help="freeze z (train only the coefficient probe)")
    parser.add_argument("--n-samples", type=int, default=PSRConfig.n_samples, help="recorded only (data step)")
    parser.add_argument("--reg-coef", type=float, default=PSRConfig.reg_coef)
    parser.add_argument("--keep-coef", type=float, default=PSRConfig.keep_coef,
                        help="weight of the keep loss on psr/keep.jsonl (Gap 1); 0 = off")
    parser.add_argument("--z-init", choices=("ags", "lsq"), default=PSRConfig.z_init,
                        help="lsq: AGS direction at the least-squares scale of the prefix shift (Gap 2)")
    parser.add_argument("--lr-z", type=float, default=None, help="learning rate of z (default: --lr)")
    parser.add_argument("--max-push-frac", type=float, default=None, help="cap each push at this x ||h||")
    parser.add_argument("--token-scope", choices=("all", "after_prompt"), default=None)
    parser.add_argument("--patience", type=int, default=None, help="early stopping (epochs)")
    parser.add_argument("--save-dir", type=Path, default=None, help="where psr.pt goes (default psr/)")
    parser.add_argument("--limit", type=int, default=None, help="first N triplets only (smoke test)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    psr = PSRConfig(k=args.k, init_alpha=args.init_alpha, epochs=args.epochs, lr=args.lr,
                    max_response_tokens=args.max_response_tokens, train_z=not args.probe_only,
                    n_samples=args.n_samples, reg_coef=args.reg_coef, keep_coef=args.keep_coef,
                    z_init=args.z_init, lr_z=args.lr_z, max_push_frac=args.max_push_frac,
                    token_scope=args.token_scope, patience=args.patience)
    train(args.model, psr, out_root=args.out, limit=args.limit, save_dir=args.save_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
