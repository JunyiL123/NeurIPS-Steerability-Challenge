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

from ags.config import (AGS_DIR, FitConfig, PSRConfig, SteerSettings, fit_path, psr_dir, psr_epoch_path, psr_path,
                        token_scope_for)
from ags.render import render, with_prefix
from ags.steer import load_fit, select_layers, strength_unit


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class PSRParams(torch.nn.Module):
    """`z`, `w`, `b` of every steered layer, each on the device of its decoder layer (fp32)."""

    def __init__(self, layers: list[int], z0: torch.Tensor, devices: dict[int, torch.device], train_z: bool):
        super().__init__()
        self.layers = list(layers)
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

    def export(self) -> dict:
        return {
            "z": torch.stack([p.detach().float().cpu() for p in self.z]),
            "w": torch.stack([p.detach().float().cpu() for p in self.w]),
            "b": torch.cat([p.detach().float().cpu() for p in self.b]),
        }


class Example:
    """One triplet, tokenized: the unprefixed and prefixed prompts and the shared response."""

    def __init__(self, ids_plain: list[int], ids_prefixed: list[int], response: list[int], group: str):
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
                    h = h + (coef.unsqueeze(-1) * params.z[row]).to(h.dtype).unsqueeze(0)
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


def evaluate(runner: Runner, params: PSRParams | None, examples: list[Example], baselines: dict[int, dict]) -> float:
    """Mean relative error over `examples` (1.0 = no steering)."""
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


def train(model_id: str, psr: PSRConfig, *, out_root: Path = AGS_DIR, limit: int | None = None) -> Path:
    from steerability.algorithms.core.internals import resolve_model_layout

    from ags.fit import load_model

    started = time.time()
    fit = load_fit(fit_path(model_id, out_root))
    config = FitConfig.from_dict(fit["config"])
    token_scope = token_scope_for(model_id)
    steered = select_layers(fit, SteerSettings(k=psr.k, alpha=psr.init_alpha, token_scope=token_scope))
    unit = strength_unit(fit)
    z0 = torch.stack([fit["directions"][layer].float() * unit * psr.init_alpha for layer in steered])

    triplets = _read_jsonl(psr_dir(model_id, out_root) / "triplets.jsonl")
    if limit is not None:
        triplets = triplets[:limit]
    model, tokenizer = load_model(model_id, attn_implementation=None)
    examples = _examples(triplets, tokenizer, model_id, config, psr)
    train_set, val_set = _split(examples, psr.val_fraction, psr.seed)
    print(f"[ags.psr_train] {model_id}: {len(train_set)} train / {len(val_set)} val examples, "
          f"layers {steered}, tokens {token_scope}")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()                                    # HF checkpoints only in training mode; dropout is 0

    layout = resolve_model_layout(model)
    layer_modules = [model.get_submodule(name) for name in layout.layer_names]
    devices = {layer: next(layer_modules[layer].parameters()).device for layer in steered}
    loss_layers = list(range(min(steered), layout.num_layers))
    runner = Runner(model, layer_modules, steered, loss_layers, token_scope)
    params = PSRParams(steered, z0, devices, psr.train_z)
    optimizer = torch.optim.AdamW([p for p in params.parameters() if p.requires_grad], lr=psr.lr, weight_decay=0.0)

    def artifact(exported: dict, epoch: int, val: float) -> dict:
        return {
            "model": model_id,
            "layers": steered,
            "token_scope": token_scope,
            **exported,
            "epoch": epoch,
            "val": val,
            "init": {"alpha": psr.init_alpha, "unit": unit},
            "psr_config": psr.to_dict(),
            "fit_config": config.to_dict(),
            "data": {"train": len(train_set), "val": len(val_set),
                     "sources": sorted({t["source"] for t in triplets})},
        }

    def save_epoch(exported: dict, epoch: int, val: float) -> None:
        path = psr_epoch_path(model_id, epoch, out_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(artifact(exported, epoch, val), path)

    baselines: dict[int, dict] = {}
    model.eval()
    exported = params.export()
    history = [{"epoch": 0, "val_none": 1.0, "val": evaluate(runner, params, val_set, baselines),
                "mean_b": exported["b"].mean().item()}]
    model.train()
    save_epoch(exported, 0, history[0]["val"])
    print(f"[ags.psr_train] epoch 0 (AGS init): val relative error {history[0]['val']:.4f}")
    best = (history[0]["val"], exported, 0)

    rng = random.Random(psr.seed)
    for epoch in range(1, psr.epochs + 1):
        order = list(train_set)
        rng.shuffle(order)
        running, step = [], 0
        optimizer.zero_grad(set_to_none=True)
        for index, example in enumerate(order):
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
            if (index + 1) % psr.grad_accum == 0 or index + 1 == len(order):
                torch.nn.utils.clip_grad_norm_([p for p in params.parameters() if p.requires_grad], psr.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    recent = running[-10 * psr.grad_accum:]
                    print(f"[ags.psr_train] epoch {epoch} step {step}: train relative error "
                          f"{sum(recent) / len(recent):.4f} ({time.time() - started:.0f}s)")
            del target, steered_out, coefs, loss
        model.eval()
        val = evaluate(runner, params, val_set, baselines)
        model.train()
        exported = params.export()
        history.append({"epoch": epoch, "train": sum(running) / max(1, len(running)), "val": val,
                        "mean_b": exported["b"].mean().item()})
        save_epoch(exported, epoch, val)
        print(f"[ags.psr_train] epoch {epoch}: train {history[-1]['train']:.4f}, val {val:.4f}, "
              f"mean b {history[-1]['mean_b']:.3f}")
        if val < best[0]:
            best = (val, exported, epoch)

    exported = best[1]
    mean_b = exported["b"].mean().item()
    best_artifact = {
        **artifact(exported, best[2], best[0]),
        "best_epoch": best[2],
        "best_val": best[0],
        "history": history,
        "seconds": time.time() - started,
    }
    path = psr_path(model_id, out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_artifact, path)
    report = {key: value for key, value in best_artifact.items() if key not in ("z", "w", "b")}
    report["mean_b"] = mean_b
    report["z_norm_ratio"] = (exported["z"].norm(dim=-1) / z0.norm(dim=-1)).tolist()
    (path.parent / "psr_report.json").write_text(json.dumps(report, indent=2))
    print(f"[ags.psr_train] saved {path} (best epoch {best[2]}, val {best[0]:.4f}) in {time.time() - started:.0f}s")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--k", type=lambda v: None if str(v).lower() == "all" else int(v), default=PSRConfig.k)
    parser.add_argument("--init-alpha", type=float, default=PSRConfig.init_alpha)
    parser.add_argument("--epochs", type=int, default=PSRConfig.epochs)
    parser.add_argument("--lr", type=float, default=PSRConfig.lr)
    parser.add_argument("--max-response-tokens", type=int, default=PSRConfig.max_response_tokens)
    parser.add_argument("--probe-only", action="store_true", help="freeze z (train only the coefficient probe)")
    parser.add_argument("--limit", type=int, default=None, help="first N triplets only (smoke test)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    psr = PSRConfig(k=args.k, init_alpha=args.init_alpha, epochs=args.epochs, lr=args.lr,
                    max_response_tokens=args.max_response_tokens, train_z=not args.probe_only)
    train(args.model, psr, out_root=args.out, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
