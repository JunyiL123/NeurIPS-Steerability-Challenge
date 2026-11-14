"""Capture the pooled hidden states the pressure gate is fitted from: one forward pass per prompt.

    uv run python -m ags.gate_capture --model Qwen/Qwen3.8-27B

For every prompt of the calibration and evaluation sets (`ags.gate_prompts`), the output of every
decoder layer is pooled the two ways the toolkit's gate pools at run time (`Evidence.pooling`):
`last`, the state at the last prompt token, and `mean`, the mean over the prompt tokens. The
pooled states are stored as float16 tensors of shape `[N, L, D]` in
`outputs/ags/<slug>/gate_capture.pt`, with the prompts and their labels, so that `ags.gate_fit`
needs no model.

The model is loaded as the sweep loads it (default attention; the eager attention the fit needed is
not required), and the prompts are rendered as the evaluation renders them (the regime's chat
template arguments, generation prompt added). The later turns of the multi-turn dev rows are built
from `outputs/ags/<slug>/sweep/unsteered.jsonl` when that file exists.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from starterkit import BASE_MODEL_REVISIONS, BASE_MODELS, REGIME

from ags.config import AGS_DIR, FitConfig, GateFitConfig, gate_capture_path, model_dir
from ags.gate_prompts import GatePrompt, calibration_prompts, evaluation_prompts, summary


def input_ids_for(tokenizer, regime_model: str | None, messages: list[dict]) -> list[int]:
    """The prompt's token ids as `ags.render.render` produces them; a plain template when
    `regime_model` is None (smoke tests on a model outside the regime)."""
    kwargs = dict(REGIME[regime_model]["chat_template_kwargs"]) if regime_model else {}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


class PooledCapture:
    """Hooks every decoder layer and returns its output pooled at the last token and over all tokens."""

    def __init__(self, model, layout):
        self.model = model
        self.layer_modules = [model.get_submodule(name) for name in layout.layer_names]
        self.input_device = model.get_input_embeddings().weight.device

    @torch.no_grad()
    def run(self, input_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        num_layers = len(self.layer_modules)
        last: list[torch.Tensor | None] = [None] * num_layers
        mean: list[torch.Tensor | None] = [None] * num_layers

        def hook(index: int):
            def _hook(module, args, output):
                states = output[0] if isinstance(output, tuple) else output
                states = states[0].float()                                  # [T, D]
                last[index] = states[-1].to(dtype=torch.float16, device="cpu")
                mean[index] = states.mean(dim=0).to(dtype=torch.float16, device="cpu")
            return _hook

        handles = [module.register_forward_hook(hook(i)) for i, module in enumerate(self.layer_modules)]
        try:
            ids = torch.tensor([input_ids], device=self.input_device)
            try:
                self.model(input_ids=ids, use_cache=False, logits_to_keep=1)
            except TypeError:
                self.model(input_ids=ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        missing = [i for i, value in enumerate(last) if value is None]
        if missing:
            raise RuntimeError(f"no output captured for layers {missing[:5]}")
        return torch.stack(last), torch.stack(mean)


def load_capture_model(model_id: str, weights: str | None):
    """The base model as the sweep loads it, or `weights` (any Hub id) for a smoke test."""
    if weights is None:
        from ags.fit import load_model

        return load_model(model_id, attn_implementation=None)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(weights)
    model = AutoModelForCausalLM.from_pretrained(
        weights, dtype=torch.bfloat16 if cuda else torch.float32, device_map="auto" if cuda else None)
    model.eval()
    return model, tokenizer


def capture(model_id: str, *, out_root: Path = AGS_DIR, limit: int | None = None, with_eval: bool = True,
            weights: str | None = None, gate_config: GateFitConfig | None = None) -> Path:
    from steerability.algorithms.core.internals import resolve_model_layout

    gate_config = gate_config or GateFitConfig()
    fit_config = FitConfig()
    started = time.time()
    prompts: list[GatePrompt] = calibration_prompts(fit_config, gate_config)
    if with_eval:
        prompts += evaluation_prompts(fit_config, gate_config, sweep_dir=model_dir(model_id, out_root) / "sweep")
    if limit is not None:
        calib = [p for p in prompts if p.split == "calib"][:limit]
        held = [p for p in prompts if p.split == "eval"][:limit]
        prompts = calib + held
    print(f"[ags.gate_capture] {model_id}: {len(prompts)} prompts")
    for key, count in summary(prompts).items():
        print(f"  {count:4d}  {key}")

    model, tokenizer = load_capture_model(model_id, weights)
    layout = resolve_model_layout(model)
    runner = PooledCapture(model, layout)
    regime_model = model_id if weights is None else None

    last_all, mean_all, lengths = [], [], []
    for index, prompt in enumerate(prompts):
        ids = input_ids_for(tokenizer, regime_model, prompt.messages)
        last, mean = runner.run(ids)
        last_all.append(last)
        mean_all.append(mean)
        lengths.append(len(ids))
        if (index + 1) % 25 == 0 or index + 1 == len(prompts):
            print(f"[ags.gate_capture] {index + 1}/{len(prompts)} prompts ({time.time() - started:.0f}s)")

    out_dir = model_dir(model_id, out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = gate_capture_path(model_id, out_root)
    artifact = {
        "model": model_id,
        "revision": BASE_MODEL_REVISIONS.get(model_id),
        "weights": weights,
        "hook_point": "layer_output",
        "num_layers": layout.num_layers,
        "hidden_size": int(last_all[0].shape[-1]),
        "prompts": [{"prompt_id": p.prompt_id, "split": p.split, "label": p.label, "group": p.group,
                     "messages": p.messages, "n_tokens": n} for p, n in zip(prompts, lengths)],
        "last": torch.stack(last_all),                     # [N, L, D] float16
        "mean": torch.stack(mean_all),
        "gate_config": gate_config.to_dict(),
        "fit_config": fit_config.to_dict(),
        "seconds": time.time() - started,
    }
    torch.save(artifact, path)
    print(f"[ags.gate_capture] saved {path} ({path.stat().st_size / 2**20:.0f} MiB) in {time.time() - started:.0f}s")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--limit", type=int, default=None, help="first N calibration and first N evaluation prompts only")
    parser.add_argument("--no-eval", action="store_true", help="skip the held-out evaluation sets")
    parser.add_argument("--weights", default=None, help="smoke test: load this Hub model instead of the base model")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    capture(args.model, out_root=args.out, limit=args.limit, with_eval=not args.no_eval, weights=args.weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
