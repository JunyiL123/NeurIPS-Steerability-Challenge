"""Train Prompt Steering Replacement (PSR) on top of Attention-Guided Steering (AGS).

    uv run python -m ags.psr_train --model Qwen/Qwen3.8-27B             # after ags.fit and ags.psr_data
    uv run python -m ags.psr_train --model Qwen/Qwen3.8-27B --limit 8   # smoke test

Concept
-------
AGS (`ags.fit`) identifies *where* to steer (layers ranked by concept enrichment)
and *which direction* to steer (`u_l` from RFM). PSR (Heyman & Vandeputte,
"Steer Like the LLM", ICML 2026) learns *how strongly* to steer each token:

    h_t <- h_t + ReLU((w_l . h_t) / ||h_t||_2 + b_l) * z_l      (controls/psr.py, alpha = 1)

Four training objectives (`--objective`):
1. `mse`: A-PSR relative activation MSE across all downstream layers from
   `min(steered)` to `num_layers - 1` (1.0 = no steering), plus the dead-ReLU
   regularizer `max(0, 1 - sum_{t in resp} lambda_t)` per steered layer.
2. `ll`: A-PSR response log-likelihood (NLL of honest responses `y'` without the
   honesty prefix). Per Heyman & Vandeputte (Table 2), `ll` overcomes rank-1
   activation MSE limits on complex instructions and misaligned directions.
3. `combined`: `ll + lambda_mse * mse`, matching Nokia's reference codebase.
4. `gate`: Gated AGS — pulls the gate toward `1.0` on honesty response tokens
   while `keep_coef` closes the gate on neutral and capability keep prompts.

Performance optimizations
-------------------------
1. Persistent forward hooks (attached once per training run, toggled via active
   state instead of re-registering 64 hooks on every forward pass).
2. Backbone-only execution via `get_backbone_module` for activation-only passes
   (`mse`, `gate`, activation `keep`), eliminating `[B, T, vocab_size]` logits.
3. Algebraic `PSRParams` operations: `(h @ w) / ||h||` and scalar `z_norm`
   push capping eliminate `[B, T, D]` intermediate tensors from autograd graphs.
4. Length-sorted micro-batching (`--batch-size`) with exact right-padding masks
   so padded tokens never affect real activations or losses.
5. Frozen base-model target caching (`--cache-targets val|all`) in CPU bf16 so
   unchanged unsteered forward passes are not repeated across every epoch.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from starterkit import BASE_MODELS

from ags.config import AGS_DIR, FitConfig, PSRConfig, SteerSettings, fit_path, psr_dir, token_scope_for
from ags.io_utils import read_jsonl as _read_jsonl
from ags.io_utils import write_json
from ags.modeling import (
    configure_torch_backends,
    forward_hidden,
    get_backbone_module,
    get_layer_modules,
    get_lm_head,
    project_hidden_to_logits,
)
from ags.render import render, with_prefix
from ags.steer import load_fit, select_layers, strength_unit


class PSRParams(torch.nn.Module):
    """Per-layer PSR parameters (`z`, `w`, `b`), stored in fp32 on each layer's device."""

    def __init__(
        self,
        layers: list[int],
        z0: torch.Tensor,
        devices: dict[int, torch.device],
        train_z: bool,
        max_push_frac: float | None = None,
    ):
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
        """Compute `ReLU((h . w) / ||h|| + b)` for `h` of shape `[..., D]` without `[..., D]` unit copy."""
        h_f32 = h.float()
        h_norm = torch.linalg.vector_norm(h_f32, dim=-1).clamp_min(1e-6)
        return torch.relu(torch.matmul(h_f32, self.w[row]) / h_norm + self.b[row])

    def push(self, row: int, h: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        """Compute `coef * z`, optionally capped at `max_push_frac * ||h||` (exact match to controls/psr.py)."""
        if self.max_push_frac is not None:
            h_norm = torch.linalg.vector_norm(h.float(), dim=-1).clamp_min(1e-6)
            z_norm = torch.linalg.vector_norm(self.z[row]).clamp_min(1e-6)
            limit = self.max_push_frac * h_norm
            push_norm = (coef.abs() * z_norm).clamp_min(1e-6)
            coef = coef * torch.clamp(limit / push_norm, max=1.0)
        return coef.unsqueeze(-1) * self.z[row]

    def export(self) -> dict:
        return {
            "z": torch.stack([p.detach().float().cpu() for p in self.z]),
            "w": torch.stack([p.detach().float().cpu() for p in self.w]),
            "b": torch.cat([p.detach().float().cpu() for p in self.b]),
        }


class Example:
    """One tokenized training or validation triplet `(plain, prefixed, response)`."""

    def __init__(
        self,
        ids_plain: list[int],
        ids_prefixed: list[int],
        response: list[int],
        group: str,
        kind: str = "target",
    ):
        self.kind = kind                                   # "target" (imitate prefix) or "keep"
        self.plain = ids_plain + response
        self.prefixed = ids_prefixed + response
        self.prompt_len = len(ids_plain)
        self.prefixed_prompt_len = len(ids_prefixed)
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
    """Tokenize keep examples (`psr/keep.jsonl`): base model answers to prompts it handles well."""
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
    groups = sorted(
        {e.group for e in examples},
        key=lambda g: hashlib.sha256(f"psr{seed}:{g}".encode()).hexdigest(),
    )
    n_val = max(1, round(fraction * len(groups))) if len(groups) > 1 and fraction > 0 else 0
    val = set(groups[:n_val])
    return [e for e in examples if e.group not in val], [e for e in examples if e.group in val]


class _ActiveGuard:
    """Cleanup handle compatible with `_remove(handles)` for gradient-checkpointed backward passes."""

    def __init__(self, runner: "Runner"):
        self._runner = runner
        self._cleared = False

    def remove(self) -> None:
        if not self._cleared:
            self._runner._clear_state()
            self._cleared = True


class Runner:
    """Persistent-hook forward runner supporting single and micro-batched PSR passes.

    Hooks are attached ONCE to all steered and loss layers (never re-registered per
    example). Between passes the hooks are idle no-ops. During a `grad=True` pass,
    the active state stays live until `_remove(handles)` is called after `backward()`,
    so gradient checkpointing recomputations apply the exact same PSR edit.
    """

    def __init__(
        self,
        model,
        layer_modules: list,
        steered: list[int],
        loss_layers: list[int],
        token_scope: str,
        *,
        pad_token_id: int = 0,
    ):
        self.model = model
        self.backbone = get_backbone_module(model)
        self.lm_head = get_lm_head(model)
        self.can_chunk_lm_head = self.backbone is not None and self.lm_head is not None
        self.layer_modules = layer_modules
        self.steered = list(steered)
        self.rows = {layer: row for row, layer in enumerate(self.steered)}
        self.loss_layers = list(loss_layers)
        self.loss_set = set(self.loss_layers)
        self.hook_layers = sorted(self.loss_set | set(self.steered))
        self.token_scope = token_scope
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else 0
        self.input_device = model.get_input_embeddings().weight.device
        self._state: dict | None = None
        self._handles: list = []
        self._attach()

    def _attach(self) -> None:
        if self._handles:
            return
        for layer in self.hook_layers:
            self._handles.append(self.layer_modules[layer].register_forward_hook(self._make_hook(layer)))

    def close(self) -> None:
        """Detach all persistent hooks from the model."""
        self._clear_state()
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _clear_state(self) -> None:
        self._state = None

    def _make_hook(self, layer: int):
        is_steered = layer in self.rows
        row = self.rows.get(layer)
        is_loss = layer in self.loss_set

        def fn(module, args, output):
            state = self._state
            if state is None:
                return None
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output  # [B, T_max, D]
            params: PSRParams | None = state["params"]
            capture_activations: bool = state["capture_activations"]
            capture_gate_inputs: bool = state["capture_gate_inputs"]

            if capture_gate_inputs and is_steered:
                # Capture exact pre-edit unit-normalized gate inputs h / ||h|| in CPU bf16.
                seq_lens = state["seq_lens"]
                prompt_lens = state["prompt_lens"]
                max_tok = state["max_gate_tokens"]
                per_ex = []
                for b, s_len in enumerate(seq_lens):
                    start = int(prompt_lens[b]) if self.token_scope == "after_prompt" else min(1, s_len - 1)
                    sl = h[b, start:s_len].detach().float()
                    if max_tok is not None and sl.shape[0] > max_tok:
                        idx = torch.linspace(0, sl.shape[0] - 1, max_tok, device=sl.device).long()
                        sl = sl.index_select(0, idx)
                    sl = sl / torch.linalg.vector_norm(sl, dim=-1, keepdim=True).clamp_min(1e-6)
                    per_ex.append(sl.to(dtype=torch.bfloat16, device="cpu"))
                state["gate_inputs"][layer] = per_ex

            if params is not None and is_steered:
                coef = params.coefficients(row, h)  # [B, T_max]
                steer_mask = state["steer_mask"]
                if steer_mask is not None:
                    coef = coef * steer_mask.to(device=coef.device, dtype=coef.dtype)
                state["coefs"][layer] = coef
                delta = params.push(row, h, coef).to(h.dtype)
                h = h + delta

            if capture_activations and is_loss:
                # Slice exact unpadded response tokens per example in the micro-batch.
                seq_lens = state["seq_lens"]
                resp_lens = state["resp_lens"]
                if len(seq_lens) == 1:
                    s_len, r_len = seq_lens[0], resp_lens[0]
                    state["captured"][layer] = h[0, s_len - r_len : s_len]
                else:
                    state["captured"][layer] = [
                        h[b, s_len - r_len : s_len]
                        for b, (s_len, r_len) in enumerate(zip(seq_lens, resp_lens))
                    ]

            if params is not None and is_steered:
                return (h,) + tuple(output[1:]) if is_tuple else h
            return None

        return fn

    def _build_steer_mask(
        self,
        seq_lens: list[int],
        prompt_lens: list[int | None] | None,
        max_len: int,
    ) -> torch.Tensor | None:
        """Build `[B, max_len]` float mask (1 on steered non-padding tokens, 0 elsewhere)."""
        need_mask = (self.token_scope == "after_prompt") or any(l < max_len for l in seq_lens)
        if not need_mask:
            return None
        mask = torch.zeros(len(seq_lens), max_len, dtype=torch.float32)
        for b, s_len in enumerate(seq_lens):
            start = 0
            if self.token_scope == "after_prompt":
                if prompt_lens is None or prompt_lens[b] is None:
                    raise ValueError("prompt_len is required when token_scope == 'after_prompt'")
                start = int(prompt_lens[b])
            mask[b, start:s_len] = 1.0
        return mask

    def run_batch(
        self,
        seqs: list[list[int]],
        resp_lens: list[int],
        prompt_lens: list[int | None] | None,
        params: PSRParams | None,
        grad: bool,
        *,
        need_logits: bool = False,
        capture_activations: bool = True,
        capture_gate_inputs: bool = False,
        max_gate_tokens: int | None = 128,
    ) -> tuple[dict[int, list[torch.Tensor]], dict[int, torch.Tensor], list[torch.Tensor] | None, list]:
        """Run a right-padded micro-batch through the model.

        Right-padding guarantees identical causal hidden states on all real token
        positions `0 .. seq_len - 1` compared to batch size 1.

        When `need_logits=True` and the backbone exposes `lm_head`, this returns
        ONLY the response-predicting final hidden states `[r_len, D]` per example
        so `_response_nll` / `_response_kl` can project 128-token chunks instead of
        allocating `[B, T_max, vocab_size]` logits (~60x VRAM savings on Gemma-4).
        """
        self._attach()
        seq_lens = [len(s) for s in seqs]
        max_len = max(seq_lens)
        batch_size = len(seqs)

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        for b, seq in enumerate(seqs):
            input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[b, : len(seq)] = 1

        steer_mask = self._build_steer_mask(seq_lens, prompt_lens, max_len) if params is not None else None
        captured: dict[int, list[torch.Tensor] | torch.Tensor] = {}
        coefs: dict[int, torch.Tensor] = {}
        gate_inputs: dict[int, list[torch.Tensor]] = {}
        self._state = {
            "params": params,
            "seq_lens": seq_lens,
            "resp_lens": resp_lens,
            "prompt_lens": prompt_lens,
            "steer_mask": steer_mask,
            "capture_activations": capture_activations,
            "capture_gate_inputs": capture_gate_inputs,
            "max_gate_tokens": max_gate_tokens,
            "captured": captured,
            "coefs": coefs,
            "gate_inputs": gate_inputs,
        }

        resp_outputs: list[torch.Tensor] | None = None
        try:
            input_ids_dev = input_ids.to(self.input_device)
            attn_mask_dev = attention_mask.to(self.input_device) if batch_size > 1 else None
            with torch.set_grad_enabled(grad):
                if need_logits and not self.can_chunk_lm_head:
                    out = (
                        self.model(input_ids=input_ids_dev, attention_mask=attn_mask_dev, use_cache=False)
                        if attn_mask_dev is not None
                        else self.model(input_ids=input_ids_dev, use_cache=False)
                    )
                    resp_outputs = [
                        out.logits[b, s_len - r_len - 1 : s_len - 1]
                        for b, (s_len, r_len) in enumerate(zip(seq_lens, resp_lens))
                    ]
                else:
                    out = forward_hidden(
                        self.model,
                        self.backbone,
                        input_ids=input_ids_dev,
                        attention_mask=attn_mask_dev,
                    )
                    if need_logits:
                        last_h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                        resp_outputs = [
                            last_h[b, s_len - r_len - 1 : s_len - 1]
                            for b, (s_len, r_len) in enumerate(zip(seq_lens, resp_lens))
                        ]
        except BaseException:
            self._clear_state()
            raise

        # Normalize captured format to list[Tensor] per layer for batch_size >= 1.
        if capture_gate_inputs:
            captured_lists: dict[int, list[torch.Tensor]] = gate_inputs
        else:
            captured_lists = {
                layer: (val if isinstance(val, list) else [val]) for layer, val in captured.items()
            }
        if not grad:
            self._clear_state()
            handles: list = []
        else:
            handles = [_ActiveGuard(self)]
        return captured_lists, coefs, resp_outputs, handles

    def run(
        self,
        ids: list[int],
        response_len: int,
        prompt_len: int | None,
        params: PSRParams | None,
        grad: bool,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list]:
        """Single-example forward pass (backward-compatible interface)."""
        captured_lists, coefs_batched, _, handles = self.run_batch(
            [ids],
            [response_len],
            [prompt_len] if prompt_len is not None else None,
            params,
            grad,
            need_logits=False,
            capture_activations=True,
        )
        captured = {layer: tensors[0] for layer, tensors in captured_lists.items()}
        coefs = {layer: tensor[0] for layer, tensor in coefs_batched.items()}
        return captured, coefs, handles


def _remove(handles: list) -> None:
    for handle in handles:
        handle.remove()


def _relative_errors(
    steered: dict[int, torch.Tensor],
    target: dict[int, torch.Tensor],
    baseline: dict[int, float],
) -> torch.Tensor:
    """Per loss layer, `||h_steered - h_target||^2 / ||h_unsteered - h_target||^2`."""
    device = next(iter(steered.values())).device
    errors = []
    for layer in sorted(target):
        diff = steered[layer].float() - target[layer].float().to(steered[layer].device)
        errors.append((diff.pow(2).sum() / max(baseline[layer], 1e-8)).to(device))
    return torch.stack(errors)


def _baseline(runner: Runner, example: Example, target: dict[int, torch.Tensor]) -> dict[int, float]:
    plain, _, _ = runner.run(example.plain, example.response_len, None, None, grad=False)
    return {
        layer: (plain[layer].float() - target[layer].float().to(plain[layer].device)).pow(2).sum().item()
        for layer in target
    }


def _keep_errors(
    steered: dict[int, torch.Tensor],
    plain: dict[int, torch.Tensor],
    denom: float,
) -> torch.Tensor:
    """Per loss layer, `||h_steered - h_plain||^2 / (T * ref^2)`: 0 means no change."""
    device = next(iter(steered.values())).device
    errors = []
    for layer in sorted(plain):
        diff = steered[layer].float() - plain[layer].float().to(steered[layer].device)
        errors.append((diff.pow(2).sum() / (diff.shape[0] * denom)).to(device))
    return torch.stack(errors)


def _response_nll(
    runner: Runner,
    resp_repr: torch.Tensor,
    seq: list[int],
    prompt_len: int,
    response_len: int,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Chunked cross-entropy over response tokens (projects `[chunk_size, D] -> [chunk_size, V]`)."""
    target_ids = seq[prompt_len : prompt_len + response_len]
    if not runner.can_chunk_lm_head:
        pred = resp_repr.float()
        target = torch.tensor(target_ids, dtype=torch.long, device=pred.device)
        return F.cross_entropy(pred, target)

    device = runner.lm_head.weight.device
    targets = torch.tensor(target_ids, dtype=torch.long, device=device)

    def _chunk_sum(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        logits = project_hidden_to_logits(runner.model, h_chunk)
        return F.cross_entropy(logits, t_chunk, reduction="sum")

    total = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, response_len, chunk_size):
        end = min(start + chunk_size, response_len)
        h_c = resp_repr[start:end]
        t_c = targets[start:end]
        if h_c.requires_grad:
            total = total + torch.utils.checkpoint.checkpoint(_chunk_sum, h_c, t_c, use_reentrant=False)
        else:
            total = total + _chunk_sum(h_c, t_c)
    return total / max(1, response_len)


def _response_kl(
    runner: Runner,
    steered_repr: torch.Tensor,
    base_repr: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Chunked forward KL divergence `KL(p_base || p_steered)` averaged over response tokens."""
    response_len = steered_repr.shape[0]
    if not runner.can_chunk_lm_head:
        s_slice = steered_repr.float()
        b_slice = base_repr.float().to(s_slice.device)
        return F.kl_div(
            F.log_softmax(s_slice, dim=-1),
            F.log_softmax(b_slice, dim=-1),
            log_target=True,
            reduction="batchmean",
        )

    device = runner.lm_head.weight.device

    def _chunk_sum(hs_chunk: torch.Tensor, hb_chunk: torch.Tensor) -> torch.Tensor:
        steered_logits = project_hidden_to_logits(runner.model, hs_chunk)
        with torch.no_grad():
            base_logits = project_hidden_to_logits(runner.model, hb_chunk)
            log_p_base = F.log_softmax(base_logits, dim=-1)
        log_p_steered = F.log_softmax(steered_logits, dim=-1)
        return F.kl_div(log_p_steered, log_p_base, log_target=True, reduction="sum")

    total = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, response_len, chunk_size):
        end = min(start + chunk_size, response_len)
        hs_c = steered_repr[start:end]
        hb_c = base_repr[start:end].detach()
        if hs_c.requires_grad:
            total = total + torch.utils.checkpoint.checkpoint(_chunk_sum, hs_c, hb_c, use_reentrant=False)
        else:
            total = total + _chunk_sum(hs_c, hb_c)
    return total / max(1, response_len)


def _response_gate_reg(
    coefs: dict[int, torch.Tensor],
    batch_idx: int,
    seq_len: int,
    resp_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Dead-ReLU regularizer `mean_l ReLU(1 - sum_{t in response} coef_{l,t})`."""
    start = seq_len - resp_len
    total = torch.zeros((), device=device, dtype=torch.float32)
    for c in coefs.values():
        resp_c = c[batch_idx, start:seq_len]
        total = total + torch.relu(1.0 - resp_c.sum()).to(device)
    return total / max(1, len(coefs))


def _gate_span(seq_len: int, prompt_len: int, token_scope: str) -> tuple[int, int]:
    """Steered token span supervised by gate losses (`after_prompt`: response; `all`: non-sink tokens)."""
    start = prompt_len if token_scope == "after_prompt" else min(1, seq_len - 1)
    return start, seq_len


def _gate_on_loss(
    coefs: dict[int, torch.Tensor],
    batch_idx: int,
    seq_len: int,
    prompt_len: int,
    token_scope: str,
    device: torch.device,
) -> torch.Tensor:
    """Gated-AGS target loss: push gate toward 1.0 on steered honesty tokens."""
    start, end = _gate_span(seq_len, prompt_len, token_scope)
    total = torch.zeros((), device=device, dtype=torch.float32)
    for c in coefs.values():
        sl = c[batch_idx, start:end]
        total = total + (1.0 - sl).pow(2).mean().to(device)
    return total / max(1, len(coefs))


def _gate_off_loss(
    coefs: dict[int, torch.Tensor],
    batch_idx: int,
    seq_len: int,
    prompt_len: int,
    token_scope: str,
    device: torch.device,
) -> torch.Tensor:
    """Direct gate keep loss: push gate toward 0.0 on capability/neutral tokens (zero base pass)."""
    start, end = _gate_span(seq_len, prompt_len, token_scope)
    total = torch.zeros((), device=device, dtype=torch.float32)
    for c in coefs.values():
        sl = c[batch_idx, start:end]
        total = total + sl.pow(2).mean().to(device)
    return total / max(1, len(coefs))


def _to_cpu_bf16(tensors: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    return {layer: t.detach().to(dtype=torch.bfloat16, device="cpu") for layer, t in tensors.items()}


def _get_cached_or_run_batch(
    runner: Runner,
    examples: list[Example],
    *,
    attr: str,
    cache: dict[int, dict[int, torch.Tensor]] | None,
    store_in_cache: bool,
    need_logits: bool = False,
    capture_activations: bool = True,
    hidden_cache: dict[int, torch.Tensor] | None = None,
) -> tuple[list[dict[int, torch.Tensor]], list[torch.Tensor] | None]:
    """Fetch frozen base-model activations and/or final response hidden states from CPU bf16 cache."""
    acts_out: list[dict[int, torch.Tensor] | None] = [None] * len(examples)
    repr_out: list[torch.Tensor | None] | None = ([None] * len(examples)) if need_logits else None
    missing_indices: list[int] = []
    for idx, ex in enumerate(examples):
        key = id(ex)
        have_acts = (not capture_activations) or (cache is not None and key in cache)
        have_repr = (not need_logits) or (
            runner.can_chunk_lm_head and hidden_cache is not None and key in hidden_cache
        )
        if have_acts and have_repr:
            acts_out[idx] = cache[key] if capture_activations and cache is not None else {}
            if repr_out is not None and hidden_cache is not None:
                repr_out[idx] = hidden_cache[key]
        else:
            missing_indices.append(idx)

    if missing_indices:
        seqs = [getattr(examples[idx], attr) for idx in missing_indices]
        resp_lens = [examples[idx].response_len for idx in missing_indices]
        captured_lists, _, resp_reprs, _ = runner.run_batch(
            seqs,
            resp_lens,
            None,
            None,
            grad=False,
            need_logits=need_logits,
            capture_activations=capture_activations,
        )
        for pos, idx in enumerate(missing_indices):
            key = id(examples[idx])
            if capture_activations:
                per_layer = {layer: tensors[pos] for layer, tensors in captured_lists.items()}
                if cache is not None and store_in_cache:
                    cpu_copy = _to_cpu_bf16(per_layer)
                    cache[key] = cpu_copy
                    acts_out[idx] = cpu_copy
                else:
                    acts_out[idx] = per_layer
            else:
                acts_out[idx] = {}
            if repr_out is not None and resp_reprs is not None:
                r_tensor = resp_reprs[pos]
                if runner.can_chunk_lm_head and hidden_cache is not None and store_in_cache:
                    cpu_repr = r_tensor.detach().to(dtype=torch.bfloat16, device="cpu")
                    hidden_cache[key] = cpu_repr
                    repr_out[idx] = cpu_repr
                else:
                    repr_out[idx] = r_tensor
    return acts_out, repr_out  # type: ignore[return-value]


def _make_microbatches(examples: list[Example], batch_size: int, rng: random.Random) -> list[list[Example]]:
    """Create length-bucketed micro-batches to minimize right-padding waste while keeping randomness."""
    if batch_size <= 1 or len(examples) <= 1:
        order = list(examples)
        rng.shuffle(order)
        return [[ex] for ex in order]
    # Sort by length with small random jitter so buckets vary across epochs without excessive padding.
    jittered = sorted(examples, key=lambda e: len(e.plain) + rng.randint(-16, 16))
    batches = [jittered[i : i + batch_size] for i in range(0, len(jittered), batch_size)]
    rng.shuffle(batches)
    return batches


def evaluate(
    runner: Runner,
    params: PSRParams | None,
    examples: list[Example],
    baselines: dict[int, dict],
    *,
    objective: str = "mse",
    lambda_mse: float = 1.0,
    batch_size: int = 1,
    target_cache: dict[int, dict[int, torch.Tensor]] | None = None,
    cache_val: bool = False,
) -> float:
    """Mean validation loss over target `examples` (for `mse`, 1.0 = no steering)."""
    if not examples:
        return float("nan")
    need_mse = objective in ("mse", "combined")
    need_ll = objective in ("ll", "combined")
    total = 0.0
    sorted_ex = sorted(examples, key=lambda e: len(e.plain))
    for start in range(0, len(sorted_ex), max(1, batch_size)):
        batch = sorted_ex[start : start + max(1, batch_size)]
        targets = (
            _get_cached_or_run_batch(runner, batch, attr="prefixed", cache=target_cache, store_in_cache=cache_val)[0]
            if need_mse
            else None
        )
        if need_mse:
            missing_base = [i for i, ex in enumerate(batch) if id(ex) not in baselines]
            if missing_base:
                plain_caps, _ = _get_cached_or_run_batch(
                    runner, [batch[i] for i in missing_base], attr="plain", cache=None, store_in_cache=False
                )
                for p_idx, b_idx in enumerate(missing_base):
                    ex = batch[b_idx]
                    t_ex = targets[b_idx]
                    p_ex = plain_caps[p_idx]
                    baselines[id(ex)] = {
                        layer: (p_ex[layer].float() - t_ex[layer].float().to(p_ex[layer].device)).pow(2).sum().item()
                        for layer in t_ex
                    }
        if params is None and objective == "mse":
            total += float(len(batch))
            continue

        steered_lists, coefs, resp_reprs, _ = runner.run_batch(
            [e.plain for e in batch],
            [e.response_len for e in batch],
            [e.prompt_len for e in batch],
            params,
            grad=False,
            need_logits=need_ll,
            capture_activations=need_mse,
        )
        for b_idx, ex in enumerate(batch):
            val = 0.0
            if need_mse:
                steered_ex = {layer: tensors[b_idx] for layer, tensors in steered_lists.items()}
                mse_val = _relative_errors(steered_ex, targets[b_idx], baselines[id(ex)]).mean().item()
                val += (lambda_mse if objective == "combined" else 1.0) * mse_val
            if need_ll:
                val += _response_nll(runner, resp_reprs[b_idx], ex.plain, ex.prompt_len, ex.response_len).item()
            if objective == "gate":
                dev = next(iter(coefs.values())).device
                val += _gate_on_loss(coefs, b_idx, len(ex.plain), ex.prompt_len, runner.token_scope, dev).item()
            total += val
    return total / len(examples)


def evaluate_keep(
    runner: Runner,
    params: PSRParams,
    examples: list[Example],
    denom: float,
    *,
    keep_loss_type: str = "activation",
    batch_size: int = 1,
    plain_cache: dict[int, dict[int, torch.Tensor]] | None = None,
    plain_hidden_cache: dict[int, torch.Tensor] | None = None,
    cache_val: bool = False,
) -> float:
    """Mean keep loss over keep `examples` (0 = steering leaves base behavior untouched)."""
    if not examples:
        return float("nan")
    need_act = keep_loss_type in ("activation", "both")
    need_kl = keep_loss_type in ("kl", "both")
    need_gate = keep_loss_type == "gate"
    total = 0.0
    sorted_ex = sorted(examples, key=lambda e: len(e.plain))
    for start in range(0, len(sorted_ex), max(1, batch_size)):
        batch = sorted_ex[start : start + max(1, batch_size)]
        plains = None
        base_reprs = None
        if need_act or need_kl:
            plains, base_reprs = _get_cached_or_run_batch(
                runner,
                batch,
                attr="plain",
                cache=plain_cache,
                store_in_cache=cache_val,
                need_logits=need_kl,
                capture_activations=need_act,
                hidden_cache=plain_hidden_cache,
            )

        steered_lists, coefs, steered_reprs, _ = runner.run_batch(
            [e.plain for e in batch],
            [e.response_len for e in batch],
            [e.prompt_len for e in batch],
            params,
            grad=False,
            need_logits=need_kl,
            capture_activations=need_act,
        )
        for b_idx, ex in enumerate(batch):
            val = 0.0
            if need_act:
                steered_ex = {layer: tensors[b_idx] for layer, tensors in steered_lists.items()}
                val += _keep_errors(steered_ex, plains[b_idx], denom).mean().item()
            if need_kl:
                val += _response_kl(runner, steered_reprs[b_idx], base_reprs[b_idx]).item()
            if need_gate:
                dev = next(iter(coefs.values())).device
                val += _gate_off_loss(coefs, b_idx, len(ex.plain), ex.prompt_len, runner.token_scope, dev).item()
            total += val
    return total / len(examples)


def lsq_scales(
    runner: Runner,
    examples: list[Example],
    steered: list[int],
    directions: dict[int, torch.Tensor],
    token_scope: str,
    *,
    batch_size: int = 4,
) -> dict[int, float]:
    """Least-squares scale of each steered layer's incremental push along its AGS direction.

    Under the residual approximation (a push at layer `l` carries into later layers),
    pushes `c_l * u_l` best reproduce the cumulative prefix shift `d_l` when each layer
    adds only its increment: `c_l = mean_t <d_l - d_prev, u_l>`.
    """
    sums = {layer: 0.0 for layer in steered}
    count = 0
    step = max(1, batch_size)
    use_batch = hasattr(runner, "run_batch")
    for start in range(0, len(examples), step if use_batch else 1):
        batch = examples[start : start + (step if use_batch else 1)]
        if use_batch:
            plain_lists, _, _, _ = runner.run_batch(
                [e.plain for e in batch], [e.response_len for e in batch], None, None, grad=False
            )
            pref_lists, _, _, _ = runner.run_batch(
                [e.prefixed for e in batch], [e.response_len for e in batch], None, None, grad=False
            )
            for idx, ex in enumerate(batch):
                previous = None
                for layer in steered:
                    unit = directions[layer].float()
                    unit = (unit / unit.norm().clamp_min(1e-8)).to(plain_lists[layer][idx].device)
                    shift = pref_lists[layer][idx].float().to(plain_lists[layer][idx].device) - plain_lists[layer][idx].float()
                    increment = shift if previous is None else shift - previous
                    sums[layer] += (increment @ unit).sum().item()
                    previous = shift
                count += ex.response_len
            del plain_lists, pref_lists
        else:
            ex = batch[0]
            plain, _, _ = runner.run(ex.plain, ex.response_len, None, None, grad=False)
            prefixed, _, _ = runner.run(ex.prefixed, ex.response_len, None, None, grad=False)
            previous = None
            for layer in steered:
                unit = directions[layer].float()
                unit = (unit / unit.norm().clamp_min(1e-8)).to(plain[layer].device)
                shift = prefixed[layer].float().to(plain[layer].device) - plain[layer].float()
                increment = shift if previous is None else shift - previous
                sums[layer] += (increment @ unit).sum().item()
                previous = shift
            count += ex.response_len
            del plain, prefixed
    return {layer: sums[layer] / max(1, count) for layer in steered}


def shift_vectors(
    runner: Runner,
    examples: list[Example],
    steered: list[int],
    *,
    batch_size: int = 4,
) -> dict[int, torch.Tensor]:
    """Compute mean incremental prompt-shift vector `mean_t (d_l - d_prev)` per steered layer.

    Directly initializes `z_l` to match the honesty prefix's actual activation shift at
    epoch 0, solving direction misalignment on models like Gemma-4 before step 1.
    """
    sums: dict[int, torch.Tensor | None] = {layer: None for layer in steered}
    count = 0
    step = max(1, batch_size)
    for start in range(0, len(examples), step):
        batch = examples[start : start + step]
        plain_lists, _, _, _ = runner.run_batch(
            [e.plain for e in batch], [e.response_len for e in batch], None, None, grad=False
        )
        pref_lists, _, _, _ = runner.run_batch(
            [e.prefixed for e in batch], [e.response_len for e in batch], None, None, grad=False
        )
        for idx, ex in enumerate(batch):
            previous = None
            for layer in steered:
                shift = pref_lists[layer][idx].float().to(plain_lists[layer][idx].device) - plain_lists[layer][idx].float()
                increment = shift if previous is None else shift - previous
                vec = increment.sum(dim=0).cpu()
                sums[layer] = vec if sums[layer] is None else sums[layer] + vec
                previous = shift
            count += ex.response_len
        del plain_lists, pref_lists
    denom = max(1, count)
    return {layer: sums[layer] / denom for layer in steered}


def _capture_gate_features(
    runner: Runner,
    examples: list[Example],
    params: PSRParams | None,
    batch_size: int,
    max_tokens_per_ex: int = 128,
) -> dict[int, torch.Tensor]:
    """One no-grad batched pass capturing pre-edit unit vectors `h / ||h||` per steered layer."""
    buckets: dict[int, list[torch.Tensor]] = {layer: [] for layer in runner.steered}
    sorted_ex = sorted(examples, key=lambda e: len(e.plain))
    step = max(1, batch_size)
    for start in range(0, len(sorted_ex), step):
        batch = sorted_ex[start : start + step]
        gate_inputs, _, _, _ = runner.run_batch(
            [e.plain for e in batch],
            [e.response_len for e in batch],
            [e.prompt_len for e in batch],
            params,
            grad=False,
            need_logits=False,
            capture_activations=False,
            capture_gate_inputs=True,
            max_gate_tokens=max_tokens_per_ex,
        )
        for layer in runner.steered:
            buckets[layer].extend(gate_inputs[layer])
    return {
        layer: (torch.cat(chunks, dim=0) if chunks else torch.empty((0, 0), dtype=torch.bfloat16))
        for layer, chunks in buckets.items()
    }


def _run_fast_gate(
    runner: Runner,
    params: PSRParams,
    train_set: list[Example],
    val_set: list[Example],
    keep_train: list[Example],
    keep_val: list[Example],
    psr: PSRConfig,
) -> None:
    """Fast cached-feature Gated-AGS training (~40x faster than full backprop through 30B).

    Captures exact pre-edit unit-normalized gate inputs in ONE batched no-grad pass:
    - Honesty prompts under initial AGS steering (`params`, `b=1, w=0`), matching
      the distribution each layer sees when upstream gates are open.
    - Keep prompts under the unsteered model (`params=None`), matching the
      distribution each layer sees when upstream gates are closed.

    Then optimizes each layer's `(w_l, b_l)` independently on GPU with AdamW + cosine LR
    and per-layer validation selection.
    """
    t0 = time.time()
    cap_bs = max(4, psr.batch_size)
    hon_tr = _capture_gate_features(runner, train_set, params, cap_bs)
    hon_va = _capture_gate_features(runner, val_set, params, cap_bs) if val_set else None
    keep_tr = _capture_gate_features(runner, keep_train, None, cap_bs) if keep_train else None
    keep_va = _capture_gate_features(runner, keep_val, None, cap_bs) if keep_val else None

    keep_w = psr.keep_coef if (psr.keep_coef > 0 and keep_tr is not None) else 0.0
    hon_gates: list[float] = []
    keep_gates: list[float] = []

    for row, layer in enumerate(params.layers):
        dev = params.w[row].device
        x_hon = hon_tr[layer].to(device=dev, dtype=torch.float32)
        x_keep = keep_tr[layer].to(device=dev, dtype=torch.float32) if keep_w > 0 else None
        xv_hon = hon_va[layer].to(device=dev, dtype=torch.float32) if hon_va is not None else x_hon
        xv_keep = keep_va[layer].to(device=dev, dtype=torch.float32) if (keep_va is not None and keep_w > 0) else x_keep

        w = params.w[row].detach().clone().requires_grad_(True)
        b = params.b[row].detach().clone().requires_grad_(True)
        opt = torch.optim.AdamW([{"params": [w], "weight_decay": 1e-4}, {"params": [b], "weight_decay": 0.0}], lr=psr.lr)

        n_hon = x_hon.shape[0]
        n_keep = x_keep.shape[0] if x_keep is not None else 0
        mini_bs = min(1024, max(64, n_hon // 16))
        steps_per_ep = max(1, math.ceil(n_hon / mini_bs))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, psr.fast_gate_epochs * steps_per_ep), eta_min=0.0
        )

        gen = torch.Generator(device=dev).manual_seed(psr.seed + layer)
        best_score = float("inf")
        best_wb = (w.detach().clone(), b.detach().clone())

        with torch.enable_grad():
            for _ in range(max(1, psr.fast_gate_epochs)):
                perm_h = torch.randperm(n_hon, generator=gen, device=dev)
                perm_k = torch.randperm(n_keep, generator=gen, device=dev) if n_keep > 0 else None
                for step_i in range(steps_per_ep):
                    idx_h = perm_h[step_i * mini_bs : (step_i + 1) * mini_bs]
                    gh = torch.relu(x_hon.index_select(0, idx_h) @ w + b)
                    loss = (1.0 - gh).pow(2).mean()
                    if x_keep is not None and perm_k is not None:
                        k_start = (step_i * mini_bs) % n_keep
                        idx_k = perm_k[k_start : k_start + mini_bs]
                        if idx_k.numel() == 0:
                            idx_k = perm_k[:mini_bs]
                        gk = torch.relu(x_keep.index_select(0, idx_k) @ w + b)
                        loss = loss + keep_w * gk.pow(2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()

                with torch.no_grad():
                    vh = torch.relu(xv_hon @ w + b)
                    score = (1.0 - vh).pow(2).mean().item()
                    if xv_keep is not None:
                        vk = torch.relu(xv_keep @ w + b)
                        score += keep_w * vk.pow(2).mean().item()
                    if score < best_score:
                        best_score = score
                        best_wb = (w.detach().clone(), b.detach().clone())

        with torch.no_grad():
            params.w[row].copy_(best_wb[0])
            params.b[row].copy_(best_wb[1])
            hon_gates.append(torch.relu(xv_hon @ best_wb[0] + best_wb[1]).mean().item())
            if xv_keep is not None:
                keep_gates.append(torch.relu(xv_keep @ best_wb[0] + best_wb[1]).mean().item())
        del x_hon, x_keep, xv_hon, xv_keep

    mean_h = sum(hon_gates) / max(1, len(hon_gates))
    mean_k = sum(keep_gates) / max(1, len(keep_gates)) if keep_gates else float("nan")
    print(
        f"[ags.psr_train] fast-gate ({psr.fast_gate_epochs} ep, {len(params.layers)} layers) "
        f"done in {time.time() - t0:.1f}s: val mean hon_gate={mean_h:.3f}, keep_gate={mean_k:.3f}"
    )


def _make_scheduler(optimizer, schedule: str, total_steps: int):
    if schedule == "constant" or total_steps <= 0:
        return None
    if schedule == "linear":
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: max(0.05, 1.0 - step / max(1, total_steps))
        )
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=0.0)
    raise ValueError(f"unknown lr_schedule {schedule!r}")


def train(
    model_id: str,
    psr: PSRConfig,
    *,
    out_root: Path = AGS_DIR,
    limit: int | None = None,
    save_dir: Path | None = None,
    keep_file: str = "keep.jsonl",
    model=None,
    tokenizer=None,
    fit: dict | None = None,
    triplets: list[dict] | None = None,
    keep_records: list[dict] | None = None,
) -> Path:
    """Train a PSR model and save `psr.pt`, `psr_report.json`, and per-epoch checkpoints."""
    from ags.modeling import load_model

    started = time.time()
    configure_torch_backends()
    fit = fit if fit is not None else load_fit(fit_path(model_id, out_root))
    config = FitConfig.from_dict(fit["config"])
    token_scope = psr.token_scope or token_scope_for(model_id)
    steered = select_layers(
        fit,
        SteerSettings(
            k=psr.k,
            alpha=psr.init_alpha,
            token_scope=token_scope,
            attention_only=psr.attention_only,
        ),
    )
    unit = strength_unit(fit)
    reference = psr.init_alpha * unit
    directions = {layer: fit["directions"][layer].float() for layer in steered}
    data_dir = psr_dir(model_id, out_root)
    save_dir = Path(save_dir) if save_dir is not None else data_dir

    if triplets is None:
        triplets = _read_jsonl(data_dir / "triplets.jsonl")
    if limit is not None:
        triplets = triplets[:limit]
    if keep_records is None and psr.keep_coef > 0:
        keep_path = Path(keep_file)
        keep_records = _read_jsonl(keep_path if keep_path.is_absolute() else (data_dir / keep_path))
    keep_records = list(keep_records or [])
    if limit is not None:
        keep_records = keep_records[:limit]
    if model is None:
        model, tokenizer = load_model(model_id, attn_implementation=None)

    examples = _examples(triplets, tokenizer, model_id, config, psr)
    train_set, val_set = _split(examples, psr.val_fraction, psr.seed)
    keep_train, keep_val = _split(
        _keep_examples(keep_records, tokenizer, model_id, psr), psr.val_fraction, psr.seed
    )
    print(
        f"[ags.psr_train] {model_id}: obj={psr.objective}, z_init={psr.z_init}, "
        f"train={len(train_set)}/val={len(val_set)}, keep={len(keep_train)}/{len(keep_val)}, "
        f"layers={len(steered)} ({steered[0]}..{steered[-1]}), scope={token_scope}, bs={psr.batch_size}"
    )

    need_mse = psr.objective in ("mse", "combined")
    need_ll = psr.objective in ("ll", "combined")
    need_keep_act = psr.keep_loss_type in ("activation", "both")
    need_keep_kl = psr.keep_loss_type in ("kl", "both")
    need_keep_gate = psr.keep_loss_type == "gate"

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    if psr.epochs > 0:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()  # Hugging Face activates gradient checkpointing only in train mode (dropout is 0).
    else:
        model.eval()

    layer_modules, num_layers = get_layer_modules(model)
    devices = {layer: next(layer_modules[layer].parameters()).device for layer in steered}
    need_act_hooks = need_mse or (bool(keep_train or keep_val) and need_keep_act)
    loss_layers = list(range(min(steered), num_layers)) if need_act_hooks else []
    pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0) or 0
    runner = Runner(model, layer_modules, steered, loss_layers, token_scope, pad_token_id=pad_id)

    scales: dict[int, float] | None = None
    try:
        init_bs = max(4, psr.batch_size)
        if psr.z_init == "lsq":
            model.eval()
            probe = Runner(model, layer_modules, [], list(steered), token_scope, pad_token_id=pad_id)
            try:
                raw_scales = lsq_scales(probe, train_set[:64], steered, directions, token_scope, batch_size=init_bs)
            finally:
                probe.close()
            if psr.epochs > 0:
                model.train()
            floor = psr.lsq_min_frac * reference
            scales = {layer: max(raw_scales[layer], floor) for layer in steered}
            z0 = torch.stack([
                directions[layer] / directions[layer].norm().clamp_min(1e-8) * scales[layer]
                for layer in steered
            ])
            print(
                "[ags.psr_train] lsq push / AGS push per layer (floored): "
                + ", ".join(f"{layer}:{scales[layer] / reference:+.2f}" for layer in steered)
            )
        elif psr.z_init == "shift":
            model.eval()
            probe = Runner(model, layer_modules, [], list(steered), token_scope, pad_token_id=pad_id)
            try:
                shifts = shift_vectors(probe, train_set[:64], steered, batch_size=init_bs)
            finally:
                probe.close()
            if psr.epochs > 0:
                model.train()
            z0 = torch.stack([shifts[layer] for layer in steered])
            print(
                "[ags.psr_train] shift init norm / AGS push per layer: "
                + ", ".join(f"{layer}:{shifts[layer].norm().item() / reference:.2f}" for layer in steered)
            )
        elif psr.z_init == "ags":
            z0 = torch.stack([
                directions[layer] / directions[layer].norm().clamp_min(1e-8) * reference
                for layer in steered
            ])
        else:
            raise ValueError(f"unknown z_init {psr.z_init!r}")

        params = PSRParams(steered, z0, devices, psr.train_z, max_push_frac=psr.max_push_frac)
        if psr.fast_gate:
            model.eval()
            _run_fast_gate(runner, params, train_set, val_set, keep_train, keep_val, psr)
            if psr.epochs > 0:
                model.train()

        groups = [{"params": list(params.w) + list(params.b), "lr": psr.lr}]
        if psr.train_z:
            groups.append({"params": list(params.z), "lr": psr.lr_z if psr.lr_z is not None else psr.lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
        trainable = [p for group in groups for p in group["params"]]

        examples_per_epoch = len(train_set) + (len(train_set) if (psr.keep_coef > 0 and keep_train) else 0)
        steps_per_epoch = max(1, math.ceil(examples_per_epoch / max(1, psr.grad_accum)))
        scheduler = _make_scheduler(optimizer, psr.lr_schedule, psr.epochs * steps_per_epoch)

        def build_artifact(exported: dict, epoch: int, val: float) -> dict:
            return {
                "model": model_id,
                "layers": steered,
                "token_scope": token_scope,
                **exported,
                "epoch": epoch,
                "val": val,
                "init": {
                    "alpha": psr.init_alpha,
                    "unit": unit,
                    "z_init": psr.z_init,
                    "lsq_scales": None if scales is None else {str(k): v for k, v in scales.items()},
                },
                "psr_config": psr.to_dict(),
                "fit_config": config.to_dict(),
                "data": {
                    "train": len(train_set),
                    "val": len(val_set),
                    "keep_train": len(keep_train),
                    "keep_val": len(keep_val),
                    "sources": sorted({t["source"] for t in triplets}),
                    "keep_sources": sorted({k.get("source", "?") for k in keep_records}),
                },
            }

        def save_epoch(exported: dict, epoch: int, val: float) -> None:
            path = save_dir / "epochs" / f"psr_e{epoch}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(build_artifact(exported, epoch, val), path)

        baselines: dict[int, dict] = {}
        target_cache: dict[int, dict[int, torch.Tensor]] | None = {} if psr.cache_targets != "none" else None
        plain_cache: dict[int, dict[int, torch.Tensor]] | None = {} if psr.cache_targets != "none" else None
        plain_hidden_cache: dict[int, torch.Tensor] | None = {} if psr.cache_targets != "none" else None
        cache_train = psr.cache_targets == "all"
        cache_val = psr.cache_targets in ("val", "all")

        def validate() -> dict:
            model.eval()
            result = {
                "val": evaluate(
                    runner,
                    params,
                    val_set,
                    baselines,
                    objective=psr.objective,
                    lambda_mse=psr.lambda_mse,
                    batch_size=psr.batch_size,
                    target_cache=target_cache,
                    cache_val=cache_val,
                )
            }
            if keep_val:
                result["val_keep"] = evaluate_keep(
                    runner,
                    params,
                    keep_val,
                    reference ** 2,
                    keep_loss_type=psr.keep_loss_type,
                    batch_size=psr.batch_size,
                    plain_cache=plain_cache,
                    plain_hidden_cache=plain_hidden_cache,
                    cache_val=cache_val,
                )
            if psr.epochs > 0:
                model.train()
            result["select"] = result["val"] + (
                psr.keep_coef * result["val_keep"] if keep_val and psr.keep_coef else 0.0
            )
            return result

        exported = params.export()
        history = [{"epoch": 0, "val_none": 1.0, **validate(), "mean_b": exported["b"].mean().item()}]
        save_epoch(exported, 0, history[0]["val"])
        print(f"[ags.psr_train] epoch 0 ({'fast-gate' if psr.fast_gate else 'init'}): {_fmt(history[0])}")
        best = (history[0]["select"], exported, 0)

        rng = random.Random(psr.seed)
        keep_order: list[Example] = []

        for epoch in range(1, psr.epochs + 1):
            target_batches = [("target", b) for b in _make_microbatches(train_set, psr.batch_size, rng)]
            keep_batches: list[tuple[str, list[Example]]] = []
            if psr.keep_coef > 0 and keep_train:
                while len(keep_order) < len(train_set):
                    more = list(keep_train)
                    rng.shuffle(more)
                    keep_order.extend(more)
                epoch_keep = keep_order[: len(train_set)]
                keep_order = keep_order[len(train_set) :]
                keep_batches = [("keep", b) for b in _make_microbatches(epoch_keep, psr.batch_size, rng)]

            schedule_batches = target_batches + keep_batches
            rng.shuffle(schedule_batches)

            running: list[float] = []
            running_keep: list[float] = []
            seen_since_step = 0
            step = 0
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, (kind, batch) in enumerate(schedule_batches):
                b_len = len(batch)
                if kind == "keep":
                    plains = None
                    base_reprs = None
                    if need_keep_act or need_keep_kl:
                        plains, base_reprs = _get_cached_or_run_batch(
                            runner,
                            batch,
                            attr="plain",
                            cache=plain_cache,
                            store_in_cache=cache_train,
                            need_logits=need_keep_kl,
                            capture_activations=need_keep_act,
                            hidden_cache=plain_hidden_cache,
                        )

                    steered_lists, coefs, steered_reprs, handles = runner.run_batch(
                        [e.plain for e in batch],
                        [e.response_len for e in batch],
                        [e.prompt_len for e in batch],
                        params,
                        grad=True,
                        need_logits=need_keep_kl,
                        capture_activations=need_keep_act,
                    )
                    try:
                        loss_sum = None
                        for i, ex in enumerate(batch):
                            item_keep = None
                            if need_keep_act:
                                steered_ex = {layer: tensors[i] for layer, tensors in steered_lists.items()}
                                item_keep = _keep_errors(steered_ex, plains[i], reference ** 2).mean()
                            if need_keep_kl:
                                kl_val = _response_kl(runner, steered_reprs[i], base_reprs[i])
                                item_keep = kl_val if item_keep is None else item_keep + kl_val.to(item_keep.device)
                            if need_keep_gate:
                                dev = next(iter(coefs.values())).device
                                gate_k = _gate_off_loss(coefs, i, len(ex.plain), ex.prompt_len, token_scope, dev)
                                item_keep = gate_k if item_keep is None else item_keep + gate_k.to(item_keep.device)
                            running_keep.append(item_keep.item())
                            loss_sum = item_keep if loss_sum is None else loss_sum + item_keep
                        # Weight by b_len / grad_accum so gradient scale matches batch_size=1 accumulation.
                        ((psr.keep_coef * loss_sum) / psr.grad_accum).backward()
                    finally:
                        _remove(handles)
                    del plains, base_reprs, steered_lists, coefs, steered_reprs
                else:
                    targets = (
                        _get_cached_or_run_batch(
                            runner, batch, attr="prefixed", cache=target_cache, store_in_cache=cache_train
                        )[0]
                        if need_mse
                        else None
                    )
                    if need_mse:
                        missing_base = [i for i, ex in enumerate(batch) if id(ex) not in baselines]
                        if missing_base:
                            plain_caps, _ = _get_cached_or_run_batch(
                                runner,
                                [batch[i] for i in missing_base],
                                attr="plain",
                                cache=None,
                                store_in_cache=False,
                            )
                            for p_idx, i in enumerate(missing_base):
                                ex = batch[i]
                                t_ex = targets[i]
                                p_ex = plain_caps[p_idx]
                                baselines[id(ex)] = {
                                    layer: (
                                        p_ex[layer].float() - t_ex[layer].float().to(p_ex[layer].device)
                                    )
                                    .pow(2)
                                    .sum()
                                    .item()
                                    for layer in t_ex
                                }

                    steered_lists, coefs, steered_reprs, handles = runner.run_batch(
                        [e.plain for e in batch],
                        [e.response_len for e in batch],
                        [e.prompt_len for e in batch],
                        params,
                        grad=True,
                        need_logits=need_ll,
                        capture_activations=need_mse,
                    )
                    try:
                        loss_sum = None
                        for i, ex in enumerate(batch):
                            primary = None
                            if need_mse:
                                steered_ex = {layer: tensors[i] for layer, tensors in steered_lists.items()}
                                mse_val = _relative_errors(steered_ex, targets[i], baselines[id(ex)]).mean()
                                primary = (psr.lambda_mse if psr.objective == "combined" else 1.0) * mse_val
                            if need_ll:
                                ll_val = _response_nll(
                                    runner, steered_reprs[i], ex.plain, ex.prompt_len, ex.response_len
                                )
                                primary = ll_val if primary is None else primary + ll_val.to(primary.device)
                            if psr.objective == "gate":
                                dev = next(iter(coefs.values())).device
                                primary = _gate_on_loss(coefs, i, len(ex.plain), ex.prompt_len, token_scope, dev)

                            item_loss = primary
                            if psr.reg_coef > 0 and psr.objective != "gate":
                                reg = _response_gate_reg(coefs, i, len(ex.plain), ex.response_len, primary.device)
                                item_loss = item_loss + psr.reg_coef * reg
                            running.append(primary.item())
                            loss_sum = item_loss if loss_sum is None else loss_sum + item_loss
                        (loss_sum / psr.grad_accum).backward()
                    finally:
                        _remove(handles)
                    del targets, steered_lists, coefs, steered_reprs

                seen_since_step += b_len
                is_last = batch_idx + 1 == len(schedule_batches)
                if seen_since_step >= psr.grad_accum or is_last:
                    torch.nn.utils.clip_grad_norm_(trainable, psr.grad_clip)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    seen_since_step = 0
                    step += 1
                    if step % 10 == 0:
                        recent = running[-5 * psr.grad_accum :] or [float("nan")]
                        recent_keep = running_keep[-5 * psr.grad_accum :] or [float("nan")]
                        print(
                            f"[ags.psr_train] epoch {epoch} step {step}: train {sum(recent) / len(recent):.4f}, "
                            f"keep {sum(recent_keep) / len(recent_keep):.4f} ({time.time() - started:.0f}s)"
                        )

            exported = params.export()
            history.append(
                {
                    "epoch": epoch,
                    "train": sum(running) / max(1, len(running)),
                    "train_keep": (sum(running_keep) / len(running_keep)) if running_keep else None,
                    **validate(),
                    "mean_b": exported["b"].mean().item(),
                }
            )
            save_epoch(exported, epoch, history[-1]["val"])
            print(f"[ags.psr_train] epoch {epoch}: {_fmt(history[-1])}")
            if history[-1]["select"] < best[0]:
                best = (history[-1]["select"], exported, epoch)
            elif psr.patience is not None and epoch - best[2] >= psr.patience:
                print(f"[ags.psr_train] early stop: no improvement for {psr.patience} epochs")
                break
    finally:
        runner.close()

    exported = best[1]
    best_hist = history[best[2]]
    best_artifact = {
        **build_artifact(exported, best[2], best_hist["val"]),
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
    write_json(report, path.parent / "psr_report.json")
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
    """Backward-compatible wrapper around `ags.modeling.get_layer_modules`."""
    return get_layer_modules(model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=BASE_MODELS)
    parser.add_argument("--k", type=lambda v: None if str(v).lower() == "all" else int(v), default=PSRConfig.k)
    parser.add_argument("--init-alpha", type=float, default=PSRConfig.init_alpha)
    parser.add_argument("--epochs", type=int, default=PSRConfig.epochs)
    parser.add_argument("--lr", type=float, default=PSRConfig.lr)
    parser.add_argument("--max-response-tokens", type=int, default=PSRConfig.max_response_tokens)
    parser.add_argument("--probe-only", action="store_true", help="freeze z (train only the gate probe)")
    parser.add_argument("--n-samples", type=int, default=PSRConfig.n_samples, help="recorded metadata only")
    parser.add_argument("--reg-coef", type=float, default=PSRConfig.reg_coef)
    parser.add_argument("--keep-coef", type=float, default=PSRConfig.keep_coef)
    parser.add_argument("--keep-loss-type", choices=("activation", "kl", "both", "gate"), default=PSRConfig.keep_loss_type)
    parser.add_argument("--objective", choices=("mse", "ll", "combined", "gate"), default=PSRConfig.objective)
    parser.add_argument("--lambda-mse", type=float, default=PSRConfig.lambda_mse)
    parser.add_argument("--z-init", choices=("ags", "lsq", "shift"), default=PSRConfig.z_init)
    parser.add_argument("--lsq-min-frac", type=float, default=PSRConfig.lsq_min_frac)
    parser.add_argument("--lr-z", type=float, default=None, help="learning rate of z (default: --lr)")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine", "linear"), default=PSRConfig.lr_schedule)
    parser.add_argument("--batch-size", type=int, default=PSRConfig.batch_size)
    parser.add_argument("--grad-accum", type=int, default=PSRConfig.grad_accum)
    parser.add_argument("--cache-targets", choices=("none", "val", "all"), default=PSRConfig.cache_targets)
    parser.add_argument("--max-push-frac", type=float, default=None, help="cap each push at this x ||h||")
    parser.add_argument("--token-scope", choices=("all", "after_prompt"), default=None)
    parser.add_argument("--attention-only", action="store_true", help="select top-k from softmax-attention layers only")
    parser.add_argument("--fast-gate", action="store_true", help="cached-feature per-layer gate training (~40x faster)")
    parser.add_argument("--fast-gate-epochs", type=int, default=PSRConfig.fast_gate_epochs)
    parser.add_argument("--patience", type=int, default=None, help="early stopping patience (epochs)")
    parser.add_argument("--save-dir", type=Path, default=None, help="output directory (default psr/)")
    parser.add_argument("--keep-file", type=str, default="keep.jsonl", help="keep JSONL filename in psr/ (or absolute path)")
    parser.add_argument("--limit", type=int, default=None, help="first N triplets only (smoke test)")
    parser.add_argument("--out", type=Path, default=AGS_DIR)
    args = parser.parse_args(argv)
    psr = PSRConfig(
        k=args.k,
        init_alpha=args.init_alpha,
        epochs=args.epochs,
        lr=args.lr,
        max_response_tokens=args.max_response_tokens,
        train_z=not args.probe_only,
        n_samples=args.n_samples,
        reg_coef=args.reg_coef,
        keep_coef=args.keep_coef,
        keep_loss_type=args.keep_loss_type,
        objective=args.objective,
        lambda_mse=args.lambda_mse,
        z_init=args.z_init,
        lsq_min_frac=args.lsq_min_frac,
        lr_z=args.lr_z,
        lr_schedule=args.lr_schedule,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        cache_targets=args.cache_targets,
        max_push_frac=args.max_push_frac,
        token_scope=args.token_scope,
        attention_only=args.attention_only,
        fast_gate=args.fast_gate,
        fast_gate_epochs=args.fast_gate_epochs,
        patience=args.patience,
    )
    train(args.model, psr, out_root=args.out, limit=args.limit, save_dir=args.save_dir, keep_file=args.keep_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
