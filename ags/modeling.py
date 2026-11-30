"""Shared model loading, GPU backend tuning, and transformer layout introspection.

Centralizes three performance practices used across AGS fitting, PSR training,
and local evaluation:
1. Enable TF32 matmuls and cuDNN autotuning on Ampere/Hopper/Blackwell GPUs.
2. Select FlashAttention-2 or PyTorch SDPA automatically when eager attention
   weights are not required.
3. Resolve the transformer backbone module so activation-only forward passes
   bypass `lm_head` and avoid allocating gigabytes of vocabulary logits.
"""
from __future__ import annotations

import importlib.util
from typing import Any

import torch

from starterkit import BASE_MODEL_REVISIONS


def configure_torch_backends() -> None:
    """Enable fast Tensor Core matmuls (TF32) and cuDNN benchmarking when CUDA is active."""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def resolve_attn_implementation(requested: str | None) -> str | None:
    """Choose the fastest supported attention backend unless the caller pinned one.

    `ags.fit` requires `"eager"` because only eager attention materializes full
    attention weight matrices. Generation and PSR training never need attention
    weights, so they prefer FlashAttention-2 (when installed on CUDA) or SDPA.
    """
    if requested is not None:
        return requested
    if torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def load_model(model_id: str, *, attn_implementation: str | None = None):
    """Load a base model and tokenizer at the evaluation's pinned revision in bfloat16."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    configure_torch_backends()
    revision = BASE_MODEL_REVISIONS.get(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    chosen_attn = resolve_attn_implementation(attn_implementation)
    kwargs: dict[str, Any] = {
        "revision": revision,
        "dtype": torch.bfloat16,
        "device_map": "auto",
    }
    if chosen_attn is not None:
        kwargs["attn_implementation"] = chosen_attn
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except (ValueError, ImportError, RuntimeError):
        # Fall back cleanly to SDPA if a specific model architecture does not support FA2.
        if chosen_attn == "flash_attention_2":
            kwargs["attn_implementation"] = "sdpa"
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        else:
            raise
    model.eval()
    return model, tokenizer


def get_layer_modules(model) -> tuple[list[torch.nn.Module], int]:
    """Return all decoder block modules and the layer count via the toolkit layout resolver."""
    from steerability.algorithms.core.internals import resolve_model_layout

    layout = resolve_model_layout(model)
    return [model.get_submodule(name) for name in layout.layer_names], layout.num_layers


def get_backbone_module(model) -> torch.nn.Module | None:
    """Return the transformer backbone below `lm_head`, or None if non-standard.

    Running the backbone directly during activation-only passes (MSE imitation,
    keep loss, cosine checks) avoids computing `[B, T, vocab_size]` logits.
    """
    # Multimodal wrappers (e.g., Gemma-4) nest the language model under `language_model`.
    lang = getattr(model, "language_model", model)
    for attr in ("model", "transformer", "backbone"):
        candidate = getattr(lang, attr, None)
        if isinstance(candidate, torch.nn.Module):
            return candidate
    return None


def get_lm_head(model) -> torch.nn.Module | None:
    """Return the output vocabulary projection (`lm_head`) module if present."""
    if hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
        if isinstance(head, torch.nn.Module):
            return head
    head = getattr(model, "lm_head", None)
    return head if isinstance(head, torch.nn.Module) else None


def project_hidden_to_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    """Project hidden states `[..., D]` to float32 logits `[..., V]` with exact model scaling.

    Matches Hugging Face CausalLM/ConditionalGeneration forward logic:
    - Applies `lm_head` on its resident device and dtype, then upcasts to float32.
    - Divides by `logits_scaling` when configured (Granite-4 family).
    - Applies `cap * tanh(logits / cap)` when `final_logit_softcapping` is set (Gemma-4 family).
    """
    lm_head = get_lm_head(model)
    if lm_head is None:
        raise RuntimeError("Model does not expose an lm_head / output embeddings module")
    logits = lm_head(hidden.to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)).float()
    cfg = getattr(model, "config", None)
    text_cfg = cfg.get_text_config() if (cfg is not None and hasattr(cfg, "get_text_config")) else cfg
    logits_scaling = getattr(text_cfg, "logits_scaling", None)
    if logits_scaling is not None and float(logits_scaling) != 1.0:
        logits = logits / float(logits_scaling)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is not None:
        cap = float(softcap)
        logits = torch.tanh(logits / cap) * cap
    return logits


def forward_hidden(model, backbone: torch.nn.Module | None, *, input_ids: torch.Tensor,
                   attention_mask: torch.Tensor | None = None, output_attentions: bool = False):
    """Run one forward pass without computing vocabulary logits when possible."""
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if output_attentions:
        kwargs["output_attentions"] = True

    if backbone is not None:
        return backbone(**kwargs)

    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)
