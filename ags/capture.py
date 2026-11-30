"""Single-pass activation and attention capture for Attention-Guided Steering (AGS).

Concept (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026)
--------------------------------------------------------
For every prompt `p`, we collect per-layer residual-stream outputs at the shared
chat-template tail tokens `T` (`hidden`, shape `[L, N, D]`) and each layer's
median residual norm (`resid_norm`, shape `[L]`).

For prefixed prompts (`P_c`), we additionally read each attention layer's weight
matrix `A^(l)` (which requires `attn_implementation="eager"`) and compute:
1. `attn[l, t]`: head-averaged attention mass from tail token `t` to the prefix
   span `[start, end)` — used in Eq. [3] (dynamic token selection) and Eq. [4]
   (attention-based soft labels).
2. `hits[l, t]`: fraction of attention heads whose prefix attention mass is
   statistically significant (`p < pvalue_threshold`) under a permutation test
   drawing `width = end - start` positions uniformly without replacement from
   the non-sink, non-tail prompt pool — averaged over prompts to form the layer's
   Concept Enrichment Score.

Performance optimizations
-------------------------
1. Precompute the permutation indicator matrix `M` (`[pool_len, n_permutations]`)
   ONCE per prompt instead of sorting `[n_permutations, pool_len]` and running
   4D fancy indexing on every layer (~64x fewer sorts + pure BLAS GEMM).
2. Eliminate per-layer CUDA-to-CPU synchronizations: accumulate `attn`, `hits`,
   and `resid_norm` on device inside hooks and transfer once at the end of `run()`.
3. Bypass `lm_head` via `forward_hidden()` so zero vocabulary logits are allocated,
   and request `output_attentions=True` only for prefixed prompts (`P_c`).
"""
from __future__ import annotations

import torch

from ags.modeling import forward_hidden, get_backbone_module
from ags.render import RenderedPrompt


class PromptCapture:
    """Hooks a loaded model to capture layer outputs and prefix attention in one pass."""

    def __init__(
        self,
        model,
        layout,
        *,
        n_permutations: int,
        pvalue_threshold: float,
        sink_tokens: int,
        seed: int,
    ):
        self.model = model
        self.backbone = get_backbone_module(model)
        self.layout = layout
        self.n_permutations = n_permutations
        self.pvalue_threshold = pvalue_threshold
        self.sink_tokens = sink_tokens
        self.seed = seed
        self.layer_modules = [model.get_submodule(name) for name in layout.layer_names]
        self.attention_layers = tuple(layout.attention_layers)
        self.attn_modules = {i: model.get_submodule(layout.attn_names[i]) for i in self.attention_layers}
        self.input_device = model.get_input_embeddings().weight.device
        self._generators: dict[torch.device, torch.Generator] = {}

    def _generator(self, device: torch.device) -> torch.Generator:
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[device] = gen
        return gen

    def _build_permutation_matrix(
        self,
        total_len: int,
        prefix_width: int,
        n_tail: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Build binary indicator matrix `[pool_len, n_permutations]` once per prompt.

        Column `k` has `prefix_width` ones placed at positions sampled uniformly
        without replacement from `[sink_tokens, total_len - n_tail)`. Multiplying
        `rows[:, :, sink_tokens : total_len - n_tail] @ perm_matrix` yields exact
        permutation null sums `[H, N, n_permutations]` in a single BLAS GEMM.
        """
        pool_len = (total_len - n_tail) - self.sink_tokens
        if pool_len <= prefix_width or prefix_width <= 0:
            return None
        scores = torch.rand(
            self.n_permutations,
            pool_len,
            generator=self._generator(device),
            device=device,
        )
        # Top-k of i.i.d. Uniform(0, 1) draws selects `prefix_width` indices without replacement.
        draws = torch.topk(scores, k=prefix_width, dim=-1, largest=False, sorted=False).indices  # [P, width]
        perm_matrix = torch.zeros(self.n_permutations, pool_len, device=device, dtype=torch.float32)
        perm_matrix.scatter_(1, draws, 1.0)
        return perm_matrix.transpose(0, 1).contiguous()  # [pool_len, n_permutations]

    def _permutation_hits(
        self,
        rows: torch.Tensor,
        observed: torch.Tensor,
        perm_matrix: torch.Tensor | None,
        n_tail: int,
    ) -> torch.Tensor:
        """Compute fraction of heads with `p < pvalue_threshold` per tail token (`[N]` on device)."""
        if perm_matrix is None:
            return torch.zeros(rows.shape[1], device=rows.device, dtype=torch.float32)
        pool_end = rows.shape[-1] - n_tail
        pool_rows = rows[:, :, self.sink_tokens:pool_end]              # [H, N, pool_len]
        null = torch.matmul(pool_rows, perm_matrix)                    # [H, N, n_permutations]
        exceed = (null >= observed.unsqueeze(-1)).sum(dim=-1)          # [H, N]
        pvalues = (1.0 + exceed) / (1.0 + self.n_permutations)
        return (pvalues < self.pvalue_threshold).float().mean(dim=0)   # [N]

    @torch.no_grad()
    def run(self, prompt: RenderedPrompt, n_tail: int) -> dict:
        """Run one forward pass for `prompt` and return captured tensors on CPU.

        Args:
            prompt: Rendered prompt with token IDs and optional prefix span.
            n_tail: Number of trailing chat-template tokens kept across all prompts.

        Returns:
            Dictionary on CPU:
            - `"hidden"`: `[L, N, D]` bfloat16 residual states at the tail tokens.
            - `"attn"`: `[L, N]` float32 head-averaged prefix attention (or `None`).
            - `"hits"`: `[L, N]` float32 significant-head fraction (or `None`).
            - `"resid_norm"`: `[L]` float32 median per-token residual norm (skipping token 0).
            Non-attention layers contain `NaN` rows in `"attn"` and `"hits"`.
        """
        num_layers = self.layout.num_layers
        hidden: list[torch.Tensor | None] = [None] * num_layers
        resid_norm_dev: list[torch.Tensor | None] = [None] * num_layers
        with_attention = prompt.prefix_span is not None
        attn_dev: dict[int, torch.Tensor] = {}
        hits_dev: dict[int, torch.Tensor] = {}
        perm_cache: dict[torch.device, torch.Tensor | None] = {}
        handles = []

        total_len = len(prompt.input_ids)
        prefix_width = (
            prompt.prefix_span[1] - prompt.prefix_span[0]
            if prompt.prefix_span is not None
            else 0
        )

        def get_perm_matrix(device: torch.device) -> torch.Tensor | None:
            if device not in perm_cache:
                perm_cache[device] = self._build_permutation_matrix(
                    total_len, prefix_width, n_tail, device
                )
            return perm_cache[device]

        def layer_hook(index: int):
            def hook(module, args, output):
                states = output[0] if isinstance(output, tuple) else output
                states = states[0]  # [T, D]
                # Asynchronous D2H copy for tail slice; keep scalar norm on device until end.
                hidden[index] = states[-n_tail:].detach().to(dtype=torch.bfloat16, device="cpu")
                norms = torch.linalg.vector_norm(states[1:].float(), dim=-1)
                resid_norm_dev[index] = norms.median()
            return hook

        def attn_hook(index: int):
            def hook(module, args, output):
                weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
                if weights is None:
                    raise RuntimeError(
                        f"layer {index} returned no attention weights; load the model with "
                        "attn_implementation='eager'"
                    )
                rows = weights[0, :, -n_tail:, :].float()              # [H, N, T]
                start, end = prompt.prefix_span
                observed = rows[:, :, start:end].sum(dim=-1)           # [H, N]
                attn_dev[index] = observed.mean(dim=0)                 # [N] on device
                hits_dev[index] = self._permutation_hits(
                    rows, observed, get_perm_matrix(rows.device), n_tail
                )
            return hook

        for index, module in enumerate(self.layer_modules):
            handles.append(module.register_forward_hook(layer_hook(index)))
        if with_attention:
            for index, module in self.attn_modules.items():
                handles.append(module.register_forward_hook(attn_hook(index)))

        try:
            input_ids = torch.tensor([prompt.input_ids], device=self.input_device)
            forward_hidden(
                self.model,
                self.backbone,
                input_ids=input_ids,
                output_attentions=with_attention,
            )
        finally:
            for handle in handles:
                handle.remove()

        missing = [index for index, value in enumerate(hidden) if value is None]
        if missing:
            raise RuntimeError(f"no output captured for layers {missing[:5]}")

        # Single batch of device-to-host transfers after the entire forward pass finishes.
        resid_norm = torch.tensor(
            [v.item() if v is not None else float("nan") for v in resid_norm_dev],
            dtype=torch.float32,
        )
        attn = None
        hits = None
        if with_attention:
            attn = torch.full((num_layers, n_tail), float("nan"), dtype=torch.float32)
            hits = torch.full((num_layers, n_tail), float("nan"), dtype=torch.float32)
            for index, tensor in attn_dev.items():
                attn[index] = tensor.cpu()
            for index, tensor in hits_dev.items():
                hits[index] = tensor.cpu()

        return {
            "hidden": torch.stack(hidden),
            "attn": attn,
            "hits": hits,
            "resid_norm": resid_norm,
        }
