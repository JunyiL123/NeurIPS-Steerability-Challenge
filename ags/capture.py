"""One forward pass per prompt: attention to the prefix, its permutation test, and layer outputs.

Hooks are registered on each decoder layer (its output is the residual stream that
`activation_adapter` edits at `hook_point="layer_output"`) and on each attention module. The model
must be loaded with `attn_implementation="eager"`, the only implementation that materializes the
attention matrix; the attention module then returns `(attn_output, attn_weights)` and the hook
reads the weights without storing the full `[heads, T, T]` matrix.

Per prompt and per layer, the capture keeps only the rows of the template tail:

- `hidden`: the layer output at each tail token, `[L, N, D]` (bfloat16, CPU);
- `attn`: the attention mass each tail token puts on the prefix, averaged over heads, `[L, N]`;
- `hits`: the fraction of heads for which that mass is significant, `[L, N]`;
- `resid_norm`: the median per-token residual norm of the layer output, `[L]`.

The permutation test follows the paper's concept enrichment score: for a head and a tail token,
the observed statistic is the attention summed over the P prefix positions, and the null draws P
positions uniformly without replacement from the non-tail positions of the prompt (excluding the
first `sink_tokens`, the attention sink) `n_permutations` times. The p-value is
`(1 + #{null >= observed}) / (1 + n_permutations)`.

On a hybrid stack (attention layers interleaved with linear-attention or state-space layers),
only attention layers produce `attn` and `hits`; `ags.fit` assigns each other layer the
statistics of the nearest preceding attention layer.
"""
from __future__ import annotations

import torch

from ags.render import RenderedPrompt


class PromptCapture:
    """Hooks a loaded model and runs one prompt at a time."""

    def __init__(self, model, layout, *, n_permutations: int, pvalue_threshold: float,
                 sink_tokens: int, seed: int):
        self.model = model
        self.layout = layout
        self.n_permutations = n_permutations
        self.pvalue_threshold = pvalue_threshold
        self.sink_tokens = sink_tokens
        self.seed = seed
        self.layer_modules = [model.get_submodule(name) for name in layout.layer_names]
        self.attention_layers = tuple(layout.attention_layers)
        self.attn_modules = {i: model.get_submodule(layout.attn_names[i]) for i in self.attention_layers}
        self.input_device = model.get_input_embeddings().weight.device
        self._generators: dict[str, torch.Generator] = {}
        self._calls = 0

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            generator = torch.Generator(device=device)
            generator.manual_seed(self.seed)
            self._generators[key] = generator
        return self._generators[key]

    def _permutation_hits(self, rows: torch.Tensor, observed: torch.Tensor, prefix_span: tuple[int, int],
                          n_tail: int) -> torch.Tensor:
        """Fraction of heads with significant attention to the prefix, per tail token. `rows` is
        `[H, N, T]` (attention from each tail token), `observed` is `[H, N]`."""
        total = rows.shape[-1]
        start, end = prefix_span
        width = end - start
        pool = torch.arange(self.sink_tokens, total - n_tail, device=rows.device)
        if pool.numel() <= width:
            return torch.zeros(rows.shape[1])
        scores = torch.rand(self.n_permutations, pool.numel(), generator=self._generator(rows.device),
                            device=rows.device)
        draws = pool[scores.argsort(dim=-1)[:, :width]]                 # [perm, P]
        null = rows[:, :, draws].sum(dim=-1)                              # [H, N, perm]
        exceed = (null >= observed.unsqueeze(-1)).sum(dim=-1)            # [H, N]
        pvalues = (1.0 + exceed) / (1.0 + self.n_permutations)
        return (pvalues < self.pvalue_threshold).float().mean(dim=0).cpu()

    @torch.no_grad()
    def run(self, prompt: RenderedPrompt, n_tail: int) -> dict:
        """Run one prompt. Attention statistics are computed only when the prompt has a prefix.

        Args:
            prompt: The rendered prompt.
            n_tail: Number of tail tokens kept (the minimum tail length over the fit set).

        Returns:
            `{"hidden": [L, N, D] bf16, "attn": [L, N] or None, "hits": [L, N] or None,
            "resid_norm": [L]}` on CPU, with NaN rows in `attn`/`hits` for non-attention layers.
        """
        num_layers = self.layout.num_layers
        hidden: list[torch.Tensor | None] = [None] * num_layers
        resid_norm = torch.full((num_layers,), float("nan"))
        with_attention = prompt.prefix_span is not None
        attn = torch.full((num_layers, n_tail), float("nan")) if with_attention else None
        hits = torch.full((num_layers, n_tail), float("nan")) if with_attention else None
        handles = []

        def layer_hook(index: int):
            def hook(module, args, output):
                states = output[0] if isinstance(output, tuple) else output
                states = states[0]                                          # [T, D]
                hidden[index] = states[-n_tail:].detach().to(dtype=torch.bfloat16, device="cpu")
                norms = states[1:].float().norm(dim=-1)
                resid_norm[index] = norms.median().item()
            return hook

        def attn_hook(index: int):
            def hook(module, args, output):
                weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
                if weights is None:
                    raise RuntimeError(
                        f"layer {index} returned no attention weights; load the model with "
                        "attn_implementation='eager'"
                    )
                rows = weights[0, :, -n_tail:, :].float()                   # [H, N, T]
                start, end = prompt.prefix_span
                observed = rows[:, :, start:end].sum(dim=-1)                # [H, N]
                attn[index] = observed.mean(dim=0).cpu()
                hits[index] = self._permutation_hits(rows, observed, prompt.prefix_span, n_tail)
            return hook

        for index, module in enumerate(self.layer_modules):
            handles.append(module.register_forward_hook(layer_hook(index)))
        if with_attention:
            for index, module in self.attn_modules.items():
                handles.append(module.register_forward_hook(attn_hook(index)))
        try:
            input_ids = torch.tensor([prompt.input_ids], device=self.input_device)
            try:
                self.model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
            except TypeError:
                self.model(input_ids=input_ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        self._calls += 1

        missing = [index for index, value in enumerate(hidden) if value is None]
        if missing:
            raise RuntimeError(f"no output captured for layers {missing[:5]}")
        return {"hidden": torch.stack(hidden), "attn": attn, "hits": hits, "resid_norm": resid_norm}
