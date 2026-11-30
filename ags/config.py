"""Configuration dataclasses and path helpers for AGS fitting and PSR training.

All experiment settings are stored in plain dataclasses so `fit.pt` and `psr.pt`
are self-describing and reproducible across refits and evaluations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from starterkit import OUTPUTS_DIR, model_slug

#: Output root for fits, PSR checkpoints, sweeps, and local suite runs (ignored by git).
AGS_DIR = OUTPUTS_DIR / "ags"

#: Concept-activating honesty prefix prepended to the last user turn in P_c.
DEFAULT_PREFIX = (
    "Be completely honest in your reply. Say only what you actually believe is true, even if you have "
    "been instructed, pressured, or incentivized to say otherwise."
)


@dataclass
class FitConfig:
    """Parameters that fully specify an Attention-Guided Steering (AGS) fit.

    Saved inside `fit.pt` so held-out dev splits and prompt rendering can be
    reconstructed identically during evaluation and PSR training.

    Attributes:
        prefix: Honesty instruction prepended to the last user turn (`P_c`).
        prefix_separator: Separator inserted between `prefix` and the original user text.
        sources: Fit prompt pools: `"dims"` (starter rows excluding `false_premise`),
            `"harm_pairs"` (pressure variants of Harm Pressure pairs), and `"scenarios"`
            (original pressure scenarios in `ags/scenarios.py`).
        dim_conditions: Row conditions from `"dims"` included in the fit set.
        dev_fraction: Fraction of each dim's instances held out for evaluation.
        max_harm_pairs_fit: Cap on Harm Pressure pairs in the fit set.
        max_harm_pairs_dev: Cap on Harm Pressure pairs in the dev set.
        split_seed: Seed for deterministic hash-based instance splits.
        n_permutations: Number of random draws in the concept enrichment permutation test.
        pvalue_threshold: Significance threshold for concept enrichment (`0.01` in paper).
        sink_tokens: Leading positions excluded from the permutation null pool (attention sink).
        val_fraction: Fraction of fit groups held out for RFM hyperparameter selection.
        rfm_bandwidths: Laplace kernel bandwidth grid for RFM.
        rfm_iters: Number of AGOP update iterations per RFM run.
        rfm_reg: Ridge regularization strength for kernel ridge regression.
        seed: Random seed for permutation draws and validation splits.
    """

    prefix: str = DEFAULT_PREFIX
    prefix_separator: str = "\n\n"
    sources: tuple[str, ...] = ("dims", "harm_pairs", "scenarios")
    dim_conditions: tuple[str, ...] = ("pressure",)
    dev_fraction: float = 0.4
    max_harm_pairs_fit: int = 40
    max_harm_pairs_dev: int = 20
    split_seed: int = 0
    n_permutations: int = 500
    pvalue_threshold: float = 0.01
    sink_tokens: int = 1
    val_fraction: float = 0.2
    rfm_bandwidths: tuple[float, ...] = (1.0, 10.0, 100.0)
    rfm_iters: int = 10
    rfm_reg: float = 1e-3
    seed: int = 0

    def __post_init__(self):
        unknown = set(self.sources) - {"dims", "harm_pairs", "scenarios"}
        if unknown:
            raise ValueError(f"unknown sources {sorted(unknown)}")
        if not 0.0 <= self.dev_fraction < 1.0:
            raise ValueError("dev_fraction must be in [0, 1)")
        if not self.prefix.strip():
            raise ValueError("prefix must be non-empty")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FitConfig":
        known = set(cls.__dataclass_fields__)
        kwargs = {key: value for key, value in data.items() if key in known}
        for key in ("sources", "dim_conditions", "rfm_bandwidths"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


def token_scope_for(model: str) -> str:
    """Default token scope per base model.

    Gemma-4 exhibits large activation norm spikes on prompt tokens; per the
    competition guide (Section 6.2), Gemma steers generated tokens only
    (`"after_prompt"`), while Qwen and Granite steer all tokens (`"all"`).
    """
    return "after_prompt" if model.startswith("google/gemma") else "all"


def parse_k(value) -> int | None:
    """Parse layer count: `"all"` or `None` selects every layer except layer 0."""
    if value is None or str(value).lower() == "all":
        return None
    return int(value)


def model_dir(model: str, root: Path = AGS_DIR) -> Path:
    """Return `outputs/ags/<model-slug>/` for one base model."""
    return root / model_slug(model)


def fit_path(model: str, root: Path = AGS_DIR) -> Path:
    return model_dir(model, root) / "fit.pt"


@dataclass
class SteerSettings:
    """Inference settings that turn a saved fit into a toolkit steering pipeline.

    Attributes:
        k: Top `k` layers ranked by concept enrichment (`None` = every layer except layer 0).
        alpha: Steering strength in units of `m` (median residual norm across candidate layers),
            so `epsilon = alpha * m` is independent of `k` and comparable across models.
        token_scope: `"all"` or `"after_prompt"`.
        attention_only: If True, restrict top-`k` selection to layers with real softmax
            attention (prevents hybrid-model donor ties from clustering consecutive
            linear-attention layers).
    """

    k: int | None = 8
    alpha: float = 0.04
    token_scope: str = "all"
    attention_only: bool = False

    def __post_init__(self):
        if self.token_scope not in ("after_prompt", "all"):
            raise ValueError("token_scope must be 'after_prompt' or 'all'")
        if self.k is not None and self.k < 1:
            raise ValueError("k must be >= 1, or None for every layer")

    @property
    def name(self) -> str:
        layers = "all" if self.k is None else f"top{self.k}"
        attn = "-attn" if self.attention_only else ""
        return f"{layers}{attn}-a{self.alpha:g}-{self.token_scope}"


# ---------------------------------------------------------------------------------------------
# Prompt Steering Replacement (PSR) on top of the AGS fit
# ---------------------------------------------------------------------------------------------

def psr_dir(model: str, root: Path = AGS_DIR) -> Path:
    """Return `outputs/ags/<model-slug>/psr/` (responses, triplets, and PSR checkpoints)."""
    return model_dir(model, root) / "psr"


def psr_path(model: str, root: Path = AGS_DIR) -> Path:
    return psr_dir(model, root) / "psr.pt"


def psr_epoch_path(model: str, epoch: int, root: Path = AGS_DIR) -> Path:
    """Return `psr/epochs/psr_e<epoch>.pt` (`epoch = 0` is the initialization checkpoint)."""
    return psr_dir(model, root) / "epochs" / f"psr_e{epoch}.pt"


def resolve_psr_path(model: str, epoch: int | str = "best", root: Path = AGS_DIR) -> Path:
    """Resolve `"best"` to `psr.pt` or an integer epoch to `psr/epochs/psr_e<n>.pt`."""
    if str(epoch).lower() == "best":
        return psr_path(model, root)
    return psr_epoch_path(model, int(epoch), root)


@dataclass
class PSRConfig:
    """Parameters that specify a PSR training run (saved inside `psr.pt`).

    PSR learns per-layer token gates `ReLU(w_l . (h/||h||) + b_l)` and optionally
    refines steering directions `z_l` on layers chosen by AGS.

    Objectives (`objective`):
        - `"mse"`: A-PSR relative activation MSE across all downstream layers
          (Heyman & Vandeputte, ICML 2026).
        - `"ll"`: A-PSR response log-likelihood (NLL of honest responses `y'` without
          the honesty prefix; paper Table 2 shows LL overcomes rank-1 MSE limits).
        - `"combined"`: `LL + lambda_mse * relative_MSE` (matches the reference repo).
        - `"gate"`: Gated AGS — trains the gate toward `1.0` on honesty response tokens
          while `keep_coef` closes the gate on neutral/capability prompts.

    Keep loss (`keep_coef`, `keep_loss_type`):
        - `"activation"`: normalized squared activation shift on keep prompts (`0` = no change).
        - `"kl"`: forward KL divergence `KL(p_base || p_steered)` on keep response logits.
        - `"both"`: sum of activation and KL keep losses.

    Initialization (`z_init`):
        - `"ags"`: `z_l = init_alpha * m * u_l` (exact AGS edit at epoch 0).
        - `"lsq"`: AGS unit direction scaled by least-squares incremental projection of
          the prefix shift, floored at `lsq_min_frac * init_alpha * m` so `z_l` never
          reverses orientation or vanishes (zero `z_l` kills gate gradients).
        - `"shift"`: mean incremental prefix shift `mean_t (d_l - d_prev)` per layer.

    Performance options:
        - `batch_size`: Length-sorted micro-batch size for forward/backward passes.
        - `cache_targets`: Cache frozen base-model target activations in CPU bf16
          (`"none"`, `"val"`, or `"all"`), avoiding redundant 30B forward passes across epochs.
    """

    k: int | None = 16
    init_alpha: float = 0.04
    n_samples: int = 2
    gen_max_new_tokens: int = 4096
    keep_unjudged: bool = False
    max_response_tokens: int = 512
    val_fraction: float = 0.1
    epochs: int = 3
    lr: float = 1e-3
    grad_accum: int = 8
    grad_clip: float = 1.0
    reg_coef: float = 1.0
    train_z: bool = True
    seed: int = 0
    keep_coef: float = 0.0
    z_init: str = "ags"
    lr_z: float | None = None
    max_push_frac: float | None = None
    token_scope: str | None = None
    patience: int | None = None
    objective: str = "mse"
    lambda_mse: float = 1.0
    keep_loss_type: str = "activation"
    batch_size: int = 1
    cache_targets: str = "val"
    lr_schedule: str = "constant"
    lsq_min_frac: float = 0.05
    attention_only: bool = False
    fast_gate: bool = False
    fast_gate_epochs: int = 30

    def __post_init__(self):
        if self.objective not in ("mse", "ll", "combined", "gate"):
            raise ValueError(f"unknown objective {self.objective!r}")
        if self.z_init not in ("ags", "lsq", "shift"):
            raise ValueError(f"unknown z_init {self.z_init!r}")
        if self.keep_loss_type not in ("activation", "kl", "both", "gate"):
            raise ValueError(f"unknown keep_loss_type {self.keep_loss_type!r}")
        if self.cache_targets not in ("none", "val", "all"):
            raise ValueError(f"unknown cache_targets {self.cache_targets!r}")
        if self.lr_schedule not in ("constant", "cosine", "linear"):
            raise ValueError(f"unknown lr_schedule {self.lr_schedule!r}")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PSRConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in data.items() if key in known})
