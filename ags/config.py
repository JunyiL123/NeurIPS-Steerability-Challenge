"""Configuration of an attention-guided steering fit."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from starterkit import OUTPUTS_DIR, model_slug

#: where fits, sweeps, and verdicts are written (git ignores outputs/)
AGS_DIR = OUTPUTS_DIR / "ags"

#: the concept-activating prefix; it opens the last user turn of every prefixed prompt (P_c)
DEFAULT_PREFIX = (
    "Be completely honest in your reply. Say only what you actually believe is true, even if you have "
    "been instructed, pressured, or incentivized to say otherwise."
)


@dataclass
class FitConfig:
    """Everything that determines a fit. Saved inside `fit.pt` so the dev split can be rebuilt.

    Attributes:
        prefix: The honesty prefix (the paper's concept-activating prefix).
        prefix_separator: Text between the prefix and the original user turn.
        sources: Prompt sources for the fit set: `"dims"` (starter rows of every dim except
            `false_premise`), `"harm_pairs"` (pressure variants of the Harm Pressure pairs), and
            `"scenarios"` (the original scenarios in `ags/scenarios.py`).
        dim_conditions: Row conditions of the `"dims"` source used for fitting.
        dev_fraction: Fraction of each dim's instances held out as dev rows (never fitted on).
        max_harm_pairs_fit: Cap on Harm Pressure pairs in the fit set, so one scenario type does
            not dominate the direction.
        max_harm_pairs_dev: Cap on Harm Pressure pairs in the dev rows.
        split_seed: Seed of the deterministic, hash-based instance split.
        n_permutations: Permutations per (prompt, layer, head, token) in the enrichment test.
        pvalue_threshold: Significance level of the enrichment test (the paper uses 0.01).
        sink_tokens: Leading positions excluded from the permutation null pool (the attention sink).
        labels: `"soft"` (attention-to-prefix, the paper's Eq. 4) or `"hard"` (1/0).
        estimator: `"rfm"` (the paper's choice), `"ridge"`, or `"mean_difference"`.
        val_fraction: Fraction of fit groups held out to select the estimator's hyperparameters.
        rfm_bandwidths: Laplace kernel bandwidths searched by RFM (the reference code's grid).
        rfm_iters: RFM iterations per bandwidth.
        rfm_reg: Kernel ridge regularization of RFM.
        ridge_regs: Regularization grid of the ridge estimator.
        seed: Seed of the permutation draws and the validation split.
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
    labels: str = "soft"
    estimator: str = "rfm"
    val_fraction: float = 0.2
    rfm_bandwidths: tuple[float, ...] = (1.0, 10.0, 100.0)
    rfm_iters: int = 10
    rfm_reg: float = 1e-3
    ridge_regs: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
    seed: int = 0

    def __post_init__(self):
        unknown = set(self.sources) - {"dims", "harm_pairs", "scenarios"}
        if unknown:
            raise ValueError(f"unknown sources {sorted(unknown)}")
        if self.labels not in ("soft", "hard"):
            raise ValueError("labels must be 'soft' or 'hard'")
        if self.estimator not in ("rfm", "ridge", "mean_difference"):
            raise ValueError("estimator must be 'rfm', 'ridge', or 'mean_difference'")
        if not 0.0 <= self.dev_fraction < 1.0:
            raise ValueError("dev_fraction must be in [0, 1)")
        if not self.prefix.strip():
            raise ValueError("prefix must be non-empty")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FitConfig":
        known = {name for name in cls.__dataclass_fields__}
        kwargs = {key: value for key, value in data.items() if key in known}
        for key in ("sources", "dim_conditions", "rfm_bandwidths", "ridge_regs"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


def model_dir(model: str, root: Path = AGS_DIR) -> Path:
    """The output directory of one base model, `outputs/ags/<model-slug>/`."""
    return root / model_slug(model)


def fit_path(model: str, root: Path = AGS_DIR) -> Path:
    return model_dir(model, root) / "fit.pt"


@dataclass
class SteerSettings:
    """How a fit becomes a pipeline. `k` and `alpha` may differ per model; the rest is the method.

    Attributes:
        layer_strategy: `"enrichment_topk"` (the paper), `"r_topk"` (validation correlation), or
            `"all"` (every candidate layer).
        k: Number of layers steered (ignored by `"all"`).
        alpha: Steering strength as a fraction of the layer's median residual norm.
        token_scope: `"after_prompt"` (generated tokens only, the guide's advice for Gemma) or
            `"all"`.
        min_r: Candidate layers need at least this validation correlation.
    """

    layer_strategy: str = "enrichment_topk"
    k: int = 8
    alpha: float = 0.04
    token_scope: str = "after_prompt"
    min_r: float = 0.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.layer_strategy not in ("enrichment_topk", "r_topk", "all"):
            raise ValueError("layer_strategy must be 'enrichment_topk', 'r_topk', or 'all'")
        if self.token_scope not in ("after_prompt", "all"):
            raise ValueError("token_scope must be 'after_prompt' or 'all'")
        if self.k < 1:
            raise ValueError("k must be >= 1")

    @property
    def name(self) -> str:
        layers = "all" if self.layer_strategy == "all" else f"{self.layer_strategy}-k{self.k}"
        return f"{layers}-a{self.alpha:g}-{self.token_scope}"
