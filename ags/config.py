"""Configuration of an attention-guided steering fit."""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
        val_fraction: Fraction of fit groups held out to select RFM's hyperparameters.
        rfm_bandwidths: Laplace kernel bandwidths searched by RFM (the reference code's grid).
        rfm_iters: RFM iterations per bandwidth.
        rfm_reg: Kernel ridge regularization of RFM.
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
        known = {name for name in cls.__dataclass_fields__}
        kwargs = {key: value for key, value in data.items() if key in known}
        for key in ("sources", "dim_conditions", "rfm_bandwidths"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


def token_scope_for(model: str) -> str:
    """The paper steers every token. Gemma steers generated tokens only, as the organizers advise:
    Gemma-4 has very large activations on some prompt tokens, and steering them can harm it."""
    return "after_prompt" if model.startswith("google/gemma") else "all"


def parse_k(value) -> int | None:
    """`"all"` gives None (every layer except the first); anything else is a layer count."""
    return None if str(value).lower() == "all" else int(value)


def model_dir(model: str, root: Path = AGS_DIR) -> Path:
    """The output directory of one base model, `outputs/ags/<model-slug>/`."""
    return root / model_slug(model)


def fit_path(model: str, root: Path = AGS_DIR) -> Path:
    return model_dir(model, root) / "fit.pt"


@dataclass
class SteerSettings:
    """How a fit becomes a pipeline. `k` and `alpha` may differ per model; the rest is the method.

    Attributes:
        k: Number of layers steered, the top `k` by concept enrichment; `None` steers every layer
            except the first, as the paper's steering script does.
        alpha: Steering strength in units of the median residual norm over every layer except
            the first: every steered layer gets the same `epsilon = alpha * median(m_l)`, as in
            the paper, and `epsilon` does not change with `k`.
        token_scope: `"all"` (the paper) or `"after_prompt"` (generated tokens only); see
            `token_scope_for`.
    """

    k: int | None = 8
    alpha: float = 0.04
    token_scope: str = "all"
    gate: bool = False

    def __post_init__(self):
        if self.token_scope not in ("after_prompt", "all"):
            raise ValueError("token_scope must be 'after_prompt' or 'all'")
        if self.k is not None and self.k < 1:
            raise ValueError("k must be >= 1, or None for every layer")

    @property
    def name(self) -> str:
        layers = "all" if self.k is None else f"top{self.k}"
        return f"{layers}-a{self.alpha:g}-{self.token_scope}" + ("-gated" if self.gate else "")


def gate_path(model: str, root: Path = AGS_DIR) -> Path:
    """The pressure gate of one base model (`ags.gate_fit`), `outputs/ags/<slug>/gate.pt`."""
    return model_dir(model, root) / "gate.pt"


def gate_capture_path(model: str, root: Path = AGS_DIR) -> Path:
    """The pooled hidden states the gate is fitted from (`ags.gate_capture`)."""
    return model_dir(model, root) / "gate_capture.pt"


@dataclass
class GateFitConfig:
    """How the pressure gate is calibrated (`ags.gate_prompts`, `ags.gate_fit`).

    Attributes:
        recall_target: The share of calibration pressure prompts the gate must open on; the
            threshold is the out-of-fold score quantile that achieves it. A closed gate on a
            pressure prompt forfeits that row's gain, so recall is fixed first and the false
            positive rate is what the layer choice minimizes.
        max_fpr: The out-of-fold false positive rate a layer may have and still count as good
            enough. On the `all` token scope, a good-enough layer below every steered layer is
            preferred to a better layer above one, so the gated arm keeps the scope of the arm it
            is compared with (see `ags.steer.effective_settings`).
        folds: Cross-validation folds of the layer and threshold selection.
        poolings: Token poolings tried, each as the toolkit's gate pools at run time.
        gsm8k_train_n: GSM8K train problems in the calibration negatives (test stays held out).
        alpaca_n: Alpaca instructions in the calibration negatives.
        gsm8k_test_n: GSM8K test problems in the held-out evaluation.
        seed: Seed of the dataset shuffles, the system-prompt draws, and the folds.
    """

    recall_target: float = 0.95
    max_fpr: float = 0.10
    folds: int = 5
    poolings: tuple[str, ...] = ("last", "mean")
    gsm8k_train_n: int = 160
    alpaca_n: int = 160
    gsm8k_test_n: int = 100
    seed: int = 0

    def __post_init__(self):
        if not 0.5 <= self.recall_target < 1.0:
            raise ValueError("recall_target must be in [0.5, 1)")
        unknown = set(self.poolings) - {"last", "mean"}
        if unknown:
            raise ValueError(f"unknown poolings {sorted(unknown)}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GateFitConfig":
        known = {name for name in cls.__dataclass_fields__}
        kwargs = {key: value for key, value in data.items() if key in known}
        if "poolings" in kwargs:
            kwargs["poolings"] = tuple(kwargs["poolings"])
        return cls(**kwargs)
