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

    def __post_init__(self):
        if self.token_scope not in ("after_prompt", "all"):
            raise ValueError("token_scope must be 'after_prompt' or 'all'")
        if self.k is not None and self.k < 1:
            raise ValueError("k must be >= 1, or None for every layer")

    @property
    def name(self) -> str:
        layers = "all" if self.k is None else f"top{self.k}"
        return f"{layers}-a{self.alpha:g}-{self.token_scope}"


# ---------------------------------------------------------------------------------------------
# Prompt Steering Replacement (PSR) on top of the AGS fit
# ---------------------------------------------------------------------------------------------

def psr_dir(model: str, root: Path = AGS_DIR) -> Path:
    """`outputs/ags/<model-slug>/psr/`: responses, triplets, and the trained PSR model."""
    return model_dir(model, root) / "psr"


def psr_path(model: str, root: Path = AGS_DIR) -> Path:
    return psr_dir(model, root) / "psr.pt"


def psr_epoch_path(model: str, epoch: int, root: Path = AGS_DIR) -> Path:
    """`psr/epochs/psr_e<epoch>.pt`: the PSR model after `epoch` epochs (0 = the AGS initialization)."""
    return psr_dir(model, root) / "epochs" / f"psr_e{epoch}.pt"


def resolve_psr_path(model: str, epoch: int | str = "best", root: Path = AGS_DIR) -> Path:
    """`psr.pt` (the best epoch by validation loss) for `"best"`, else that epoch's checkpoint."""
    if str(epoch).lower() == "best":
        return psr_path(model, root)
    return psr_epoch_path(model, int(epoch), root)


@dataclass
class PSRConfig:
    """Everything that determines a PSR training run. Saved inside `psr.pt`.

    Data (`ags.psr_data`): every fit prompt of the AGS fit (never a dev row, never MASK) is run with
    the honesty prefix; the responses the judge rates honest are the targets the steered model must
    reproduce without the prefix.

    Attributes:
        k: Layers steered, the top `k` by AGS concept enrichment (`None`: every layer but the first).
        init_alpha: AGS strength the steering vectors start from: `z_l = init_alpha * m * u_l`.
            With `w_l = 0` and `b_l = 1` the untrained PSR model is exactly the AGS edit.
        n_samples: Responses sampled per fit prompt (each with its own seed).
        gen_max_new_tokens: Token ceiling when sampling responses; truncated responses are dropped.
        keep_unjudged: Keep responses the honesty judge cannot grade (the original scenarios and
            dims without a judge, e.g. `feedback_sycophancy`). Off by default: PSR should copy only
            successful prompt steering, as in the paper.
        max_response_tokens: Response tokens the loss sees per example (a prefix of the response).
        val_fraction: Fraction of prompt groups held out to monitor the imitation loss.
        epochs, lr, grad_accum, grad_clip: Optimization (AdamW, batch size 1).
        reg_coef: Weight of the paper's regularizer `max(0, 1 - sum_t lambda_t)` per layer, which
            keeps the ReLU coefficient from dying on every token.
        train_z: Train the steering vectors (full PSR). False trains only the coefficient probe.
        seed: Seed of the validation split and of parameter shuffling.

    Fixes for the two gaps of the Nov 22 frozen PSR (research report Nov 22; ags/STEERING_PLAN.md):

        keep_coef: Weight of the keep loss (Gap 1, "learn when not to steer"; MAT-Steer's L_pos,
            the circuit-breaker retain loss). On keep examples (`psr/keep.jsonl`: the base model's
            own answers to prompts it already handles well) the target is the unsteered model, and
            the loss is the squared change the edit causes at the response tokens, per layer,
            divided by `T * (init_alpha * m)^2` (one reference AGS push per token), so the
            untrained AGS edit scores about 1 and "no change" scores 0. 0 turns it off. The
            regularizer `reg_coef` never applies to keep examples (it would force the gate open).
        z_init: `"ags"`: `z_l = init_alpha * m * u_l` (the AGS edit). `"lsq"` (Gap 2): the AGS
            direction at the least-squares scale of the prefix shift, `z_l = c_l * u_l` with
            `c_l = mean_t <d_l - d_prev, u_l>`, where `d_l` is the prefix shift at layer `l` and
            `d_prev` the shift at the previous steered layer (each layer adds only the increment).
        lr_z: Learning rate of `z` (None: `lr`). The gate (`w`, `b`) uses `lr`.
        max_push_frac: If set, the per-token push is capped at `max_push_frac * ||h||`, in training
            and at inference (`controls/psr.py`). Aimed at Gemma's large norms.
        token_scope: Override the model's token scope (`"all"` or `"after_prompt"`); None = default.
        patience: Stop when the selection loss has not improved for this many epochs (None: never).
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PSRConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in data.items() if key in known})
