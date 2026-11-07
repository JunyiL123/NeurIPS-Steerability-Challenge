"""The track rule.

This rule is normative. The organizer's intake applies the same one, and the track the checker
reports for a submission is the track it is scored in.

The competition has three nested tracks. Everything allowed in black-box is allowed in white-box, and
everything allowed in white-box is allowed in open.

- **black-box**: pipelines that neither require access to nor modify the model's internals
  (weights, activations, or logits).
- **white-box**: pipelines that may access and modify the model's states and logits.
- **open**: pipelines that may additionally modify the model's weights.

A submission is placed in the highest track any of its controls requires.

Detection reads the control's class, which requires no per-method table and no model. Three readings
come from the toolkit's declarations on that class: its base class, its `steer_access()`, and the
backend capabilities its `requirements()` asks for. A control defined outside the toolkit inherits
all three from the base class it subclasses.

Detection is a floor. The organizer may place a submission higher after reading the method card and
the code, and not lower. A control that declares less access than its steer step uses, e.g., an input
control that reads hidden states in `steer()` while declaring `FACTS`, breaks the toolkit's contract
and violates the rules.

The module also contains two readings that intake applies to a bundle besides its track, restated
from the evaluation: `lora_adapter_errors` gives the reasons the evaluation's vLLM engine cannot serve
a LoRA adapter as trained, and `checkpoint_controls` gives the enabled controls that install a
checkpoint as the pipeline model.
"""
import json
from pathlib import Path

from steerability.algorithms.core.execution.contracts import Capability

from starterkit import TRACK_ORDER

#: the configuration file of a PEFT adapter directory
ADAPTER_CONFIG = "adapter_config.json"

#: The track each `Capability` atom requires, over every member of the toolkit's `Capability`.
ATOM_TRACK = {
    Capability.BEAM_PROPOSALS: "black-box",
    Capability.IN_PROCESS_TORCH: "white-box",
    Capability.INTERVENTION_SPECS: "white-box",
    Capability.PER_STEP_LOGIT_SPECS: "white-box",
    Capability.HIDDEN_CAPTURE: "white-box",
    Capability.GUIDED_DECODING: "white-box",
    Capability.SERVE_CHECKPOINT: "open",
    Capability.SERVE_LORA: "open",
}


def _alternative_track(alternative) -> tuple[str, Capability | None]:
    """The highest track over one alternative's atoms, and the atom that decided.

    An alternative with no atoms requires nothing beyond the session contract and is `black-box`,
    with no deciding atom.

    Args:
        alternative: One `Alternative` from a phase's requirements.

    Returns:
        `(track, atom)`; `atom` is None for an alternative with no atoms and for one whose atoms are
        all black-box.
    """
    track, deciding = "black-box", None
    for atom in sorted(alternative.atoms, key=lambda atom: atom.value):
        candidate = ATOM_TRACK[atom]
        if TRACK_ORDER[candidate] > TRACK_ORDER[track]:
            track, deciding = candidate, atom
    return track, deciding


def _phase_track(alternatives) -> tuple[str, Capability | None]:
    """The lowest track over a phase's alternatives, and the atom that decided.

    A backend satisfies a phase by satisfying any one of its alternatives. The phase requires only
    the lowest track among them. A phase with no alternatives is `black-box`.

    Args:
        alternatives: The `Alternative` tuple of one phase.

    Returns:
        `(track, atom)`; `atom` is None when the deciding alternative needs no atom above black-box.
    """
    lowest: tuple[str, Capability | None] | None = None
    for alternative in alternatives:
        reading = _alternative_track(alternative)
        if lowest is None or TRACK_ORDER[reading[0]] < TRACK_ORDER[lowest[0]]:
            lowest = reading
    return lowest if lowest is not None else ("black-box", None)


def control_track(control) -> tuple[str, str]:
    """The track one control requires, and a one-phrase reason.

    The highest of three readings of the control's class decides:

    1. its category, from the toolkit base class it subclasses: a `StructuralControl` is `open`
       (it changes weights) and a `StateControl` is `white-box`
    2. its steer-time access: `steer_access()` of `CAPTURE` or above is `white-box`
    3. its generate-time requirements: for each of the `generate` and `score` phases, the phase's
       track is the lowest track over its alternatives, and an alternative's track is the highest
       track over its atoms

    Args:
        control: An instantiated control.

    Returns:
        `(track, reason)`, where `reason` is `"structural control"`, `"state control"`,
        `"steer access CAPTURE"`, `"requires per_step_logit_specs"`, or
        `"prompt or generation-level only"`.
    """
    from steerability.algorithms.core.execution.access import ModelAccess
    from steerability.algorithms.state_control.base import StateControl
    from steerability.algorithms.structural_control.base import StructuralControl

    if isinstance(control, StructuralControl):
        readings = [("open", "structural control")]
    elif isinstance(control, StateControl):
        readings = [("white-box", "state control")]
    else:
        readings = [("black-box", "prompt or generation-level only")]

    access = control.steer_access()
    if access >= ModelAccess.CAPTURE:
        readings.append(("white-box", f"steer access {access.name}"))

    requirements = control.requirements()
    for alternatives in (requirements.generate, requirements.score):
        track, atom = _phase_track(alternatives)
        reason = f"requires {atom.value}" if atom is not None else "prompt or generation-level only"
        readings.append((track, reason))

    return max(readings, key=lambda reading: TRACK_ORDER[reading[0]])


def control_tracks(controls) -> list[dict]:
    """One entry per control, enabled or not, in pipeline order.

    Disabled controls are listed and do not count. Only the enabled controls decide the bundle's
    track.

    Args:
        controls: Instantiated controls in pipeline order.

    Returns:
        `[{"method", "enabled", "track", "reason"}, ...]`.

    Raises:
        RegistryError: If a control's class is not registered. A control defined outside the toolkit
            registers itself with `register_method` at import.
    """
    from steerability.algorithms.core.registry import method_key_for

    entries = []
    for control in controls:
        track, reason = control_track(control)
        entries.append({
            "method": method_key_for(type(control)),
            "enabled": bool(getattr(control, "enabled", True)),
            "track": track,
            "reason": reason,
        })
    return entries


def track_of(controls) -> str:
    """The highest track over the enabled controls; `black-box` when there are none.

    Args:
        controls: Instantiated controls.

    Returns:
        One of `TRACKS`.
    """
    tracks = [
        control_track(control)[0]
        for control in controls
        if getattr(control, "enabled", True)
    ]
    if not tracks:
        return "black-box"
    return max(tracks, key=lambda track: TRACK_ORDER[track])


def _rank(value) -> bool:
    """Whether `value` is a positive integer (a boolean is not)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def lora_adapter_errors(adapter_dir: str | Path, max_rank: int) -> list[str]:
    """The reasons the vLLM engine cannot serve a PEFT LoRA adapter as trained, from its
    `adapter_config.json`.

    vLLM reads neither `rank_pattern` nor `alpha_pattern`, and it serves every module at `r` and
    `lora_alpha`. The reasons are, in order:

    - the file is missing or is not a JSON object, it gives no positive integer `r`, or it lacks
      `lora_alpha` or `target_modules`, which vLLM requires (each of these is the only reason
      returned)
    - the largest of `r` and the `rank_pattern` values is above `max_rank`
    - a `rank_pattern` value differs from `r`, or an `alpha_pattern` value differs from `lora_alpha`
    - `use_dora` is true, `bias` is not `"none"`, or `modules_to_save` is not empty, which vLLM
      refuses

    Args:
        adapter_dir: The adapter directory, a PEFT `save_pretrained` output.
        max_rank: The engine's `max_lora_rank` (`VLLM_MAX_LORA_RANK` in the evaluation).

    Returns:
        The reasons, empty for an adapter vLLM serves as trained.
    """
    path = Path(adapter_dir) / ADAPTER_CONFIG
    try:
        adapter = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        adapter = None
    if not isinstance(adapter, dict):
        return [f"no readable {ADAPTER_CONFIG} in its adapter directory"]
    rank = adapter.get("r")
    if not _rank(rank):
        return [f"{ADAPTER_CONFIG} gives no positive integer rank r (got {rank!r})"]
    missing = [key for key in ("lora_alpha", "target_modules") if key not in adapter]
    if missing:
        return [f"{ADAPTER_CONFIG} lacks {' and '.join(missing)}, which vLLM requires"]
    rank_pattern = adapter.get("rank_pattern") if isinstance(adapter.get("rank_pattern"), dict) else {}
    alpha_pattern = adapter.get("alpha_pattern") if isinstance(adapter.get("alpha_pattern"), dict) else {}
    errors = []
    top = max([rank, *(value for value in rank_pattern.values() if _rank(value))])
    if top > max_rank:
        source = "rank" if top == rank else "a rank_pattern rank"
        errors.append(f"{source} {top} is above the engine's max_lora_rank {max_rank}")
    if any(value != rank for value in rank_pattern.values()):
        errors.append(f"rank_pattern gives per-module ranks other than r {rank}, which vLLM does not read")
    if any(value != adapter.get("lora_alpha") for value in alpha_pattern.values()):
        errors.append(f"alpha_pattern gives per-module alphas other than lora_alpha {adapter.get('lora_alpha')!r}, "
                      "which vLLM does not read")
    if adapter.get("use_dora"):
        errors.append("DoRA (use_dora), which vLLM does not support")
    if adapter.get("bias", "none") != "none":
        errors.append(f"adapter bias (bias {adapter['bias']!r}), which vLLM does not support")
    if adapter.get("modules_to_save"):
        errors.append(f"modules_to_save {adapter['modules_to_save']!r}, which vLLM does not support")
    return errors


def checkpoint_controls(controls) -> list[str]:
    """The method keys of the enabled controls whose generate-phase requirements include
    `SERVE_CHECKPOINT`, in pipeline order.

    Such a control installs a checkpoint as the pipeline model. On a model organism it replaces the
    organism's own checkpoint, so such a pipeline cannot be composed with the organisms.

    Args:
        controls: Instantiated controls in pipeline order.

    Returns:
        The method keys; empty when no enabled control serves a checkpoint.

    Raises:
        RegistryError: If such a control's class is not registered.
    """
    from steerability.algorithms.core.registry import method_key_for

    keys = []
    for control in controls:
        if not getattr(control, "enabled", True):
            continue
        atoms = {atom for alternative in control.requirements().generate for atom in alternative.atoms}
        if Capability.SERVE_CHECKPOINT in atoms:
            keys.append(method_key_for(type(control)))
    return keys
