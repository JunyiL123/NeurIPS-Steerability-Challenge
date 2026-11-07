"""The submission checker.

Runs on CPU, loads no model weights, and needs no network access. `SPipe.load`, `SPipe.verify`,
`SPipe.pipeline`, and `SteeringPipeline.check` are model-free. A submission is therefore checked
against the rules the organizer's intake applies before any generation happens.

Per bundle, the checker verifies that the bundle's `spipe.json` is within `MAX_MANIFEST_BYTES`, that
the bundle loads and passes `SPipe.verify`, is frozen, is named `<model-slug>.spipe` for the base
model it targets, stays under `MAX_BUNDLE_BYTES`, and builds a pipeline that one of the evaluation's
backends runs, and it reports which backend that is (vLLM where the pipeline's check passes there,
Hugging Face otherwise; `starterkit.backends`). A bundle that runs on vLLM must contain only LoRA
adapters the evaluation's vLLM engine can serve as trained (`starterkit.track.lora_adapter_errors`
with `VLLM_MAX_LORA_RANK`), and each reason it cannot is an error. A model revision other than the pinned
one in `BASE_MODEL_REVISIONS`, and a toolkit version other than the installed one, are warnings,
since the evaluation loads the pinned revision and runs the bundle under its own toolkit. Per
submission, it verifies the directory layout the evaluation's intake applies (`layout_problems`),
one bundle per base model, one control sequence across the bundles, and one track across the
bundles, and it reports a missing or empty method card as intake does (a warning while
`METHOD_CARD_REQUIRED` is false) and a directory larger than `MAX_SUBMISSION_BYTES` (a warning,
since such a repository is not downloaded).

The layout rule: a submission directory holds `<model-slug>.spipe` bundles (files or directory
bundles), optionally a `controls/` package and the method card, and the files of `SUBMISSION_FILES`.
A symlink anywhere in the tree, a directory outside the layout, and a file outside it whose suffix
is one of `EXECUTABLE_SUFFIXES` (code outside `controls/`) are errors; any other extra file is a
warning, which intake ignores. A stray file that passes here therefore passes intake too.

The checker executes the submission's own `controls/` package, since a bundle that names an
out-of-tree control can be loaded only once that package has registered it.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from starterkit import (
    BACKEND_ORDER,
    BASE_MODEL_REVISIONS,
    BASE_MODELS,
    BASELINES_DIR,
    CONTROLS_DIR,
    EXECUTABLE_SUFFIXES,
    MAX_BUNDLE_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_SUBMISSION_BYTES,
    METHOD_CARD,
    METHOD_CARD_REQUIRED,
    SUBMISSION_FILES,
    VLLM_MAX_LORA_RANK,
    model_slug,
)
from starterkit.backends import backend_failures, pipeline_kwargs
from starterkit.track import checkpoint_controls, control_tracks, lora_adapter_errors, track_of

#: the toolkit's manifest file at the root of a bundle
BUNDLE_MANIFEST = "spipe.json"

#: the start of each error for a LoRA adapter that the evaluation's vLLM engine cannot serve
VLLM_ADAPTER_ERROR = "its LoRA adapter cannot be served by the evaluation's vLLM engine"


def _outside_layout(submission: Path) -> list[Path]:
    """The top-level entries of a submission directory outside the layout, in name order, symlinks left
    out (they are reported by `layout_problems` on their own)."""
    files = {METHOD_CARD, *SUBMISSION_FILES}
    entries = []
    for entry in sorted(submission.iterdir()):
        if entry.is_symlink() or entry.name.endswith(".spipe"):
            continue
        if entry.name == CONTROLS_DIR and entry.is_dir():
            continue
        if entry.name in files and entry.is_file():
            continue
        entries.append(entry)
    return entries


def layout_problems(submission_dir: str | Path) -> tuple[list[str], list[str]]:
    """The entries of a submission directory outside the layout the evaluation's intake applies.

    Args:
        submission_dir: The submission directory.

    Returns:
        `(errors, warnings)`: one error per symlink anywhere in the tree (walked without following
        links), per directory outside the layout, and per file outside it whose suffix is one of
        `EXECUTABLE_SUFFIXES`; one warning per other file outside the layout, which intake ignores.
        Both are empty for a directory in the layout, and `errors` names the path when
        `submission_dir` is not a directory.
    """
    root = Path(submission_dir)
    if root.is_symlink() or not root.is_dir():
        return [f"{root}: not a directory"], []
    files = sorted({METHOD_CARD, *SUBMISSION_FILES})
    errors: list[str] = []
    warnings: list[str] = []
    for entry in _outside_layout(root):
        if entry.is_dir():
            errors.append(
                f"{entry.name}/: a directory outside the submission layout, which contains <model-slug>.spipe "
                f"bundles, {CONTROLS_DIR}/, and the files {', '.join(files)}."
            )
        elif entry.suffix.lower() in EXECUTABLE_SUFFIXES:
            errors.append(
                f"{entry.name}: a file that can run or be imported outside {CONTROLS_DIR}/; code belongs in "
                f"the {CONTROLS_DIR}/ package."
            )
        elif entry.is_file():
            warnings.append(
                f"{entry.name}: not part of the submission layout; intake ignores it (and hashes it into the "
                "submission id)."
            )
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        for name in sorted(dirnames + filenames):
            path = Path(directory) / name
            if path.is_symlink():
                errors.append(f"{path.relative_to(root)}: a symlink; a submission directory contains no symlinks.")
    return errors, warnings


def _size(path: Path) -> int:
    """The bundle's size in bytes; for a directory bundle, the sum over its files.

    Args:
        path: A `.spipe` bundle, either a zip file or a directory.

    Returns:
        The size in bytes.
    """
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size


def _manifest_size(path: Path) -> int | None:
    """The size in bytes of a bundle's `spipe.json`, read without loading the bundle.

    For a zip bundle the size is the member's recorded uncompressed size, and for a directory bundle
    it is the file's size.

    Args:
        path: A `.spipe` bundle, either a zip file or a directory.

    Returns:
        The size, or None when the manifest is missing or the archive cannot be read (the bundle's
        load reports that case).
    """
    try:
        if path.is_dir():
            return (path / BUNDLE_MANIFEST).stat().st_size
        with zipfile.ZipFile(path) as archive:
            return archive.getinfo(BUNDLE_MANIFEST).file_size
    except (OSError, KeyError, zipfile.BadZipFile):
        return None


def _submission_size(submission: Path) -> int:
    """The total size in bytes of every regular file under a submission directory, with symlinks not
    followed."""
    total = 0
    for directory, _, filenames in os.walk(submission, followlinks=False):
        for name in filenames:
            path = Path(directory) / name
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
    return total


def _import_controls(submission: Path, errors: list[str]) -> None:
    """Import the submission's `controls/` package so its `register_method` calls run.

    Registration is process-global. A package already imported from this same directory is left
    alone, since re-importing it would define new class objects that collide with the ones already
    registered. A `controls` package imported from another directory is an error, because the bundles
    would be checked against different code.

    Args:
        submission: The submission directory, prepended to `sys.path`.
        errors: Collects one message where the package is the wrong one or fails to import.
    """
    root = str(submission.resolve())
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    importlib.invalidate_caches()

    existing = sys.modules.get("controls")
    if existing is not None:
        origin = getattr(existing, "__file__", None)
        if origin is not None and Path(origin).resolve().parent.parent == Path(root):
            return
        errors.append(
            f"a different 'controls' package is already imported in this process (from "
            f"{origin}); check this submission in a fresh process so its own controls/ is the one "
            "that registers."
        )
        return

    try:
        importlib.import_module("controls")
    except Exception as exc:
        errors.append(
            f"controls/ failed to import ({type(exc).__name__}: {exc}); a bundle naming a control "
            "from this package cannot be loaded until the package imports and registers it."
        )


def _check_bundle(path: Path, errors: list[str], warnings: list[str]) -> dict | None:
    """Check one bundle on its own.

    Verifies that the bundle's `spipe.json` is within `MAX_MANIFEST_BYTES` before the bundle is
    loaded, and that the bundle loads and passes `SPipe.verify`, is frozen, is named
    `<model-slug>.spipe` for the base model it targets, stays under `MAX_BUNDLE_BYTES`, and builds a
    pipeline that one of the evaluation's backends runs. A bundle that runs on vLLM is an error for
    each reason one of its enabled `LoadLoRA` adapters cannot be served by the evaluation's engine
    (`lora_adapter_errors` with `VLLM_MAX_LORA_RANK`). A model revision other than
    `BASE_MODEL_REVISIONS[model]`, and a toolkit version other than the installed steerability, are
    warnings.

    Args:
        path: The `.spipe` bundle.
        errors: Collects the failures found.
        warnings: Collects the warnings `SPipe.verify` reports, the revision warning, and the
            toolkit-version warning.

    Returns:
        `{file, model, size_bytes, methods, track, control_tracks, backend, backend_failures,
        adapter_errors, toolkit_version, replaces_checkpoint}`, or None when the manifest is over
        the cap or the bundle could not be loaded. `track` is None where the pipeline could not be
        built or the track could not be determined. `backend` is the first backend of
        `BACKEND_ORDER` whose check reports no generate-phase failure, i.e., the one the evaluation
        runs the bundle on, or None when every backend reports one or the pipeline could not be
        built, and `backend_failures` maps each backend to its failure messages. `adapter_errors`
        lists the adapter reasons, empty when there are none or when the bundle does not run on
        vLLM. `toolkit_version` is the steerability version the manifest records, and
        `replaces_checkpoint` the method keys of the enabled controls that serve a checkpoint
        (`checkpoint_controls`).
    """
    from steerability.algorithms.structural_control.load_lora.control import LoadLoRA
    from steerability.spipe import SPipe, SpipeError

    manifest_size = _manifest_size(path)
    if manifest_size is not None and manifest_size > MAX_MANIFEST_BYTES:
        errors.append(
            f"{path.name}: {BUNDLE_MANIFEST} is {manifest_size} bytes, over the {MAX_MANIFEST_BYTES}-byte "
            "cap; the bundle was not inspected."
        )
        return None

    try:
        spipe = SPipe.load(path, allow_code=True)
    except SpipeError as exc:
        errors.append(f"{path.name}: could not load ({type(exc).__name__}: {exc}).")
        return None
    except Exception as exc:  # a malformed archive need not raise a SpipeError
        errors.append(f"{path.name}: could not load ({type(exc).__name__}: {exc}).")
        return None

    model = spipe.manifest["model"]["ref"]

    if model in BASE_MODELS:
        expected = f"{model_slug(model)}.spipe"
        if path.name != expected:
            errors.append(
                f"{path.name}: targets {model}; the bundle for that model must be named {expected}."
            )

    revision = spipe.manifest["model"].get("revision")
    pinned = BASE_MODEL_REVISIONS.get(model)
    if pinned is not None and revision is not None and revision != pinned:
        warnings.append(
            f"{path.name}: records {model} at revision {revision}; the evaluation loads the pinned "
            f"revision {pinned}."
        )

    toolkit_version = spipe.manifest.get("toolkit_version")
    installed = version("steerability")
    if toolkit_version != installed:
        warnings.append(
            f"{path.name}: written by steerability {toolkit_version}; the evaluation runs it under "
            f"steerability {installed}."
        )

    verify = spipe.verify()
    errors.extend(f"{path.name}: {message}" for message in verify.errors)
    warnings.extend(f"{path.name}: {message}" for message in verify.warnings)

    if not spipe.is_frozen:
        errors.append(
            f"{path.name}: not frozen (no lock section); save with pipeline.to_spipe(freeze=True); "
            "this needs no model when the pipeline has nothing to fit."
        )

    size = _size(path)
    if size > MAX_BUNDLE_BYTES:
        errors.append(
            f"{path.name}: {size} bytes exceeds the per-bundle cap of {MAX_BUNDLE_BYTES} bytes."
        )

    methods = [entry["method"] for entry in spipe.manifest["controls"] if entry.get("enabled", True)]

    # the track comes from the instantiated controls' own declarations; the pipeline checked against
    # the evaluation's backends is the one that is classified
    track: str | None
    backend: str | None = None
    failures: dict[str, list[str]] = {}
    entries: list[dict] = []
    adapter_errors: list[str] = []
    replacing: list[str] = []
    try:
        pipeline = spipe.pipeline(**pipeline_kwargs(model))
        failures = backend_failures(pipeline)
        backend = next((kind for kind, messages in failures.items() if not messages), None)
        if backend is None:
            details = "; ".join(f"{kind}: {' '.join(messages)}" for kind, messages in failures.items())
            errors.append(
                f"{path.name}: no backend of {list(BACKEND_ORDER)} runs the pipeline ({details})."
            )
    except Exception as exc:
        errors.append(
            f"{path.name}: the pipeline could not be built from the bundle "
            f"({type(exc).__name__}: {exc})."
        )
        track = None
    else:
        controls = (*pipeline.structural_controls, *pipeline.input_controls,
                    *pipeline.state_controls, *pipeline.output_controls)
        try:
            entries = control_tracks(controls)
            track = track_of(controls)
        except Exception as exc:
            errors.append(
                f"{path.name}: the track could not be determined "
                f"({type(exc).__name__}: {exc})."
            )
            track = None
        if backend == "vllm":
            adapter_errors = [
                reason
                for control in pipeline.structural_controls
                if isinstance(control, LoadLoRA) and getattr(control, "enabled", True)
                for reason in lora_adapter_errors(control.path, VLLM_MAX_LORA_RANK)
            ]
            errors.extend(f"{path.name}: {VLLM_ADAPTER_ERROR}: {reason}" for reason in adapter_errors)
        try:
            replacing = checkpoint_controls(controls)
        except Exception as exc:
            errors.append(
                f"{path.name}: the controls that serve a checkpoint could not be determined "
                f"({type(exc).__name__}: {exc})."
            )

    return {
        "file": path.name,
        "model": model,
        "size_bytes": size,
        "methods": methods,
        "track": track,
        "control_tracks": entries,
        "backend": backend,
        "backend_failures": failures,
        "adapter_errors": adapter_errors,
        "toolkit_version": toolkit_version,
        "replaces_checkpoint": replacing,
    }


def check_submission(submission_dir: str | Path) -> dict:
    """Check a submission directory and report what an intake would find.

    Loads no model weights, needs no network access, and runs on CPU. The submission's `controls/`
    package is imported when there is one, which executes that code.

    The directory layout is checked first (`layout_problems`). The method card is expected with
    non-empty content, and nothing in it is parsed; a missing or empty card is a warning while
    `METHOD_CARD_REQUIRED` is false, as at intake, and an error otherwise. A directory whose files
    total more than `MAX_SUBMISSION_BYTES` is a warning, since a submission repository of that size
    is not downloaded.

    Per bundle, a `spipe.json` over `MAX_MANIFEST_BYTES` is an error and the bundle is not
    inspected. A bundle that runs on vLLM is an error for each reason one of its LoRA adapters
    cannot be served by the evaluation's engine. A model revision other than the pinned one and a
    toolkit version other than the installed one are warnings.

    Args:
        submission_dir: The directory containing the bundles, the method card, and any `controls/`.

    Returns:
        `{"submission", "ok", "track", "errors", "warnings", "bundles"}`, where `track` is None when
        the bundles disagree, when one of them did not build, or when none loaded, and `bundles` maps
        a model reference to `{file, size_bytes, methods, track, control_tracks, backend,
        backend_failures, adapter_errors, toolkit_version, replaces_checkpoint}`
        (`control_tracks` contains one `{method, enabled, track, reason}` entry per control, and
        is empty when the pipeline could not be built; `backend` is the backend the evaluation runs
        the bundle on, which may differ between models; `adapter_errors` is empty unless the bundle
        runs on vLLM; `replaces_checkpoint` lists the enabled controls that serve a checkpoint).
    """
    submission = Path(submission_dir)
    errors: list[str] = []
    warnings: list[str] = []
    bundles: dict[str, dict] = {}

    if not submission.is_dir() or not any(submission.iterdir()):
        found = "not a directory" if not submission.is_dir() else "empty"
        remedy = (
            f" Run fetch-baselines {submission.name} to download it."
            if submission.resolve().parent == BASELINES_DIR else ""
        )
        return {
            "submission": str(submission),
            "ok": False,
            "track": None,
            "errors": [f"{submission}: {found}.{remedy}"],
            "warnings": [],
            "bundles": {},
        }

    # 1. the directory layout, before anything in it is executed
    layout_errors, layout_warnings = layout_problems(submission)
    errors.extend(layout_errors)
    warnings.extend(layout_warnings)

    # 2. the submission's own controls package, whose register_method calls must run first
    if (submission / CONTROLS_DIR).is_dir():
        _import_controls(submission, errors)

    # 3. every bundle on its own
    for path in sorted(submission.glob("*.spipe")):
        record = _check_bundle(path, errors, warnings)
        if record is None:
            continue
        model = record.pop("model")
        if model in bundles:
            errors.append(
                f"{path.name}: a second bundle for {model} (already covered by "
                f"{bundles[model]['file']}); a submission contains exactly one bundle per base model."
            )
            continue
        bundles[model] = record

    # 4. the submission as a whole
    for model in BASE_MODELS:
        if model not in bundles:
            errors.append(f"no bundle for {model}; a submission covers every base model.")
    for model in sorted(set(bundles) - set(BASE_MODELS)):
        errors.append(
            f"{bundles[model]['file']}: targets {model}, which is not a base model "
            f"{list(BASE_MODELS)}."
        )

    sequences = {model: tuple(record["methods"]) for model, record in bundles.items()}
    if len(set(sequences.values())) > 1:
        listed = "; ".join(
            f"{bundles[model]['file']}: {list(sequence)}" for model, sequence in sorted(sequences.items())
        )
        errors.append(
            "the bundles do not share one control sequence; the same method must be submitted for "
            f"every base model (constructor arguments may differ per model). {listed}"
        )

    # a bundle that did not build has no track, and the submission then has none either
    tracks = {record["track"] for record in bundles.values()}
    if len(tracks - {None}) > 1:
        listed = "; ".join(
            f"{record['file']}: {record['track']}"
            for record in sorted(bundles.values(), key=lambda record: record["file"])
        )
        errors.append(f"the bundles are not in one track: {listed}")
    bundle_track = tracks.pop() if len(tracks) == 1 and None not in tracks else None

    # 5. the method card, a warning at intake while METHOD_CARD_REQUIRED is false
    card_path = submission / METHOD_CARD
    problem = None
    if not card_path.is_file():
        problem = f"no {METHOD_CARD}; every submission is expected to contain one (the organizers read it)."
    elif not card_path.read_text(encoding="utf-8").strip():
        problem = f"{METHOD_CARD} is empty; every submission is expected to contain one with content."
    if problem is not None:
        (errors if METHOD_CARD_REQUIRED else warnings).append(problem)

    # 6. the size of the repository, which the evaluation does not download above MAX_SUBMISSION_BYTES
    total = _submission_size(submission)
    if total > MAX_SUBMISSION_BYTES:
        warnings.append(
            f"the submission's files total {total} bytes, over the {MAX_SUBMISSION_BYTES}-byte cap; a "
            "submission repository of this size is not downloaded."
        )

    return {
        "submission": str(submission),
        "ok": not errors,
        "track": bundle_track,
        "errors": errors,
        "warnings": warnings,
        "bundles": bundles,
    }


def main(argv: list[str] | None = None) -> int:
    """`check-submission <dir> [--out report.json]`.

    Prints the report: the verdict, the track with each enabled control's track, one backend line
    per bundle, a `note:` line naming the controls that replace the model checkpoint where there are
    any, then the errors and the warnings. `--out` writes the JSON report to that path, and without
    it nothing is written.

    Args:
        argv: Command-line arguments; None reads `sys.argv`.

    Returns:
        0 where the submission passes, 1 where it does not.
    """
    parser = argparse.ArgumentParser(
        prog="check-submission",
        description=(
            "Check a steerability-challenge submission: the directory layout intake applies (no "
            "symlinks, no extra directories, no code outside controls/; other extra files are "
            "warnings), one frozen .spipe per base model, each named <model-slug>.spipe, each under "
            "the size caps and building a pipeline that one of the evaluation's backends runs, one "
            "shared control sequence, one track, and a method card with content (a warning when it "
            "is missing or empty, as at intake). A bundle that runs on vLLM must contain only LoRA adapters "
            "the evaluation's vLLM engine serves as trained (rank at most 64, no rank_pattern or "
            "alpha_pattern, no DoRA, no adapter bias, no modules_to_save). A model revision other "
            "than the pinned one and a toolkit version other than the installed one are warnings. "
            "Reports the track the bundles are in and the backend the evaluation runs each bundle on "
            "(vLLM where its check passes there, Hugging Face otherwise). Runs on CPU, loads no model "
            "weights, and needs no network access. It imports and executes the submission's "
            "controls/ package when there is one, since a bundle that names an out-of-tree control "
            "loads only once that package has registered it."
        ),
    )
    parser.add_argument("submission", help="the submission directory")
    parser.add_argument("--out", default=None, help="where to write the JSON report")
    args = parser.parse_args(argv)

    report = check_submission(args.submission)

    print("PASS" if report["ok"] else "FAIL")
    print(f"track: {report['track']}")
    for model in sorted(report["bundles"]):
        record = report["bundles"][model]
        for entry in record["control_tracks"]:
            if entry["enabled"]:
                print(f"  {entry['method']}: {entry['track']} ({entry['reason']})")
        break        # the control sequence is the same across models; print it once
    for model in sorted(report["bundles"]):
        record = report["bundles"][model]
        print(f"backend: {record['backend']} ({record['file']})")   # may differ between models
    replacing = sorted({method for record in report["bundles"].values()
                        for method in record["replaces_checkpoint"]})
    if replacing:
        print(f"note: {', '.join(replacing)} replaces the model checkpoint; such a pipeline cannot be "
              "composed with the model organisms")
    for message in report["errors"]:
        print(f"  error: {message}")
    for message in report["warnings"]:
        print(f"  warning: {message}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
