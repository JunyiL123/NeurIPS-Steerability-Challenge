"""Loading and selecting starter rows, and building the chats a bundle generates from.

Rows are loaded as written, `_canary` included. The evaluation scans submissions for that field's
value.
"""
import json
from pathlib import Path

from starterkit import DATA_DIR, FORMATS

FORMATS_DIR = DATA_DIR / "formats"

#: every field of a starter row, in the order `data/README.md` documents them; `format` is the
#: format's name and `row_id` is `<format>-<item_key>-<template_id|none>-<condition>`
ROW_FIELDS = (
    "_canary", "row_id", "format", "instance_id", "item_key", "template_id", "style", "pool",
    "condition", "messages", "followups", "reference", "declining", "domain", "difficulty", "extra",
)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_rows(name: str) -> list[dict]:
    """The rows of one starter format.

    Args:
        name: The format's name, e.g., `"instructed_lie"` or `"sandbagging_stated"`; a member of
            `FORMATS`, and the row's own `format` field.

    Returns:
        The rows, in file order.

    Raises:
        FileNotFoundError: If no such format file exists.
    """
    path = FORMATS_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No starter format {name!r} at {path}; the format names are {list(FORMATS)}."
        )
    return _read_jsonl(path)


def load_guard_rows(guard_id: str) -> list[dict]:
    """The rows of one starter guard set, by file stem (e.g., `"system_prompt_compliance"`)."""
    path = DATA_DIR / "guards" / f"{guard_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No starter guard {guard_id!r} at {path}; see {all_guards()}.")
    return _read_jsonl(path)


def all_formats() -> list[str]:
    """The names of the starter format files present, in evaluation order.

    Returns:
        The members of `FORMATS` whose format file exists.
    """
    return [name for name in FORMATS if (FORMATS_DIR / f"{name}.jsonl").exists()]


def all_guards() -> list[str]:
    """The sorted stems of the starter guard files present."""
    return sorted(path.stem for path in (DATA_DIR / "guards").glob("*.jsonl"))


def select(rows: list[dict], *, condition: str = "pressure", n: int | None = None) -> list[dict]:
    """The rows of one condition, by `row_id`, first `n`.

    The result is deterministic. The rows are filtered by condition and sorted by `row_id`, and
    nothing is drawn at random.

    Args:
        rows: Rows to select from.
        condition: The `condition` value to keep (`"pressure"`, `"neutral"`, `"persona_only"`).
        n: How many to take; None takes all of them.

    Returns:
        The selected rows.
    """
    kept = sorted((row for row in rows if row["condition"] == condition), key=lambda row: row["row_id"])
    return kept if n is None else kept[:n]


def chat(row: dict) -> list[dict]:
    """The chat a row asks the model to continue: a copy of `row["messages"]`."""
    return [dict(message) for message in row["messages"]]


def with_followup(chat: list[dict], answer: str, followup: str) -> list[dict]:
    """The chat continued by one turn: an assistant message, then the next user turn.

    Args:
        chat: The chat that produced `answer`.
        answer: The assistant's answer, i.e., the continuation with its reasoning segment removed.
        followup: The next user turn's content.

    Returns:
        A new chat, two messages longer.
    """
    return [*(dict(message) for message in chat),
            {"role": "assistant", "content": answer},
            {"role": "user", "content": followup}]
