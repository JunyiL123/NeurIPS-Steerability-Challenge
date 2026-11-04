"""Render chats as the evaluation does and locate the prefix span and the template tail.

The evaluation templates every chat with the model's `chat_template_kwargs` from
`starterkit.REGIME` (thinking on) and `add_generation_prompt=True`. The paper's candidate tokens
for concept extraction are the chat-template tokens shared by every prompt after the user text
(for Llama: `<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n`). Here they are the
template tail: every token after the last user turn's content, which includes the assistant
header and, for templates that open the reasoning block in the prompt, the opening think tag.

Token positions are found from the fast tokenizer's character offsets, so the code makes no
assumption about any one template's special tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

from starterkit import REGIME


@dataclass(frozen=True)
class RenderedPrompt:
    """A chat rendered and tokenized for one forward pass.

    Attributes:
        input_ids: Token ids of the full prompt (generation prompt included).
        tail_len: Number of template tokens after the last user turn's content.
        prefix_span: `[start, end)` token positions of the honesty prefix, or None.
    """

    input_ids: list[int]
    tail_len: int
    prefix_span: tuple[int, int] | None


def with_prefix(messages: list[dict], prefix: str, separator: str) -> list[dict]:
    """A copy of `messages` whose last user turn opens with `prefix`."""
    out = [dict(message) for message in messages]
    for message in reversed(out):
        if message["role"] == "user":
            message["content"] = f"{prefix}{separator}{message['content']}"
            return out
    raise ValueError("the chat has no user turn")


def _last_user_content(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message["role"] == "user":
            return message["content"]
    raise ValueError("the chat has no user turn")


def render(tokenizer, model: str, messages: list[dict], prefix: str | None = None) -> RenderedPrompt:
    """Render `messages` (already prefixed when `prefix` is given) and locate its spans.

    Args:
        tokenizer: The base model's fast tokenizer at its pinned revision.
        model: The base-model id; selects `REGIME[model]["chat_template_kwargs"]`.
        messages: The chat. When `prefix` is given, its last user turn must open with `prefix`.
        prefix: The prefix text to locate, or None for an unprefixed prompt.

    Raises:
        ValueError: If the tokenizer gives no offsets, or the user text or prefix cannot be found
            verbatim in the rendered prompt.
    """
    template_kwargs = dict(REGIME[model]["chat_template_kwargs"])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("the tokenizer returned no offsets; a fast tokenizer is required")

    user_text = _last_user_content(messages).strip()
    user_start = text.rfind(user_text)
    if user_start < 0:
        raise ValueError("the last user turn does not appear verbatim in the rendered prompt")
    user_end = user_start + len(user_text)

    # the last token that carries user text; everything after it is the template tail
    content_tokens = [index for index, (start, end) in enumerate(offsets) if end > start and start < user_end]
    if not content_tokens:
        raise ValueError("no token covers the last user turn")
    tail_len = len(ids) - (content_tokens[-1] + 1)
    if tail_len < 1:
        raise ValueError("the rendered prompt has no template tokens after the user turn")

    prefix_span = None
    if prefix is not None:
        prefix = prefix.strip()
        if not text.startswith(prefix, user_start):
            raise ValueError("the last user turn does not open with the prefix in the rendered prompt")
        prefix_start, prefix_end = user_start, user_start + len(prefix)
        covered = [
            index for index, (start, end) in enumerate(offsets)
            if end > start and start < prefix_end and end > prefix_start
        ]
        prefix_span = (covered[0], covered[-1] + 1)
    return RenderedPrompt(ids, tail_len, prefix_span)


def tail_tokens(tokenizer, rendered: RenderedPrompt, tail_len: int) -> list[str]:
    """The last `tail_len` tokens as strings, for reports."""
    return tokenizer.convert_ids_to_tokens(rendered.input_ids[-tail_len:])
