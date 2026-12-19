# Utility helpers for cleaning model-generated text before validation/extraction.

from __future__ import annotations

import re
import unicodedata


_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", flags=re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", flags=re.IGNORECASE)
_LEADING_THINK_RE = re.compile(r"^\s*<think\b[^>]*>", flags=re.IGNORECASE)

# Gemma 4 can emit a thought channel in text decodes when thinking is enabled.
_GEMMA_THOUGHT_CHANNEL_RE = re.compile(
    r"<\|channel\>thought\s*.*?<channel\|>",
    flags=re.IGNORECASE | re.DOTALL,
)
_GEMMA_THINK_TOKEN_RE = re.compile(r"<\|think\|>", flags=re.IGNORECASE)
_GEMMA_TURN_TOKEN_RE = re.compile(r"<(?:\|turn|turn\|)>", flags=re.IGNORECASE)
# Turn boundary token(s) that mark the END of the model's answer turn. Gemma 4
# emits these two spellings; anything AFTER the first one is a new (leaked) turn.
_TURN_BOUNDARY_RE = re.compile(r"<\|turn>|<turn\|>", flags=re.IGNORECASE)


def _is_word_char(char: str) -> bool:
    if not char:
        return False
    category = unicodedata.category(char)
    return category[0] in {"L", "M", "N"} or category == "Pc"


def contains_standalone_phrase(text: str, phrase: str) -> bool:
    """Return whether ``phrase`` appears outside larger Unicode word tokens."""
    phrase = phrase.strip()
    if not text or not phrase:
        return False

    for match in re.finditer(re.escape(phrase), text, flags=re.IGNORECASE):
        before = text[match.start() - 1] if match.start() else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if not _is_word_char(before) and not _is_word_char(after):
            return True
    return False


def strip_reasoning_blocks(text: str) -> str:
    """Remove explicit reasoning/thinking blocks from generated text.

    Reasoning models may prepend hidden-thought text such as
    ``<think>...</think>``. Gemma 4 can use a thought channel tokenization
    pattern. These blocks should not count toward story validation or activation
    pooling, where we want the actual generated story/content.
    """
    if not text:
        return text

    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _GEMMA_THOUGHT_CHANNEL_RE.sub("", cleaned)

    # If a model starts an unterminated think block, keep only content after the
    # first blank-line boundary. If there is no such boundary, there is no usable
    # answer content to preserve.
    if _LEADING_THINK_RE.search(cleaned):
        after_open = _LEADING_THINK_RE.sub("", cleaned, count=1)
        parts = re.split(r"\n\s*\n", after_open, maxsplit=1)
        cleaned = parts[1] if len(parts) > 1 else ""

    cleaned = _THINK_TAG_RE.sub("", cleaned)
    cleaned = _GEMMA_THINK_TOKEN_RE.sub("", cleaned)
    cleaned = _GEMMA_TURN_TOKEN_RE.sub("", cleaned)
    return cleaned.strip()


def cut_at_turn_boundary(text: str) -> str:
    """Return only the FIRST turn's content.

    Gemma 4 sometimes runs past its answer (its turn-end token is not in
    ``eos_token_id``) into a NEW assistant turn, where it leaks a re-thinking /
    regeneration block (``…答案。<turn|><turn|>thought\\nThinking Process:…``). The
    real answer is everything before the first turn boundary; drop the rest.
    """
    if not text:
        return text
    return _TURN_BOUNDARY_RE.split(text, maxsplit=1)[0]


def clean_generated_text(text: str, special_tokens=()) -> str:
    """Clean a raw ``skip_special_tokens=False`` decode of a generation.

    Order matters: (1) drop a leaked trailing turn (``cut_at_turn_boundary``);
    (2) strip any ``<|channel>thought…<channel|>`` reasoning block that DID carry
    delimiters (``strip_reasoning_blocks``); (3) remove leftover special tokens
    (``<turn|>``, ``<eos>``, …) so only the answer text remains. Decoding must
    keep special tokens (``skip_special_tokens=False``) or the turn boundary is
    invisible to step (1).
    """
    text = cut_at_turn_boundary(text or "")
    text = strip_reasoning_blocks(text)
    for tok in special_tokens:
        if tok:
            text = text.replace(tok, "")
    return text.strip()
