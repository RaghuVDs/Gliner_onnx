"""Context-word enhancement (Presidio-style) for pattern recognizers.

A recognizer's context words are compiled once into a single word-boundary
alternation; at match time only a bounded window around the candidate span is
searched, so cost is O(window) per candidate regardless of text size.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from re import Pattern

from ..normalize import NormalizedText


def compile_context(words: Sequence[str]) -> Pattern[str] | None:
    """Compile context words/phrases into one case-insensitive alternation."""
    if not words:
        return None
    # longest-first so multiword phrases win over their prefixes
    parts = sorted((re.escape(w.lower()) for w in words), key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(parts) + r")(?![a-z0-9])")


def has_context(
    view: NormalizedText,
    start: int,
    end: int,
    pattern: Pattern[str] | None,
    window_before: int,
    window_after: int,
) -> bool:
    """Whether any context word occurs near the [start, end) candidate span."""
    if pattern is None:
        return False
    lo = max(0, start - window_before)
    hi = min(len(view.text_lower), end + window_after)
    return pattern.search(view.text_lower, lo, hi) is not None
