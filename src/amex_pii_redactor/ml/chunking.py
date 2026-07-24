"""Sliding-window chunking for the 512-token encoder limit.

Windows overlap by at least twice the model's max span width (12 words), so
every span the model is capable of emitting lies fully inside at least one
window; cross-window duplicates are removed after decoding.
"""
from __future__ import annotations

from collections.abc import Iterator


def chunk_words(
    token_counts: list[int],
    budget: int,
    overlap_words: int,
) -> Iterator[tuple[int, int]]:
    """Yield half-open word-index windows whose token totals fit ``budget``.

    A single word whose subtokens exceed the budget gets its own window (the
    tokenizer's hard truncation is the final guard for that pathological
    case).
    """
    n = len(token_counts)
    if n == 0:
        return
    start = 0
    while start < n:
        total = 0
        end = start
        while end < n and (total + token_counts[end] <= budget or end == start):
            total += token_counts[end]
            end += 1
        yield (start, end)
        if end >= n:
            return
        start = max(start + 1, end - overlap_words)
