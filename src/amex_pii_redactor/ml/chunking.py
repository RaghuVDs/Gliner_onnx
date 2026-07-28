"""Sliding-window chunking for the encoder.

Windows overlap by at least twice the model's max span width (12 words), so
every span the model is capable of emitting lies fully inside at least one
window; cross-window duplicates are removed after decoding.

**Two limits, not one.** The 512-token encoder cap is a hard constraint, but it
is not the one that should usually bind. Cost is superlinear in window size —
measured on this model, per-word inference cost is flat from 60 to 160 words
and then climbs steeply:

    words  100   140   180   220   260   300   340   380
    us/word 1083 1237  1192  1201  1221  1528  1771  1834

Charging the chunk overlap to the words a window actually advances, the cheapest
window is 180-260 words at ~1350 us per advanced word, against ~1960 at 380 —
**1.45x**. A pure token budget cannot express that, because words-per-token
varies hugely by content: 464 tokens is ~380 words of prose but far fewer of
GUID-heavy column data, so the same setting lands on opposite ends of that curve
depending on the input.

So the window is bounded by words *and* tokens, whichever binds first.
"""
from __future__ import annotations

from collections.abc import Iterator


def chunk_words(
    token_counts: list[int],
    budget: int,
    overlap_words: int,
    word_budget: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield half-open word-index windows fitting both budgets.

    ``budget`` is the hard token cap; ``word_budget`` is the soft word cap that
    keeps the window on the cheap part of the cost curve. A single word whose
    subtokens exceed the token budget gets its own window (the tokenizer's hard
    truncation is the final guard for that pathological case).
    """
    n = len(token_counts)
    if n == 0:
        return
    limit = word_budget if word_budget and word_budget > 0 else n
    start = 0
    while start < n:
        total = 0
        end = start
        while (
            end < n
            and end - start < limit
            and (total + token_counts[end] <= budget or end == start)
        ):
            total += token_counts[end]
            end += 1
        yield (start, end)
        if end >= n:
            return
        start = max(start + 1, end - overlap_words)
