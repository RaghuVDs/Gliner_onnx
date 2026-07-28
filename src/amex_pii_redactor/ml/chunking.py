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

**Snapping to well-formed text.** A window cut at an arbitrary word hands the
model a fragment at each edge. ``boundaries`` optionally supplies the word
indices that begin a sentence or a paragraph, and ``snap_words`` how far the
chunker may pull a cut *backwards* to land on one. Backwards only: forwards
would overrun the token budget, and pulling a window start earlier only ever
enlarges the overlap, so the containment guarantee above survives snapping by
construction. A strategy that finds no boundary in range leaves the cut exactly
where the unsnapped chunker put it.
"""
from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence

from .splitter import Word

#: Ends a sentence. The splitter emits each of these as its own one-char word.
_TERMINATORS = frozenset(".!?…")

#: May sit between the terminator and the next sentence without breaking it.
_CLOSERS = frozenset("\"')]}»”’")


def boundary_words(
    words: Sequence[Word], text: str, *, paragraphs_only: bool = False
) -> frozenset[int]:
    """Word indices that begin a sentence (or, if asked, only a paragraph).

    A paragraph break is any newline in the gap between two words — which is
    also what the packed-adapter path produces, since ``driver.UNIT_SEP`` is a
    newline and ``driver.GROUP_SEP`` is twenty-five of them.

    A sentence start needs three things, and the last two are what stop it
    firing inside a number or an abbreviation: a terminator word (skipping any
    closing quote or bracket after it), **whitespace** between that terminator
    and the candidate, and an upper-case first character. ``3.14`` has no
    whitespace around its dot and ``U.S. government`` continues in lower case,
    so neither is a boundary.
    """
    out: set[int] = set()
    for i in range(1, len(words)):
        gap = text[words[i - 1].end : words[i].start]
        if "\n" in gap:
            out.add(i)
            continue
        if paragraphs_only or not gap or gap.strip():
            continue
        j = i - 1
        while j >= 0 and words[j].text in _CLOSERS:
            j -= 1
        if j < 0 or words[j].text not in _TERMINATORS:
            continue
        if words[i].text[0].isupper():
            out.add(i)
    return frozenset(out)


def chunk_words(
    token_counts: list[int],
    budget: int,
    overlap_words: int,
    word_budget: int | None = None,
    *,
    boundaries: Collection[int] | None = None,
    snap_words: int = 0,
) -> Iterator[tuple[int, int]]:
    """Yield half-open word-index windows fitting both budgets.

    ``budget`` is the hard token cap; ``word_budget`` is the soft word cap that
    keeps the window on the cheap part of the cost curve. A single word whose
    subtokens exceed the token budget gets its own window (the tokenizer's hard
    truncation is the final guard for that pathological case).

    ``boundaries`` and ``snap_words`` pull each cut back onto a sentence or
    paragraph start when one lies within ``snap_words`` words of it. Both snaps
    have a floor that keeps the window advancing, so a degenerate configuration
    still terminates, and the final window is never snapped — the document's
    last word must stay covered.
    """
    n = len(token_counts)
    if n == 0:
        return
    limit = word_budget if word_budget and word_budget > 0 else n
    marks = frozenset(boundaries) if boundaries and snap_words > 0 else frozenset()

    def snap(ideal: int, floor: int) -> int:
        """Largest boundary in ``(floor, ideal]`` within ``snap_words``."""
        for b in range(ideal, max(floor, ideal - snap_words), -1):
            if b in marks:
                return b
        return ideal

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
        if marks and end < n:
            # floor at start + overlap so the snapped window still advances
            end = snap(end, start + overlap_words)
        yield (start, end)
        if end >= n:
            return
        nxt = max(start + 1, end - overlap_words)
        # backwards only, so the overlap can only grow: containment is safe
        start = snap(nxt, start) if marks else nxt
