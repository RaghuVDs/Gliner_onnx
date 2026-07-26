"""Overlap/conflict resolution across findings.

Dominance order encodes the Amex risk hierarchy: when spans overlap, the
higher-risk SDE (P1 < P2 < P3) wins the contested characters; ties break to the
longer span, then the higher score, then the more deterministic source.

**Resolution may relabel, but it must never unmask.** A finding that loses a
contest is *trimmed* to the characters the winner did not claim and kept — not
discarded. Discarding it (the pre-0.2 behaviour) leaked every character outside
the overlap:

    in : Verified SSN 123-45-6789 and mailing 1600 Market Street Suite 300
    out: Verified SSN <SSN> and mailing 1600 Market Street Suite 300

because the address pattern anchored on the SSN's trailing digits, overlapped it
by four characters, lost the P1-vs-P2 contest, and took its other 41 characters
with it. The invariant that makes that impossible is asserted by
``spans_fully_covered`` and enforced by :func:`resolve_overlaps`:

    union(output spans) == union(input spans),  output spans pairwise disjoint

A trimmed finding keeps its SDE, score and source; only its span and
``matched_text`` shrink. The label may become approximate (the tail of an SSN is
still masked, though it is no longer a whole SSN) — that is the correct trade:
redaction completeness over label precision.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence

from .catalog.registry import SDE_REGISTRY
from .result import DetectionSource, Finding

_SOURCE_RANK = {
    DetectionSource.PATTERN: 0,
    DetectionSource.PATTERN_CONTEXT: 1,
    DetectionSource.ML: 2,
    # Weakest tie-break, deliberately. A propagated span is evidence about the
    # *value*, carried from somewhere else in the document; a detector that
    # fired on this occurrence knows something about this occurrence. When both
    # claim the same span at the same score, the direct hit should own the
    # label -- and every source must appear here, because a missing one is a
    # KeyError at resolution rather than a wrong answer.
    DetectionSource.PROPAGATED: 3,
}


def _uncovered(
    start: int, end: int, starts: Sequence[int], ends: Sequence[int]
) -> list[tuple[int, int]]:
    """Sub-spans of ``[start, end)`` not covered by the kept intervals.

    ``starts``/``ends`` describe pairwise-disjoint intervals sorted ascending,
    so ``ends`` is sorted too and the first interval that can touch ``start`` is
    found by bisecting it. Cost is O(log n + k) for k overlapping intervals.
    """
    gaps: list[tuple[int, int]] = []
    i = bisect_right(ends, start)  # first kept interval ending after `start`
    cursor = start
    n = len(starts)
    while i < n and starts[i] < end:
        if starts[i] > cursor:
            gaps.append((cursor, starts[i]))
        cursor = max(cursor, ends[i])
        if cursor >= end:
            return gaps
        i += 1
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def _trim(f: Finding, start: int, end: int) -> Finding:
    """``f`` narrowed to ``[start, end)``; identical when nothing is cut."""
    if start == f.start and end == f.end:
        return f
    # matched_text == original[f.start:f.end], so the relative slice is exact
    # and no reference to the source document is needed here.
    return Finding(
        sde_id=f.sde_id,
        mask=f.mask,
        start=start,
        end=end,
        score=f.score,
        source=f.source,
        matched_text=f.matched_text[start - f.start : end - f.start],
    )


def resolve_overlaps(findings: list[Finding]) -> list[Finding]:
    """Return start-sorted, pairwise-disjoint findings covering the same span set.

    Every character claimed by any input finding is claimed by exactly one
    output finding — the highest-dominance one that reached it.
    """
    if not findings:
        return []

    # Collapse exact duplicates (same span + same SDE) to the best-scored one.
    best: dict[tuple[int, int, str], Finding] = {}
    for f in findings:
        key = (f.start, f.end, f.sde_id)
        cur = best.get(key)
        if cur is None or (f.score, -_SOURCE_RANK[f.source]) > (
            cur.score,
            -_SOURCE_RANK[cur.source],
        ):
            best[key] = f

    def dominance(f: Finding) -> tuple[int, int, float, int]:
        risk = SDE_REGISTRY[f.sde_id].risk if f.sde_id in SDE_REGISTRY else 3
        return (int(risk), -(f.end - f.start), -f.score, _SOURCE_RANK[f.source])

    kept: list[Finding] = []
    starts: list[int] = []  # kept interval starts, ascending, disjoint
    ends: list[int] = []  # parallel ends, therefore also ascending

    # Dominance is computed once. A trimmed remainder is placed using its
    # original priority rather than being re-queued at its new (shorter)
    # length: full coverage is guaranteed either way, and re-queueing would
    # only reshuffle which lower-priority finding labels a contested tail.
    for f in sorted(best.values(), key=dominance):
        for a, b in _uncovered(f.start, f.end, starts, ends):
            i = bisect_left(starts, a)
            starts.insert(i, a)
            ends.insert(i, b)
            kept.append(_trim(f, a, b))

    kept.sort(key=lambda f: f.start)
    return kept


def spans_fully_covered(
    inputs: Iterable[Finding], outputs: Iterable[Finding]
) -> bool:
    """Whether ``outputs`` mask every character ``inputs`` claimed.

    The safety property of :func:`resolve_overlaps`, exposed so callers and
    tests can assert it directly. False means resolution unmasked something.
    """
    covered: list[tuple[int, int]] = sorted((f.start, f.end) for f in outputs)
    merged: list[tuple[int, int]] = []
    for s, e in covered:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    m_starts = [s for s, _ in merged]
    for f in inputs:
        i = bisect_right(m_starts, f.start) - 1
        if i < 0 or merged[i][1] < f.end:
            return False
    return True
