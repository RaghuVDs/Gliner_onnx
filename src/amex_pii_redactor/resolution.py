"""Overlap/conflict resolution across findings — O(n log n) sort + sweep.

Dominance order encodes the Amex risk hierarchy: when spans overlap, the
higher-risk SDE (P1 < P2 < P3) wins; ties break to the longer span, then the
higher score, then the more deterministic source.
"""
from __future__ import annotations

from bisect import bisect_left, insort

from .catalog.registry import SDE_REGISTRY
from .result import DetectionSource, Finding

_SOURCE_RANK = {
    DetectionSource.PATTERN: 0,
    DetectionSource.PATTERN_CONTEXT: 1,
    DetectionSource.ML: 2,
}


def resolve_overlaps(findings: list[Finding]) -> list[Finding]:
    """Return a start-sorted, non-overlapping subset of ``findings``."""
    if not findings:
        return []

    # collapse exact duplicates (same span + same SDE) to the best-scored one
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
    kept_starts: list[int] = []  # sorted starts of kept intervals
    kept_by_start: dict[int, Finding] = {}

    for f in sorted(best.values(), key=dominance):
        # neighbors that could overlap: the interval starting just before
        # f.end, and any interval whose start < f.end with end > f.start.
        i = bisect_left(kept_starts, f.end)
        overlaps = False
        if i > 0:
            left = kept_by_start[kept_starts[i - 1]]
            if left.end > f.start:
                overlaps = True
        if not overlaps and i < len(kept_starts) and kept_starts[i] < f.end:
            overlaps = True
        if overlaps:
            continue
        insort(kept_starts, f.start)
        kept_by_start[f.start] = f
        kept.append(f)

    kept.sort(key=lambda f: f.start)
    return kept
