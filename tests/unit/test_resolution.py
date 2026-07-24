"""Unit tests for overlap resolution and masking."""
from __future__ import annotations

import pytest

from amex_pii_redactor.masking import build_redacted
from amex_pii_redactor.resolution import resolve_overlaps
from amex_pii_redactor.result import DetectionSource, Finding


def f(sde, s, e, score=0.9, src=DetectionSource.PATTERN, mask=None):
    return Finding(
        sde_id=sde,
        mask=mask or sde,
        start=s,
        end=e,
        score=score,
        source=src,
        matched_text="x" * (e - s),
    )


def test_empty():
    assert resolve_overlaps([]) == []


def test_non_overlapping_kept_sorted():
    fs = [f("SDE_45", 20, 30), f("SDE_11", 0, 10)]
    out = resolve_overlaps(fs)
    assert [(x.start, x.end) for x in out] == [(0, 10), (20, 30)]


def test_risk_hierarchy_wins_on_overlap():
    ssn = f("SDE_11", 5, 16, score=0.6)     # P1
    phone = f("SDE_82", 0, 12, score=0.99)  # P3, higher score, overlaps
    out = resolve_overlaps([phone, ssn])
    assert [x.sde_id for x in out] == ["SDE_11"]


def test_longer_span_wins_at_same_risk():
    a = f("SDE_82", 0, 12, score=0.7)
    b = f("SDE_82", 4, 10, score=0.99)
    out = resolve_overlaps([a, b])
    assert [(x.start, x.end) for x in out] == [(0, 12)]


def test_higher_score_wins_same_risk_same_length():
    a = f("SDE_82", 0, 10, score=0.7)
    b = f("SDE_45", 0, 10, score=0.9)  # also P3, same length
    out = resolve_overlaps([a, b])
    assert out[0].sde_id == "SDE_45"


def test_exact_duplicates_collapse():
    a = f("SDE_11", 0, 11, score=0.75, src=DetectionSource.PATTERN)
    b = f("SDE_11", 0, 11, score=0.95, src=DetectionSource.PATTERN_CONTEXT)
    out = resolve_overlaps([a, b])
    assert len(out) == 1
    assert out[0].score == 0.95


def test_adjacent_spans_both_kept():
    out = resolve_overlaps([f("SDE_11", 0, 5), f("SDE_45", 5, 10)])
    assert len(out) == 2


def test_nested_span_dropped():
    outer = f("SDE_80", 0, 30, score=0.8)   # P2 street address
    inner = f("SDE_82", 10, 20, score=0.9)  # P3 inside it
    out = resolve_overlaps([inner, outer])
    assert [x.sde_id for x in out] == ["SDE_80"]


def test_chain_overlaps_resolved_greedily():
    # a overlaps b, b overlaps c, a and c disjoint -> keep a and c (same rank)
    a = f("SDE_45", 0, 10, score=0.9)
    b = f("SDE_45", 8, 18, score=0.8)
    c = f("SDE_45", 16, 26, score=0.9)
    out = resolve_overlaps([a, b, c])
    assert [(x.start, x.end) for x in out] == [(0, 10), (16, 26)]


def test_many_findings_scale():
    fs = [f("SDE_45", i * 10, i * 10 + 5) for i in range(5000)]
    out = resolve_overlaps(fs)
    assert len(out) == 5000


# ---------------- masking ----------------

def test_build_redacted_basic():
    t = "ssn 123-45-6789 ok"
    fs = [f("SDE_11", 4, 15, mask="SSN")]
    assert build_redacted(t, fs, "<{mask}>") == "ssn <SSN> ok"


def test_build_redacted_multiple_and_template():
    t = "a@b.co and 123-45-6789"
    fs = [f("SDE_45", 0, 6, mask="EMAIL_ADDRESS"), f("SDE_11", 11, 22, mask="SSN")]
    assert build_redacted(t, fs, "[{mask}]") == "[EMAIL_ADDRESS] and [SSN]"


def test_build_redacted_span_at_edges():
    t = "123-45-6789"
    fs = [f("SDE_11", 0, 11, mask="SSN")]
    assert build_redacted(t, fs, "<{mask}>") == "<SSN>"


def test_build_redacted_empty_findings():
    assert build_redacted("abc", [], "<{mask}>") == "abc"


def test_build_redacted_rejects_overlap():
    fs = [f("SDE_11", 0, 5, mask="SSN"), f("SDE_45", 3, 8, mask="EMAIL_ADDRESS")]
    with pytest.raises(ValueError):
        build_redacted("abcdefghij", fs, "<{mask}>")
