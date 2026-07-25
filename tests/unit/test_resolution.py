"""Unit tests for overlap resolution and masking.

Resolution's contract changed in 0.2: a finding that loses an overlap contest
is **trimmed to the characters the winner did not claim and kept**, not
discarded. Discarding it leaked every character outside the overlap. The
governing invariant is now:

    union(output spans) == union(input spans),  output spans pairwise disjoint
"""
from __future__ import annotations

import itertools
import random

import pytest

from amex_pii_redactor.masking import build_redacted
from amex_pii_redactor.resolution import resolve_overlaps, spans_fully_covered
from amex_pii_redactor.result import DetectionSource, Finding

# Risk levels used below: SDE_11 (SSN) = P1, SDE_80 (address) = P2,
# SDE_45 (email) / SDE_82 (phone) = P3.


def f(sde, s, e, score=0.9, src=DetectionSource.PATTERN, mask=None, text=None):
    return Finding(
        sde_id=sde,
        mask=mask or sde,
        start=s,
        end=e,
        score=score,
        source=src,
        matched_text=text if text is not None else "x" * (e - s),
    )


def spans(out):
    return [(x.start, x.end) for x in out]


def assert_contract(inputs, outputs):
    """The two properties every resolve_overlaps result must satisfy."""
    assert spans_fully_covered(inputs, outputs), "resolution unmasked something"
    for a, b in itertools.pairwise(outputs):
        assert a.end <= b.start, f"outputs overlap: {spans(outputs)}"
    assert outputs == sorted(outputs, key=lambda x: x.start), "outputs unsorted"


# ---------------- basics ----------------

def test_empty():
    assert resolve_overlaps([]) == []


def test_non_overlapping_kept_sorted():
    fs = [f("SDE_45", 20, 30), f("SDE_11", 0, 10)]
    out = resolve_overlaps(fs)
    assert spans(out) == [(0, 10), (20, 30)]
    assert_contract(fs, out)


def test_adjacent_spans_both_kept():
    fs = [f("SDE_11", 0, 5), f("SDE_45", 5, 10)]
    out = resolve_overlaps(fs)
    assert len(out) == 2
    assert_contract(fs, out)


def test_exact_duplicates_collapse_to_best_score():
    a = f("SDE_11", 0, 11, score=0.75, src=DetectionSource.PATTERN)
    b = f("SDE_11", 0, 11, score=0.95, src=DetectionSource.PATTERN_CONTEXT)
    out = resolve_overlaps([a, b])
    assert len(out) == 1
    assert out[0].score == 0.95


# ---------------- dominance: who labels the contested characters ----------------

def test_higher_risk_labels_the_overlap_and_loser_keeps_the_rest():
    """P1 wins the contested characters; the P3 finding keeps its own tail."""
    ssn = f("SDE_11", 5, 16, score=0.6)      # P1
    phone = f("SDE_82", 0, 12, score=0.99)   # P3, overlaps 5..12, higher score
    out = resolve_overlaps([phone, ssn])
    assert spans(out) == [(0, 5), (5, 16)]
    assert [x.sde_id for x in out] == ["SDE_82", "SDE_11"]
    assert_contract([phone, ssn], out)


def test_longer_span_wins_at_same_risk():
    a = f("SDE_82", 0, 12, score=0.7)
    b = f("SDE_82", 4, 10, score=0.99)   # fully inside a -> nothing left
    out = resolve_overlaps([a, b])
    assert spans(out) == [(0, 12)]
    assert_contract([a, b], out)


def test_higher_score_wins_same_risk_same_length():
    a = f("SDE_82", 0, 10, score=0.7)
    b = f("SDE_45", 0, 10, score=0.9)
    out = resolve_overlaps([a, b])
    assert len(out) == 1 and out[0].sde_id == "SDE_45"


def test_fully_nested_loser_is_dropped_having_nothing_left():
    outer = f("SDE_80", 0, 30, score=0.8)   # P2
    inner = f("SDE_82", 10, 20, score=0.9)  # P3, entirely covered
    out = resolve_overlaps([inner, outer])
    assert spans(out) == [(0, 30)]
    assert_contract([inner, outer], out)


# ---------------- trimming ----------------

def test_loser_split_into_two_pieces_around_a_winner():
    """A winner in the middle of a loser yields a piece on each side."""
    big = f("SDE_45", 0, 40, score=0.8)     # P3
    mid = f("SDE_11", 15, 25, score=0.5)    # P1, carves out the middle
    out = resolve_overlaps([big, mid])
    assert spans(out) == [(0, 15), (15, 25), (25, 40)]
    assert [x.sde_id for x in out] == ["SDE_45", "SDE_11", "SDE_45"]
    assert_contract([big, mid], out)


def test_trimmed_matched_text_tracks_the_new_span():
    big = f("SDE_45", 0, 10, text="ABCDEFGHIJ")
    mid = f("SDE_11", 3, 6, text="DEF")
    out = resolve_overlaps([big, mid])
    assert [(x.start, x.end, x.matched_text) for x in out] == [
        (0, 3, "ABC"), (3, 6, "DEF"), (6, 10, "GHIJ"),
    ]


def test_trim_preserves_sde_score_and_source():
    big = f("SDE_45", 0, 20, score=0.83, src=DetectionSource.ML)
    mid = f("SDE_11", 5, 8)
    left = resolve_overlaps([big, mid])[0]
    assert left.sde_id == "SDE_45" and left.score == 0.83
    assert left.source is DetectionSource.ML


def test_loser_carved_by_several_winners():
    big = f("SDE_45", 0, 50, score=0.8)
    a = f("SDE_11", 5, 10)
    b = f("SDE_11", 20, 25)
    c = f("SDE_11", 40, 45)
    out = resolve_overlaps([big, a, b, c])
    assert spans(out) == [
        (0, 5), (5, 10), (10, 20), (20, 25), (25, 40), (40, 45), (45, 50),
    ]
    assert_contract([big, a, b, c], out)


def test_unchanged_finding_is_the_same_object():
    """No needless allocation when a finding survives whole."""
    a = f("SDE_11", 0, 10)
    assert resolve_overlaps([a])[0] is a


def test_chain_overlaps_all_characters_survive():
    a = f("SDE_45", 0, 10, score=0.9)
    b = f("SDE_45", 8, 18, score=0.8)
    c = f("SDE_45", 16, 26, score=0.9)
    out = resolve_overlaps([a, b, c])
    assert spans(out) == [(0, 10), (10, 16), (16, 26)]
    assert_contract([a, b, c], out)


# ---------------- the regression this fix exists for ----------------

def test_p1_winner_does_not_swallow_a_p2_neighbour():
    """The shape that leaked: a P2 span overlapping a P1 span by a few chars.

    Pre-0.2 the whole SDE_80 span was dropped, emitting 41 unredacted chars.
    """
    ssn = f("SDE_11", 13, 24)
    addr = f("SDE_80", 20, 65)
    out = resolve_overlaps([ssn, addr])
    assert_contract([ssn, addr], out)
    assert max(x.end for x in out) == 65, "the address tail must still be masked"


# ---------------- property: the contract holds for arbitrary input ----------------

@pytest.mark.parametrize("seed", range(40))
def test_property_contract_holds_on_random_findings(seed):
    rng = random.Random(seed)
    sdes = ["SDE_11", "SDE_80", "SDE_45", "SDE_82", "SDE_01"]
    fs = []
    for _ in range(rng.randint(1, 25)):
        s = rng.randint(0, 90)
        fs.append(
            f(rng.choice(sdes), s, s + rng.randint(1, 20),
              score=round(rng.uniform(0.5, 1.0), 3))
        )
    out = resolve_overlaps(fs)
    assert_contract(fs, out)


@pytest.mark.parametrize("seed", range(10))
def test_property_dense_identical_spans(seed):
    """Many findings on the same characters must still tile them exactly once."""
    rng = random.Random(seed)
    fs = [f(rng.choice(["SDE_11", "SDE_45"]), 10, 20) for _ in range(30)]
    out = resolve_overlaps(fs)
    assert_contract(fs, out)
    assert spans(out) == [(10, 20)]


def test_many_findings_scale():
    fs = [f("SDE_45", i * 10, i * 10 + 5) for i in range(5000)]
    out = resolve_overlaps(fs)
    assert len(out) == 5000


# ---------------- spans_fully_covered itself ----------------

def test_spans_fully_covered_detects_an_unmasked_gap():
    inputs = [f("SDE_45", 0, 10)]
    assert not spans_fully_covered(inputs, [f("SDE_45", 0, 9)])
    assert not spans_fully_covered(inputs, [])
    assert spans_fully_covered(inputs, [f("SDE_45", 0, 10)])


def test_spans_fully_covered_across_merged_neighbours():
    inputs = [f("SDE_45", 0, 10)]
    outputs = [f("SDE_45", 0, 4), f("SDE_11", 4, 10)]
    assert spans_fully_covered(inputs, outputs)


# ---------------- masking ----------------

def test_build_redacted_basic():
    t = "ssn 123-45-6789 ok"
    assert build_redacted(t, [f("SDE_11", 4, 15, mask="SSN")], "<{mask}>") == "ssn <SSN> ok"


def test_build_redacted_multiple_and_template():
    t = "a@b.co and 123-45-6789"
    fs = [f("SDE_45", 0, 6, mask="EMAIL_ADDRESS"), f("SDE_11", 11, 22, mask="SSN")]
    assert build_redacted(t, fs, "[{mask}]") == "[EMAIL_ADDRESS] and [SSN]"


def test_build_redacted_span_at_edges():
    assert build_redacted("123-45-6789", [f("SDE_11", 0, 11, mask="SSN")], "<{mask}>") == "<SSN>"


def test_build_redacted_empty_findings():
    assert build_redacted("abc", [], "<{mask}>") == "abc"


def test_build_redacted_rejects_overlap():
    fs = [f("SDE_11", 0, 5, mask="SSN"), f("SDE_45", 3, 8, mask="EMAIL_ADDRESS")]
    with pytest.raises(ValueError):
        build_redacted("abcdefghij", fs, "<{mask}>")
