"""Unit tests for the scorer itself.

A benchmark harness that miscounts is worse than no harness: it produces a
number that looks like evidence. These pin the two pieces of arithmetic the
report leans on — the Wilson interval and the greedy gold/prediction matcher —
against hand-computed values and against inputs designed to break them.
"""
from __future__ import annotations

import json

import pytest

from .f1_harness import (
    Tally,
    gold_counts,
    overlap_ok,
    score_predictions,
    uncovered_sdes,
    wilson,
)

# ------------------------------------------------------------- Wilson


@pytest.mark.parametrize(
    ("k", "n", "lo", "hi"),
    [
        (1, 1, 0.2065, 1.0000),      # the case a normal interval reports as [1, 1]
        (0, 1, 0.0000, 0.7935),
        (50, 100, 0.4038, 0.5962),
        (19, 20, 0.7639, 0.9911),    # the old ML gate's entire sample
        (0, 100, 0.0000, 0.0370),
    ],
)
def test_wilson_matches_published_values(k, n, lo, hi):
    got_lo, got_hi = wilson(k, n)
    assert got_lo == pytest.approx(lo, abs=5e-4)
    assert got_hi == pytest.approx(hi, abs=5e-4)


def test_wilson_with_no_trials_is_uninformative():
    """An SDE with zero gold entities has no measured recall.

    Returning (0, 1) rather than dividing by zero is what lets the report print
    a row for an SDE nothing was ever observed for without implying 1.000.
    """
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_never_leaves_the_unit_interval():
    for n in (1, 2, 3, 5, 8, 13, 40, 500):
        for k in range(n + 1):
            lo, hi = wilson(k, n)
            assert 0.0 <= lo <= hi <= 1.0


def test_wilson_saturated_endpoints_are_exact():
    """Not cosmetic: without pinning, k == n prints [0.98, 1.00] from a value
    of 0.9999999999999998, and the interval fails to contain its own estimate."""
    assert wilson(7, 7)[1] == 1.0
    assert wilson(0, 7)[0] == 0.0


def test_wilson_contains_the_point_estimate():
    for n in (1, 4, 17, 250):
        for k in range(n + 1):
            lo, hi = wilson(k, n)
            assert lo <= k / n <= hi


def test_wilson_narrows_as_the_sample_grows():
    """The property the whole change exists for: 19/20 and 950/1000 are the
    same point estimate and must not read as the same evidence."""
    widths = [wilson(int(0.95 * n), n) for n in (20, 200, 2000)]
    spans = [hi - lo for lo, hi in widths]
    assert spans[0] > spans[1] > spans[2]


# ------------------------------------------------------------- Tally


def test_empty_tally_reports_vacuous_ones():
    """Documented, not accidental: 1.000 off nothing is why coverage is checked
    separately from F1."""
    t = Tally()
    assert (t.precision, t.recall) == (1.0, 1.0)
    assert t.gold == 0 and t.predicted == 0
    assert t.recall_ci() == (0.0, 1.0)


def test_tally_f1_is_zero_when_nothing_matches():
    t = Tally(tp=0, fp=3, fn=4)
    assert t.f1 == 0.0


# ------------------------------------------------------------- matching


def _doc(*spans):
    return {"text": "x" * 200, "entities": [
        {"sde_id": s, "start": a, "end": b} for s, a, b in spans
    ]}


def test_exact_mode_rejects_a_one_character_span_error():
    docs = [_doc(("SDE_11", 10, 21))]
    preds = [[("SDE_11", 10, 22)]]
    t = score_predictions(docs, preds, "exact")["SDE_11"]
    assert (t.tp, t.fp, t.fn) == (0, 1, 1)


def test_overlap_mode_accepts_the_same_span_error():
    docs = [_doc(("SDE_11", 10, 21))]
    preds = [[("SDE_11", 10, 22)]]
    t = score_predictions(docs, preds, "overlap")["SDE_11"]
    assert (t.tp, t.fp, t.fn) == (1, 0, 0)


def test_overlap_threshold_is_half():
    assert overlap_ok((0, 10), (0, 5)) is True       # iou 0.5
    assert overlap_ok((0, 10), (0, 4)) is False      # iou 0.4
    assert overlap_ok((0, 10), (10, 20)) is False    # touching, not overlapping


def test_a_prediction_with_the_wrong_sde_is_a_false_positive_for_that_sde():
    """The cross-label case: an address found where an SSN was labelled must
    not quietly cancel out."""
    docs = [_doc(("SDE_11", 10, 21))]
    preds = [[("SDE_80", 10, 21)]]
    tallies = score_predictions(docs, preds, "exact")
    assert tallies["SDE_11"].fn == 1
    assert tallies["SDE_80"].fp == 1


def test_each_prediction_matches_at_most_one_gold_span():
    """Two identical gold spans and one prediction: one tp, one fn — never two
    tps from a single finding."""
    docs = [_doc(("SDE_11", 10, 21), ("SDE_11", 10, 21))]
    preds = [[("SDE_11", 10, 21)]]
    t = score_predictions(docs, preds, "exact")["SDE_11"]
    assert (t.tp, t.fp, t.fn) == (1, 0, 1)


def test_repeated_identical_values_are_scored_per_instance():
    """The multi-window corpus repeats one value at many positions; per-instance
    recall is the whole point of doing so."""
    docs = [_doc(*[("SDE_55", i * 20, i * 20 + 10) for i in range(5)])]
    preds = [[("SDE_55", 0, 10), ("SDE_55", 40, 50)]]
    t = score_predictions(docs, preds, "exact")["SDE_55"]
    assert (t.tp, t.fp, t.fn) == (2, 0, 3)


def test_a_document_with_no_gold_and_no_prediction_tallies_nothing():
    assert score_predictions([_doc()], [[]], "exact") == {}


def test_a_negative_document_only_ever_produces_false_positives():
    tallies = score_predictions([_doc()], [[("SDE_84", 3, 12)]], "exact")
    assert (tallies["SDE_84"].tp, tallies["SDE_84"].fp) == (0, 1)


# ------------------------------------------------------------- coverage


def test_gold_counts_cover_every_detectable_sde():
    """The gate this task exists to install, exercised through its own helper."""
    assert uncovered_sdes() == []


def test_gold_counts_restricted_to_one_corpus_finds_gaps():
    """Sanity: the helper really is reading the files, not returning a constant."""
    counts = gold_counts(["corpus_ml.jsonl"])
    assert set(counts) == {"SDE_55", "SDE_80"}
    assert uncovered_sdes(counts)


def test_uncovered_sdes_ignores_non_detectable_ids():
    from amex_pii_redactor.catalog import SDE_REGISTRY

    counts = {s: 1 for s in SDE_REGISTRY}
    assert uncovered_sdes(counts) == []


@pytest.mark.slow
def test_json_payload_is_stable_across_runs(tmp_path):
    """No timestamps: two identical runs must diff clean, or CI cannot use it."""
    import subprocess
    import sys
    from pathlib import Path

    outs = []
    for i in range(2):
        path = tmp_path / f"run{i}.json"
        subprocess.run(
            [sys.executable, "-m", "benchmarks.f1_harness", "--json", str(path)],
            cwd=str(Path(__file__).resolve().parents[1]),
            check=True,
            capture_output=True,
        )
        outs.append(json.loads(path.read_text(encoding="utf-8")))
    assert outs[0] == outs[1]
    assert outs[0]["coverage"]["zero_gold"] == []
