"""Concurrency is a performance knob, or calibration must not ship.

`calibrate_saturation` is only safe if the number it produces cannot change an
answer. The argument is structural — every window is scored in its own
`session.run`, and `predict` merges in *window* order rather than completion
order — but every rejected optimization in `docs/performance.md` had a
structural argument too, and all of them changed which spans the primary pass
saw. So it is measured here rather than assumed.

**The trap these tests are built to avoid.** `GlinerOnnxModel._score` skips the
thread pool entirely when a document produces one window, and no labeled corpus
document in this repository exceeds 242 characters. A determinism run over the
raw corpus would compare concurrency 8 against concurrency 8 against
concurrency 8 — and would look exactly like a run that had proved something.
Every rung here uses packed multi-window documents and then **asserts the peak
number of inferences that were actually in flight**, so a rung that quietly
degraded to serial fails instead of passing.

The exhaustive version — all 1 439 labeled documents plus the adversarial
strings, single-document and process-pool paths, four concurrency levels — is
recorded in `docs/performance.md`. What is pinned here is the bounded subset
that can live inside `verify.py`.
"""
from __future__ import annotations

import threading

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

pytestmark = [pytest.mark.model, pytest.mark.slow]

#: 1 is the reference. 2 is the smallest real concurrency. 8 is the shipped
#: default. 16 — this box's calibrated knee — is covered by the exhaustive run
#: in `docs/performance.md` rather than here, because a rung only reaches its
#: nominal concurrency on a document with at least that many windows, and
#: sizing the fixture for 16 would cost more suite time than the extra rung
#: buys once 2 and 8 have both agreed with 1.
LEVELS = (2, 8)

#: Below this the packed corpus is not actually multi-window and every
#: comparison below is vacuous.
MIN_WINDOWS = 50


def _fingerprint(findings):
    """Every field of every finding, in the order `analyze` returned them.

    Not a set and not re-sorted: `analyze` promises a start-sorted, pairwise
    disjoint list, so ordering is part of the answer and a reordering is a
    difference worth failing on.
    """
    return [
        (f.sde_id, f.start, f.end, f.mask, round(f.score, 9), f.source.name,
         f.matched_text)
        for f in findings
    ]


class _WindowWatch:
    """Peak inferences actually in flight, by wrapping the window call itself.

    This is the assertion that stops a benchmark from measuring a path it never
    reached: a rung claiming concurrency 8 whose peak is 1 has run the serial
    branch, and its agreement with the serial baseline says nothing.
    """

    def __init__(self, model) -> None:
        self._lock = threading.Lock()
        self.inflight = 0
        self.peak = 0
        self.windows = 0
        original = model._run_window

        def wrapped(window, words, norm):
            with self._lock:
                self.inflight += 1
                self.windows += 1
                self.peak = max(self.peak, self.inflight)
            try:
                return original(window, words, norm)
            finally:
                with self._lock:
                    self.inflight -= 1

        model._run_window = wrapped


def _analyze_all(texts, concurrency: int):
    """Findings for every text at exactly ``concurrency``, plus what really ran."""
    config = RedactorConfig(cores=concurrency, saturation=concurrency)
    with Redactor(config) as r:
        assert r._budget.ml_concurrency == concurrency, r._budget.describe()
        watch = _WindowWatch(r._ml_model())
        return [_fingerprint(r.analyze(text)) for text in texts], watch


@pytest.fixture(scope="module")
def serial(multiwindow_texts):
    findings, watch = _analyze_all(multiwindow_texts, 1)
    assert watch.windows > MIN_WINDOWS, (
        f"only {watch.windows} windows scored — the corpus is not multi-window, "
        f"so nothing in this module tests concurrency at all"
    )
    return findings


@pytest.mark.parametrize("concurrency", LEVELS)
def test_findings_are_identical_across_concurrency(
    multiwindow_texts, serial, concurrency
):
    """The headline gate. If this fails, calibration is unsafe and the finding
    matters more than the feature."""
    findings, watch = _analyze_all(multiwindow_texts, concurrency)
    assert watch.peak == concurrency, (
        f"rung claims concurrency {concurrency} but never had more than "
        f"{watch.peak} inference(s) in flight — it measured a different "
        f"concurrency than it reports"
    )
    for text, expected, got in zip(multiwindow_texts, serial, findings):
        assert got == expected, f"concurrency {concurrency} changed {text[:80]!r}"


def test_one_packed_document_alone_fills_an_eight_way_pool(multiwindow_texts):
    """Pinned separately so the trap cannot come back quietly: shrink the packed
    documents towards one window each and this fails, where the equality tests
    above would keep passing while comparing serial against serial.

    One document, not the corpus — the assertion is about the shape of a packed
    blob, and a second full pass of the corpus to make it would cost more than
    it proves.
    """
    _, watch = _analyze_all(multiwindow_texts[:1], 8)
    assert watch.peak == 8, (
        f"one packed document only reached {watch.peak}-way concurrency; "
        f"raise conftest._PACK_CHARS"
    )


@pytest.fixture(scope="module")
def sequential_batch(multiwindow_batch):
    """The batch redacted one document at a time, one window at a time."""
    findings, _ = _analyze_all(multiwindow_batch, 1)
    return findings


@pytest.mark.parametrize("saturation", [1, 4])
def test_the_pool_path_agrees_with_the_sequential_one(
    monkeypatch, multiwindow_batch, sequential_batch, saturation
):
    """The second path. Each worker runs its own concurrency inside its own
    process, so "concurrency is a performance knob" has to hold there too.

    `MIN_TOTAL_CHARS` and `MIN_TEXTS_PER_WORKER` are lowered for the duration:
    they are a *cost* heuristic, and leaving them in place would need a 200 KB
    batch to reach the pool at all — which is how a determinism test ends up
    measuring the sequential path and passing.
    """
    from amex_pii_redactor import parallel as parallel_mod

    monkeypatch.setattr(parallel_mod, "MIN_TOTAL_CHARS", 1)
    monkeypatch.setattr(parallel_mod, "MIN_TEXTS_PER_WORKER", 1)

    with Redactor(RedactorConfig(cores=16, saturation=saturation)) as r:
        results = r.redact_batch(multiwindow_batch, workers=2)
        spawned = r._pool is not None and r._pool._executor is not None
    assert spawned, "the batch never reached the pool; this measured nothing"
    assert [_fingerprint(res.findings) for res in results] == sequential_batch


def test_a_calibrated_saturation_changes_no_answer(tmp_path, multiwindow_texts, serial):
    """The feature end to end: a config that took its concurrency from the
    calibration cache must agree with the serial baseline exactly."""
    from amex_pii_redactor.calibration import (
        Calibration,
        calibration_key,
        forget_cached,
        store_calibration,
    )

    config = RedactorConfig(cores=8, saturation="auto", model_cache_dir=str(tmp_path))
    store_calibration(
        config,
        Calibration(
            saturation=4,
            rungs=(),
            key=calibration_key(config),
            detected_cpus=8,
            ceiling=7,
        ),
    )
    try:
        with Redactor(config) as r:
            assert r._budget.ml_concurrency == 4, "the cached value was not used"
            watch = _WindowWatch(r._ml_model())
            findings = [_fingerprint(r.analyze(text)) for text in multiwindow_texts]
        assert watch.peak == 4
        assert findings == serial
    finally:
        forget_cached()
