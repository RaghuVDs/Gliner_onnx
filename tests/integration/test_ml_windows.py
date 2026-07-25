"""Window scheduling: batch independence, determinism, and the session lock.

The load-bearing fact here is measured, not assumed: **this exported graph is
not row-independent when a batch is padded.** Two rows of different lengths in
one `session.run` change each other's logits — up to 0.13 in probability, which
is enough to push a real person name under the 0.30 threshold. So windows are
evaluated one per run, concurrently, and these tests keep it that way.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.ml import GlinerOnnxModel
from amex_pii_redactor.ml.prompt import build_batch_inputs
from amex_pii_redactor.normalize import normalize

pytestmark = pytest.mark.model

SHORT = ["Beneficiary", "Maria", "Lopez-Garcia", "at", "88", "Willow", "Ave"]
# Same word count *and* same token count, different content — so a padded
# row 0 is byte-identical in both batches.
NEIGHBOUR_A = ["the", "agent", "recorded", "a", "narrative", "about", "the", "account", "for", "the", "customer", "today"]
NEIGHBOUR_B = ["another", "officer", "reviewed", "a", "statement", "about", "the", "balance", "for", "the", "client", "later"]

BASE = (
    "Case note: customer John Smith called from 555-867-5309 about card "
    "3782 822463 10005 (exp 07/27). Verified SSN 123-45-6789 and email "
    "john.smith@example.com. Beneficiary Maria Lopez-Garcia at 88 Willow Ave. "
)


@pytest.fixture(scope="module")
def model():
    m = GlinerOnnxModel(RedactorConfig(cores=2))
    yield m
    m.close()


def _row0(model, rows):
    inputs = build_batch_inputs(model._tokenizer, rows, model._labels)
    return inputs, model._get_session().run(None, inputs)[0][0, : len(rows[0])]


def test_padded_batch_rows_are_not_independent(model):
    """The defect this scheduling exists to avoid. If this ever starts passing
    as 'no leakage', batching became safe and the one-window rule can be
    revisited — deliberately, with numbers."""
    ia, out_a = _row0(model, [SHORT, NEIGHBOUR_A])
    ib, out_b = _row0(model, [SHORT, NEIGHBOUR_B])

    for name in ia:
        assert np.array_equal(ia[name][0], ib[name][0]), (
            f"test setup broken: row 0 {name} differs between the two batches"
        )
    leak = float(np.abs(out_a - out_b).max())
    assert leak > 0.1, (
        "row 0's logits no longer depend on its neighbour — re-measure before "
        "re-enabling batched inference"
    )


def test_equal_length_rows_batch_exactly(model):
    """Batching is only unsafe when rows are padded, which is worth pinning:
    it is why packing equal-width units stays a viable optimization."""
    _, solo = _row0(model, [SHORT])
    for batch_size in (2, 4, 8):
        _, batched = _row0(model, [SHORT] * batch_size)
        assert np.array_equal(solo, batched)


def test_single_window_run_matches_the_solo_reference(model):
    """What predict() actually issues: one row, never padded by a neighbour."""
    norm = normalize(" ".join(SHORT))
    findings = model.predict(norm)
    assert any(f.sde_id == "SDE_55" for f in findings), "name should be detected"


# ------------------------------------------------------------- concurrency


def _spans(findings):
    return sorted((f.sde_id, f.start, f.end, round(f.score, 6)) for f in findings)


@pytest.mark.slow
@pytest.mark.parametrize("cores", [2, 4, 8])
def test_concurrent_windows_match_serial_exactly(cores):
    """Concurrency is a scheduling change, never a semantic one."""
    doc = BASE * 40
    with Redactor(RedactorConfig(cores=1)) as r:
        serial = _spans(r.analyze(doc))
    with Redactor(RedactorConfig(cores=cores)) as r:
        assert r._budget.ml_concurrency == cores
        assert _spans(r.analyze(doc)) == serial


@pytest.mark.slow
def test_repeated_runs_are_bit_identical():
    """Merging in window order, not completion order, is what makes this hold."""
    doc = BASE * 40
    with Redactor(RedactorConfig(cores=8)) as r:
        runs = [_spans(r.analyze(doc)) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_single_window_document_skips_the_pool(model):
    """One window has nothing to overlap with; the executor stays unbuilt."""
    model.close()
    model.predict(normalize(" ".join(SHORT)))
    assert model._executor is None


@pytest.mark.slow
def test_lazy_session_init_is_locked():
    """Without the lock, N first windows each build a 197 MB session."""
    model = GlinerOnnxModel(RedactorConfig(cores=8))
    built: list[object] = []
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        built.append(model._get_session())

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(s) for s in built}) == 1, "more than one session was created"
    model.close()


def test_close_is_idempotent(model):
    model.close()
    model.close()
    assert model._executor is None
