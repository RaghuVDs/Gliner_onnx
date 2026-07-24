"""Batch API and process-pool tests."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.parallel import MIN_TOTAL_CHARS, run_batch


def _doc(i: int, pad: int = 0) -> str:
    return (
        f"Record {i}: ssn 123-45-6789, email user{i}@example.com, "
        f"phone 555-867-5309. " + "log filler text " * pad
    )


def test_small_batch_never_spawns_pool():
    with Redactor(RedactorConfig(enable_ml=False, workers=2)) as r:
        out = r.redact_batch([_doc(i) for i in range(3)])
        assert len(out) == 3
        assert r._pool is None
        for res in out:
            assert "<SSN>" in res.redacted_text
            assert "<EMAIL_ADDRESS>" in res.redacted_text


def test_workers_one_stays_sequential():
    with Redactor(RedactorConfig(enable_ml=False, workers=1)) as r:
        texts = [_doc(i, pad=1500) for i in range(10)]
        assert sum(map(len, texts)) > MIN_TOTAL_CHARS
        out = r.redact_batch(texts)
        assert len(out) == 10
        assert r._pool is None


@pytest.mark.slow
def test_pool_batch_correctness():
    """Above breakeven: results must be identical to sequential processing."""
    cfg = RedactorConfig(enable_ml=False, workers=2)
    texts = [_doc(i, pad=1200) for i in range(12)]
    assert sum(map(len, texts)) > MIN_TOTAL_CHARS
    with Redactor(cfg) as r:
        sequential = [r.redact(t) for t in texts]
        pooled = r.redact_batch(texts)
        assert r._pool is not None
        assert [p.redacted_text for p in pooled] == [s.redacted_text for s in sequential]
        assert [p.findings for p in pooled] == [s.findings for s in sequential]


@pytest.mark.slow
def test_pool_reused_across_calls():
    cfg = RedactorConfig(enable_ml=False, workers=2)
    texts = [_doc(i, pad=1200) for i in range(12)]
    with Redactor(cfg) as r:
        r.redact_batch(texts)
        pool_a = r._pool
        r.redact_batch(texts)
        assert r._pool is pool_a


def test_run_batch_empty():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        assert run_batch(r, [], 2) == []


def test_results_order_preserved():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        texts = [f"email a{i}@b.io" for i in range(8)]
        out = r.redact_batch(texts)
        assert len(out) == 8
        for i, res in enumerate(out):
            assert res.findings[0].matched_text == f"a{i}@b.io"
