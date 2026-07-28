"""Batch API and process-pool tests."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor import parallel as parallel_mod
from amex_pii_redactor.cores import CoreBudget
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.parallel import MIN_TOTAL_CHARS, run_batch


def _doc(i: int, pad: int = 0) -> str:
    return (
        f"Record {i}: ssn 123-45-6789, email user{i}@example.com, "
        f"phone 555-867-5309. " + "log filler text " * pad
    )


def test_small_batch_never_spawns_pool():
    with Redactor(RedactorConfig.pattern_only(cores=2)) as r:
        out = r.redact_batch([_doc(i) for i in range(3)])
        assert len(out) == 3
        assert r._pool is None
        for res in out:
            assert "<SSN>" in res.redacted_text
            assert "<EMAIL_ADDRESS>" in res.redacted_text


def test_workers_one_stays_sequential():
    with Redactor(RedactorConfig.pattern_only(cores=1)) as r:
        texts = [_doc(i, pad=1500) for i in range(10)]
        assert sum(map(len, texts)) > MIN_TOTAL_CHARS
        out = r.redact_batch(texts)
        assert len(out) == 10
        assert r._pool is None


@pytest.mark.slow
def test_pool_batch_correctness():
    """Above breakeven: results must be identical to sequential processing."""
    cfg = RedactorConfig.pattern_only(cores=2)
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
    cfg = RedactorConfig.pattern_only(cores=2)
    texts = [_doc(i, pad=1200) for i in range(12)]
    with Redactor(cfg) as r:
        r.redact_batch(texts)
        pool_a = r._pool
        r.redact_batch(texts)
        assert r._pool is pool_a


def test_run_batch_empty():
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert run_batch(r, [], 2) == []


def test_results_order_preserved():
    with Redactor(RedactorConfig.pattern_only()) as r:
        texts = [f"email a{i}@b.io" for i in range(8)]
        out = r.redact_batch(texts)
        assert len(out) == 8
        for i, res in enumerate(out):
            assert res.findings[0].matched_text == f"a{i}@b.io"


# --------------------------------------------------- the saturation allowance
# `for_pool_worker()` divides the concurrent-inference allowance because the
# memory ceiling belongs to the machine, not to one process. Until this suite
# existed, that division lived entirely in the parent's arithmetic: the child
# config carried `cores` but not `saturation`, so it re-resolved back to
# DEFAULT_SATURATION and ran the full 8 windows. `tree_concurrency` reported
# the intended number regardless, which is why `test_cores.py` could not see
# it — those tests assert the property, and these assert what `_init_worker`
# actually builds.


@pytest.fixture
def worker_probe(monkeypatch):
    """Run `_init_worker` in-process and hand back the Redactor it built.

    `_init_worker` mutates `os.environ` and a module global, so both are
    restored. No ONNX session is created: `Redactor` resolves its budget in
    `__init__` and loads the model lazily on the first `predict`.
    """
    import os

    def build(config: RedactorConfig, cpus: int):
        monkeypatch.setattr("amex_pii_redactor.cores.detect_cpus", lambda: cpus)
        monkeypatch.setattr(os, "environ", dict(os.environ))
        monkeypatch.setattr(parallel_mod, "_WORKER", None)
        parallel_mod._init_worker(config)
        return parallel_mod._WORKER

    return build


@pytest.mark.parametrize(
    ("cpus", "cores"),
    [(24, 23), (64, 24), (128, 64), (64, 48)],
)
def test_worker_never_oversubscribes_the_machine_bus(worker_probe, cpus, cores):
    """N workers each at full concurrency would put N x 8 inferences on one
    bus. The allowance has to survive the trip into the child."""
    config = RedactorConfig(cores=cores)
    parent = CoreBudget.resolve(cores, cpus=cpus)
    child = worker_probe(config, cpus)
    in_flight = parent.pool_workers * child.core_budget.ml_concurrency
    assert in_flight <= parent.saturation, (
        f"{parent.pool_workers} workers x {child.core_budget.ml_concurrency} "
        f"windows = {in_flight} concurrent inferences against a saturation "
        f"point of {parent.saturation}"
    )
    assert in_flight == parent.tree_concurrency, (
        "tree_concurrency must report what the pool actually runs"
    )


def test_worker_carries_the_divided_allowance_in_its_config(worker_probe):
    """Not just the resolved budget — the config too, so a worker that rebuilds
    a Redactor (or is pickled onward) keeps the same ceiling."""
    child = worker_probe(RedactorConfig(cores=23), 24)
    parent = CoreBudget.resolve(23, cpus=24)
    assert child.config.saturation == parent.for_pool_worker().saturation == 4
    assert child.config.cores == parent.for_pool_worker().total


def test_worker_of_an_auto_config_gets_a_number_not_the_sentinel(
    worker_probe, tmp_path
):
    """`saturation="auto"` must be resolved in the parent. Re-resolving it in
    the child would re-read the cache in every spawned process and could, on a
    shared mount, disagree with the parent that sized the pool."""
    from amex_pii_redactor.calibration import (
        Calibration,
        calibration_key,
        forget_cached,
        store_calibration,
    )

    config = RedactorConfig(cores=23, saturation="auto", model_cache_dir=str(tmp_path))
    store_calibration(
        config,
        Calibration(
            saturation=4, rungs=(), key=calibration_key(config),
            detected_cpus=24, ceiling=23,
        ),
    )
    try:
        child = worker_probe(config, 24)
        assert isinstance(child.config.saturation, int)
        assert child.config.saturation >= 1
    finally:
        forget_cached()


def test_pattern_only_workers_are_unaffected(worker_probe):
    """No inference, no memory ceiling: the pattern path spends every core on a
    whole document and the allowance is irrelevant to it."""
    child = worker_probe(RedactorConfig.pattern_only(cores=8), 24)
    budget = child.core_budget
    assert budget.ml is False
    assert budget.ml_concurrency == 1 and budget.pool_workers == 1
