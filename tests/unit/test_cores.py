"""Unit tests for the core budget.

The budget is the only thing standing between a `cores=2` config and 24 ONNX
threads on a 2-core container, so every guard here is load-bearing.
"""
from __future__ import annotations

import dataclasses
import pickle
import warnings

import pytest

from amex_pii_redactor import ConfigError
from amex_pii_redactor.cores import (
    DEFAULT_CORES,
    DEFAULT_SATURATION,
    RESERVED_CORES,
    CoreBudget,
    CoreBudgetClamped,
    detect_cpus,
)


def budget(requested=None, *, cpus=32, **kw):
    """Resolve without emitting clamp warnings into the test log."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoreBudgetClamped)
        return CoreBudget.resolve(requested, cpus=cpus, **kw)


# ---------------- defaults and clamping ----------------

def test_default_is_two_cores():
    assert budget().total == DEFAULT_CORES == 2


def test_ceiling_is_cpus_minus_reserved():
    b = budget(cpus=8)
    assert b.ceiling == 8 - RESERVED_CORES == 7


def test_request_above_ceiling_is_clamped_not_rejected():
    """A config legal on a dev box must not crash in a small container."""
    b = budget(1000, cpus=8)
    assert b.total == 7 and b.clamped is True


def test_single_cpu_machine():
    b = budget(4, cpus=1)
    assert b.total == 1 and b.ml_threads == 1 and b.ml_concurrency == 1
    assert b.pool_workers == 1


def test_zero_or_negative_cores_rejected():
    for bad in (0, -1):
        with pytest.raises(ConfigError, match="cores must be"):
            budget(bad)


def test_clamp_warns_once_per_shape():
    from amex_pii_redactor.cores import _warned_clamp

    _warned_clamp.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", CoreBudgetClamped)
        CoreBudget.resolve(999, cpus=4)
        CoreBudget.resolve(999, cpus=4)
    assert len([w for w in caught if w.category is CoreBudgetClamped]) == 1


def test_not_clamped_when_within_ceiling():
    assert budget(4, cpus=32).clamped is False


# ---------------- allocation policy ----------------

def test_one_thread_per_window_by_default():
    """Measured: threads-per-window scale far worse than concurrent windows."""
    b = budget(8, cpus=32)
    assert b.ml_threads == 1
    assert b.ml_concurrency == 8


def test_concurrency_capped_at_saturation_not_at_cores():
    """Past the memory-bus knee more concurrency is slower, not faster."""
    b = budget(24, cpus=64, saturation=8)
    assert b.ml_concurrency == 8, "must not run 24 windows at once"
    assert b.total == 24


def test_concurrency_follows_cores_below_saturation():
    assert budget(4, cpus=32, saturation=8).ml_concurrency == 4


def test_latency_mode_puts_all_cores_on_one_window():
    b = budget(8, cpus=32, latency_mode=True)
    assert b.ml_threads == 8 and b.ml_concurrency == 1


def test_surplus_cores_go_to_pool_workers():
    b = budget(24, cpus=64, saturation=8)
    assert b.pool_workers == 3  # 24 cores / 8-window documents


def test_no_pool_workers_when_cores_fit_one_document():
    assert budget(8, cpus=32, saturation=8).pool_workers == 1


# ---------------- the pattern-only path ----------------
# Without inference nothing streams a 197 MB model through the bus, so the
# saturation cap does not apply and cores scale with whole documents.


@pytest.mark.parametrize("requested", [1, 2, 4, 8, 16, 24])
def test_pattern_only_puts_every_core_on_a_document(requested):
    b = budget(requested, cpus=64, saturation=8, ml=False)
    assert b.pool_workers == b.total == requested
    assert b.ml_threads == 1 and b.ml_concurrency == 1


def test_pattern_only_ignores_the_saturation_cap():
    """The cap models a memory ceiling that only inference hits."""
    ml_on = budget(24, cpus=64, saturation=8)
    ml_off = budget(24, cpus=64, saturation=8, ml=False)
    assert ml_on.pool_workers == 3
    assert ml_off.pool_workers == 24


def test_pattern_only_reports_no_inference_in_flight():
    b = budget(16, cpus=64, ml=False)
    assert b.tree_concurrency == 0
    assert b.surplus_cores == 0, "every core is spendable when nothing is ML-bound"


def test_pattern_only_worker_budget_is_one_core_one_worker():
    per = budget(8, cpus=64, ml=False).for_pool_worker()
    assert per.total == 1 and per.pool_workers == 1
    assert per.ml is False


def test_pattern_only_still_respects_the_machine_ceiling():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoreBudgetClamped)
        b = CoreBudget.resolve(1000, cpus=4, ml=False)
    assert b.total == 3 and b.pool_workers == 3 and b.clamped


def test_describe_flags_pattern_only():
    assert "[pattern-only]" in budget(4, cpus=32, ml=False).describe()
    assert "[pattern-only]" not in budget(4, cpus=32).describe()


# ---------------- invariants ----------------

@pytest.mark.parametrize("cpus", [1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 128])
@pytest.mark.parametrize("requested", [1, 2, 3, 4, 8, 16, 32, 1000])
@pytest.mark.parametrize("latency_mode", [False, True])
@pytest.mark.parametrize("ml", [True, False])
def test_invariants_hold_across_the_sweep(cpus, requested, latency_mode, ml):
    b = budget(requested, cpus=cpus, latency_mode=latency_mode, ml=ml)
    assert b.total <= b.ceiling <= max(1, cpus - RESERVED_CORES)
    assert b.ml_concurrency * b.ml_threads <= b.total
    assert b.ml_threads >= 1 and b.ml_concurrency >= 1 and b.pool_workers >= 1
    per = b.for_pool_worker()
    assert b.pool_workers * per.total <= b.total
    assert per.pool_workers == 1, "a worker must not spawn workers"


@pytest.mark.parametrize("cpus", [16, 24, 32, 64, 128])
@pytest.mark.parametrize("requested", [8, 16, 32, 1000])
def test_tree_concurrency_never_exceeds_saturation(cpus, requested):
    """The memory ceiling belongs to the machine, not to a single process."""
    b = budget(requested, cpus=cpus, saturation=8)
    assert b.tree_concurrency <= b.saturation, b.describe()


def test_pool_worker_divides_the_saturation_allowance():
    b = budget(24, cpus=64, saturation=8)
    per = b.for_pool_worker()
    assert per.saturation < b.saturation
    assert b.pool_workers * per.ml_concurrency <= b.saturation


def test_ml_threads_is_never_zero():
    """`intra_op_threads=0` used to mean 'take every core'. It is unreachable now."""
    for cpus in (1, 2, 4, 8, 24, 64):
        for req in (1, 2, 8, 1000):
            for lm in (False, True):
                assert budget(req, cpus=cpus, latency_mode=lm).ml_threads >= 1


def test_construction_rejects_a_violated_invariant():
    with pytest.raises(ConfigError):
        CoreBudget(
            total=2, ml_threads=4, ml_concurrency=4, pool_workers=1,
            detected_cpus=8, ceiling=7, clamped=False, latency_mode=False,
            saturation=8,
        )


def test_construction_rejects_exceeding_the_ceiling():
    with pytest.raises(ConfigError):
        CoreBudget(
            total=10, ml_threads=1, ml_concurrency=1, pool_workers=1,
            detected_cpus=8, ceiling=7, clamped=False, latency_mode=False,
            saturation=8,
        )


# ---------------- cpu detection ----------------

def test_detect_cpus_is_positive():
    assert detect_cpus() >= 1


def test_detect_cpus_honours_affinity(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(3)), raising=False)
    monkeypatch.setattr("amex_pii_redactor.cores._cgroup_quota", lambda: None)
    assert detect_cpus() == 3


def test_detect_cpus_honours_cgroup_quota(monkeypatch):
    """A 2-core container reporting 64 host cores must resolve to 2."""
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    monkeypatch.setattr("amex_pii_redactor.cores._cgroup_quota", lambda: 2)
    assert detect_cpus() == 2


def test_detect_cpus_takes_the_minimum(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(8)), raising=False)
    monkeypatch.setattr("amex_pii_redactor.cores._cgroup_quota", lambda: 4)
    assert detect_cpus() == 4


def test_container_scenario_end_to_end(monkeypatch):
    """cores=8 requested inside a 2-core container -> 1 core, 1 thread."""
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    monkeypatch.setattr("amex_pii_redactor.cores._cgroup_quota", lambda: 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoreBudgetClamped)
        b = CoreBudget.resolve(8)
    assert b.detected_cpus == 2 and b.total == 1
    assert b.ml_threads == 1 and b.ml_concurrency == 1


# ---------------- worker environment ----------------

def test_env_pins_thread_pools_for_workers():
    env = budget(24, cpus=64, saturation=8).env()
    assert env["OMP_NUM_THREADS"] == "1"
    assert set(env) == {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}


def test_describe_mentions_the_key_numbers():
    d = budget(4, cpus=32).describe()
    for token in ("cores=4", "ml_threads=", "ml_concurrency=", "pool_workers="):
        assert token in d


def test_budget_is_frozen_and_picklable():
    b = budget(4, cpus=32)
    assert pickle.loads(pickle.dumps(b)) == b
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.total = 9  # type: ignore[misc]


def test_default_saturation_is_the_conservative_floor():
    """8, deliberately, and *not* this box's measured knee.

    The reference box measures 16 under the shipping chunk configuration
    (`docs/performance.md`); 8 is what it measured at ~141-word windows. The
    default stays low because too low costs unclaimed throughput on one machine
    while too high oversubscribes every narrower memory bus, and the fix for
    either is `calibrate_saturation`, not a better guess. Raising this is a
    decision that needs a measurement on hardware that is not one workstation.
    """
    assert DEFAULT_SATURATION == 8


def test_surplus_reported_on_very_large_machines():
    """Past the memory ceiling extra cores cannot be spent on inference."""
    b = budget(1000, cpus=128, saturation=8)
    assert b.pool_workers == 8
    assert b.surplus_cores > 0, "large machines must report unspendable cores"
    assert budget(8, cpus=32, saturation=8).surplus_cores == 0
