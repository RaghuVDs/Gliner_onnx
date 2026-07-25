"""The result cache is a gate, not a hope: a hit must be the uncached answer.

A cache that changes one finding is a leak, so the central test here is a
differential — every labeled document and every adversarial string, scanned
with the cache on and off, asserting identical
``(sde_id, start, end, score, source)``. Everything else in this file exists to
make that differential meaningful: that the cache is actually being *hit*, that
the key separates the cases that must not share an answer, and that eviction
and concurrency cannot manufacture a stale one.
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.base import AmbientContext

ABA = "021000021"
CARD = "4111111111111111"


@pytest.fixture(scope="module")
def uncached():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.fixture(scope="module")
def cached():
    with Redactor(RedactorConfig.pattern_only(result_cache=4096)) as r:
        yield r


def spans(redactor, text, ambient=None):
    return [
        (f.sde_id, f.start, f.end, round(f.score, 9), f.source.name)
        for f in redactor.analyze(text, ambient=ambient)
    ]


# ------------------------------------------------------- the differential


def test_cache_on_matches_cache_off_over_every_corpus(
    uncached, cached, differential_texts
):
    """The whole claim, over all ten corpora plus the adversarial set."""
    for text in differential_texts:
        assert spans(cached, text) == spans(uncached, text), (
            f"cached result differs for {text[:60]!r}"
        )


def test_the_second_pass_matches_the_first(cached, differential_texts):
    """The pass that is actually served from the cache, not merely stored."""
    first = [spans(cached, t) for t in differential_texts]
    second = [spans(cached, t) for t in differential_texts]
    assert first == second


def test_the_differential_actually_exercised_the_cache(differential_texts):
    """Otherwise the test above passes for the wrong reason.

    A differential over a cache that never hits proves nothing at all, so the
    hit count is asserted rather than assumed.
    """
    total = len(differential_texts)
    distinct = len(set(differential_texts))
    with Redactor(RedactorConfig.pattern_only(result_cache=4096)) as r:
        for text in differential_texts:
            r.analyze(text)
        # Not zero: the corpora genuinely repeat documents between files, and
        # those repeats are the first thing the cache ever serves.
        assert r.cache_stats.hits == total - distinct
        assert r.cache_stats.size == distinct
        for text in differential_texts:
            r.analyze(text)
        assert r.cache_stats.hits == (total - distinct) + total, (
            "the second pass must be entirely hits"
        )


@pytest.mark.model
def test_cache_on_matches_cache_off_with_the_model(differential_texts):
    """The ML arm too — its scores are floats and its source is ML."""
    texts = differential_texts[:60]
    with Redactor(RedactorConfig()) as plain, Redactor(
        RedactorConfig(result_cache=512)
    ) as memo:
        for text in texts:
            want = spans(plain, text)
            assert spans(memo, text) == want
            assert spans(memo, text) == want  # now from the cache


# ------------------------------------------------- what the key separates


def test_the_same_digits_mean_different_things_under_different_columns(cached):
    """The case the ambient key exists for, asserted with the cache on.

    Without ambient in the key the second call would be served the first
    column's verdict, and a quantity would be redacted as a routing number.
    """
    routing = AmbientContext(bounds=((0, len(ABA)),), texts=("routing_number",))
    qty = AmbientContext(bounds=((0, len(ABA)),), texts=("qty",))

    as_routing = spans(cached, ABA, routing)
    as_qty = spans(cached, ABA, qty)
    assert as_routing and not as_qty

    # And again, now that both are cached — the order must not matter either.
    assert spans(cached, ABA, qty) == as_qty
    assert spans(cached, ABA, routing) == as_routing


def test_no_ambient_is_a_third_distinct_key(cached):
    bare = spans(cached, ABA)
    named = spans(
        cached, ABA, AmbientContext(bounds=((0, len(ABA)),), texts=("routing_number",))
    )
    assert bare != named


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pattern_threshold", 0.99),
        ("deobfuscate", False),
        ("enabled_sdes", frozenset({"SDE_01"})),
        ("per_label_thresholds", {"SDE_05": 0.999}),
        ("regions", ()),
        ("mask_template", "[[{mask}]]"),
    ],
)
def test_a_different_config_never_serves_the_other_ones_answer(field, value):
    """One redactor per config, but the fingerprint is what makes that safe."""
    text = f"routing number {ABA} card {CARD} email jane@example.com"
    base = RedactorConfig.pattern_only(result_cache=64)
    other = RedactorConfig.pattern_only(result_cache=64, **{field: value})
    with Redactor(base) as a, Redactor(other) as b:
        want_a, want_b = spans(a, text), spans(b, text)
        # Warm both, then re-ask: neither may drift toward the other.
        assert spans(a, text) == want_a
        assert spans(b, text) == want_b
    assert (
        Redactor(base)._fingerprint != Redactor(other)._fingerprint
    ), f"{field} must reach the fingerprint"


# ------------------------------------------------------------- eviction


def test_an_evicted_key_recomputes_to_the_same_answer(uncached):
    """The boundary case: fill past capacity, then re-request the evicted key."""
    victim = f"routing number {ABA}"
    want = spans(uncached, victim)
    with Redactor(RedactorConfig.pattern_only(result_cache=4)) as r:
        assert spans(r, victim) == want
        for i in range(40):  # push it out many times over
            r.analyze(f"filler document number {i} with no findings at all")
        assert r.cache_stats.size == 4
        assert spans(r, victim) == want


def test_a_tiny_cache_is_correct_not_merely_small(uncached, differential_texts):
    """Capacity 1 evicts on literally every call and must still be right."""
    with Redactor(RedactorConfig.pattern_only(result_cache=1)) as r:
        for text in differential_texts[:80]:
            assert spans(r, text) == spans(uncached, text)


# ---------------------------------------------------------- concurrency


def test_concurrent_callers_get_the_serial_answer(uncached, differential_texts):
    """Threads may duplicate work on a miss; they may not duplicate answers.

    The lock covers the dict and not the scan, so two threads can compute the
    same key at once. That is only sound because ``analyze`` is pure — this is
    the test that says so.
    """
    texts = (differential_texts[:50] * 4)
    random.Random(11).shuffle(texts)
    want = {t: spans(uncached, t) for t in texts}
    with (
        Redactor(RedactorConfig.pattern_only(result_cache=256)) as r,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        got = list(pool.map(lambda t: (t, spans(r, t)), texts))
    for text, result in got:
        assert result == want[text]


def test_concurrent_eviction_does_not_corrupt_the_cache(uncached):
    """Capacity far below the working set, so eviction races constantly."""
    texts = [f"routing number {ABA} ref {i}" for i in range(200)]
    want = {t: spans(uncached, t) for t in texts}
    with Redactor(RedactorConfig.pattern_only(result_cache=8)) as r:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(3):
                for text, result in pool.map(lambda t: (t, spans(r, t)), texts):
                    assert result == want[text]
        assert r.cache_stats.size <= 8


# ------------------------------------------------------------ ownership


def test_a_caller_mutating_the_result_cannot_poison_the_cache(cached):
    """``analyze`` returns a list; callers sort and trim lists."""
    text = f"routing number {ABA} card {CARD}"
    first = cached.analyze(text)
    assert first
    first.clear()
    assert cached.analyze(text), "the cached entry was emptied by the caller"


def test_redact_is_cached_through_analyze(uncached):
    text = f"routing number {ABA}"
    want = uncached.redact(text).redacted_text
    with Redactor(RedactorConfig.pattern_only(result_cache=16)) as r:
        assert r.redact(text).redacted_text == want
        assert r.redact(text).redacted_text == want
        assert r.cache_stats.hits == 1


# ------------------------------------------------------- lifecycle / API


def test_stats_are_none_when_the_cache_is_off(uncached):
    assert uncached.cache_stats is None


def test_clear_cache_is_a_no_op_when_off(uncached):
    uncached.clear_cache()  # must not raise


def test_clear_cache_forces_a_recompute(uncached):
    text = f"routing number {ABA}"
    want = spans(uncached, text)
    with Redactor(RedactorConfig.pattern_only(result_cache=16)) as r:
        r.analyze(text)
        r.clear_cache()
        assert r.cache_stats.size == 0
        assert spans(r, text) == want


def test_close_releases_the_cached_entries():
    r = Redactor(RedactorConfig.pattern_only(result_cache=16))
    r.analyze(f"routing number {ABA}")
    r.close()
    assert r.cache_stats.size == 0


@pytest.mark.parametrize("text", ["", " ", "x", "\n\n"])
def test_degenerate_inputs_round_trip(uncached, text):
    with Redactor(RedactorConfig.pattern_only(result_cache=8)) as r:
        assert spans(r, text) == spans(uncached, text)
        assert spans(r, text) == spans(uncached, text)


def test_the_empty_string_short_circuits_before_the_cache(uncached):
    """``detect`` returns early on empty text; the cache must not disagree."""
    with Redactor(RedactorConfig.pattern_only(result_cache=8)) as r:
        assert r.analyze("") == []
        assert r.analyze("") == []


# --------------------------------------------------- the bail-out, live


def test_an_all_distinct_workload_switches_the_cache_off_end_to_end(uncached):
    """50 000 unique cells is the workload the cache cannot help.

    The answers must be identical either way; what changes is that the cache
    stops retaining entries it will never serve.
    """
    from amex_pii_redactor.cache import _PROBE_LOOKUPS

    cells = [f"ref-{i}-{i * 7919}" for i in range(_PROBE_LOOKUPS + 2000)]
    with Redactor(RedactorConfig.pattern_only(result_cache=200_000)) as r:
        for cell in cells:
            assert spans(r, cell) == spans(uncached, cell)
        stats = r.cache_stats
        assert stats.enabled is False
        assert stats.size == 0, "a bailed-out cache must release its entries"


def test_a_repetitive_workload_survives_the_probe(uncached):
    """The mirror: real column data must not be switched off by accident."""
    from amex_pii_redactor.cache import _PROBE_LOOKUPS

    columns = ["Phoenix", "Austin", "Denver", "Seattle", "Boston"]
    cells = [columns[i % len(columns)] for i in range(_PROBE_LOOKUPS + 100)]
    with Redactor(RedactorConfig.pattern_only(result_cache=1024)) as r:
        for cell in cells:
            r.analyze(cell)
        assert r.cache_stats.enabled is True
        assert r.cache_stats.hit_rate > 0.9


# ---------------------------------------------------- the adapter path


def test_the_packed_adapter_path_is_unchanged_by_the_cache(tmp_path):
    """The cache must not reach the one path where it would be unsafe.

    `redact_file` packs a batch into one string precisely so that neighbouring
    cells act as each other's context. Nothing here is per-cell, so turning the
    cache on must leave the output byte-identical — this is what pins the cache
    to the per-call API.
    """
    rows = ["name,routing_number,qty"]
    for i in range(50):
        rows.append(f"Person {i},{ABA},{ABA}")
    src = tmp_path / "rows.csv"
    src.write_text("\n".join(rows), encoding="utf-8")

    with Redactor(RedactorConfig.pattern_only()) as plain:
        want = plain.redact_file(src).redacted_text
    with Redactor(RedactorConfig.pattern_only(result_cache=4096)) as memo:
        assert memo.redact_file(src).redacted_text == want
        # And the packed path genuinely does not hit: batches are unique.
        assert memo.cache_stats.hits == 0
