"""The cache key and the LRU: what makes a hit safe to serve.

Two properties carry the whole design. The fingerprint must change when *any*
config field changes, or a stale finding is served under a config that would
have rejected it; and the key must be unambiguous, or two different calls
collide and one gets the other's answer.
"""
from __future__ import annotations

from dataclasses import fields, replace

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.cache import (
    _MIN_HIT_RATE,
    _PROBE_LOOKUPS,
    CacheStats,
    FindingCache,
    config_fingerprint,
    make_key,
)
from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import MaskPolicy
from amex_pii_redactor.recognizers.base import NO_AMBIENT, AmbientContext
from amex_pii_redactor.result import DetectionSource, Finding

#: A different, still-valid value for every field of ``RedactorConfig``.
#: Declared exhaustively on purpose: the test below fails when a field is added
#: without one, which is the only thing standing between a new threshold and a
#: fingerprint that silently ignores it.
ALTERNATIVES: dict[str, object] = {
    "model_dir": "/somewhere/else/gliner",
    "cores": 3,
    "latency_mode": True,
    "ml_threshold": 0.45,
    "pattern_threshold": 0.65,
    "regions": (),
    "enabled_sdes": frozenset({"SDE_01"}),
    "mask": MaskPolicy(template="[{mask}]"),
    "mask_template": "[[{mask}]]",
    "mask_overrides": {"SDE_01": "<X>"},
    "per_label_thresholds": {"SDE_01": 0.91},
    "max_chunk_tokens": 400,
    "max_chunk_words": 220,
    "chunk_overlap_words": 32,
    "chunk_snap": "sentence",
    "chunk_snap_words": 16,
    "deobfuscate": False,
    "dictation": False,
    "model_cache_dir": "/tmp/model-cache",
    "saturation": 4,
    "result_cache": 16,
    "propagate": False,
    "rescore_floor": 0.55,
    "rescore_window": 12,
    "rescore_limit": 8,
    "_pattern_only": True,
}

#: Fields that cannot be set to anything but ``None``; they exist only to
#: reject a stale call site. They can never differ between two live configs.
REMOVED_SENTINELS = {"workers", "intra_op_threads", "enable_ml"}


# ------------------------------------------------------------- fingerprint


def test_every_config_field_has_a_declared_alternative():
    """A new field with no alternative means the test below stops covering it."""
    declared = set(ALTERNATIVES) | REMOVED_SENTINELS
    actual = {f.name for f in fields(RedactorConfig)}
    assert actual == declared, (
        f"RedactorConfig fields changed: {actual ^ declared}. Add the new field "
        f"to ALTERNATIVES so the fingerprint is proven to cover it."
    )


@pytest.mark.parametrize("field_name", sorted(ALTERNATIVES))
def test_changing_any_single_field_changes_the_fingerprint(field_name):
    base = RedactorConfig()
    changed = replace(base, **{field_name: ALTERNATIVES[field_name]})
    assert getattr(changed, field_name) != getattr(base, field_name), (
        f"{field_name}: the alternative equals the default, so this proves nothing"
    )
    assert config_fingerprint(base) != config_fingerprint(changed), (
        f"{field_name} does not reach the fingerprint; a cached finding would "
        f"survive a config change that should have invalidated it"
    )


def test_identical_configs_fingerprint_identically():
    assert config_fingerprint(RedactorConfig()) == config_fingerprint(RedactorConfig())


def test_fingerprint_ignores_mapping_order():
    """Two configs that differ only in dict insertion order are one config."""
    a = RedactorConfig(per_label_thresholds={"SDE_01": 0.4, "SDE_03": 0.6})
    b = RedactorConfig(per_label_thresholds={"SDE_03": 0.6, "SDE_01": 0.4})
    assert config_fingerprint(a) == config_fingerprint(b)


def test_pattern_only_never_shares_a_fingerprint_with_the_full_engine():
    """The sharpest case: same thresholds, entirely different detector set."""
    assert config_fingerprint(RedactorConfig()) != config_fingerprint(
        RedactorConfig.pattern_only()
    )


def test_a_nested_mask_policy_reaches_the_fingerprint():
    """`mask` is a dataclass, not a scalar; its fields must be walked."""
    a = RedactorConfig(mask=MaskPolicy(template="<{mask}>", fill_char="*"))
    b = RedactorConfig(mask=MaskPolicy(template="<{mask}>", fill_char="#"))
    assert config_fingerprint(a) != config_fingerprint(b)


def test_numeric_type_changes_are_visible():
    """0.5 and a hypothetical '0.5' must not share an entry."""
    from amex_pii_redactor.cache import _canonical

    assert _canonical(1) != _canonical(1.0)
    assert _canonical(1) != _canonical(True)
    assert _canonical("1") != _canonical(1)


# ------------------------------------------------------------------- key


def test_ambient_context_is_part_of_the_key():
    fp = config_fingerprint(RedactorConfig())
    plain = make_key("021000021", NO_AMBIENT, fp)
    routing = make_key(
        "021000021", AmbientContext(bounds=((0, 9),), texts=("routing_number",)), fp
    )
    qty = make_key("021000021", AmbientContext(bounds=((0, 9),), texts=("qty",)), fp)
    assert len({plain, routing, qty}) == 3


def test_ambient_bounds_are_part_of_the_key():
    """The same blob over a different range covers different candidates."""
    fp = config_fingerprint(RedactorConfig())
    a = AmbientContext(bounds=((0, 4),), texts=("ssn",))
    b = AmbientContext(bounds=((0, 9),), texts=("ssn",))
    assert make_key("123456789", a, fp) != make_key("123456789", b, fp)


def test_the_key_cannot_be_ambiguous_across_its_parts():
    """Text 'ab' with no context must not hash as 'a' with context 'b'."""
    fp = config_fingerprint(RedactorConfig())
    one = make_key("ab", NO_AMBIENT, fp)
    two = make_key("a", AmbientContext(bounds=((0, 1),), texts=("b",)), fp)
    assert one != two


def test_the_fingerprint_is_part_of_the_key():
    a = config_fingerprint(RedactorConfig())
    b = config_fingerprint(RedactorConfig(deobfuscate=False))
    assert make_key("x", NO_AMBIENT, a) != make_key("x", NO_AMBIENT, b)


@pytest.mark.parametrize(
    "text", ["", " ", "x", "\n", "\u200b", "ﬁ", "x" * 100_000]
)
def test_degenerate_texts_are_keyable(text):
    fp = config_fingerprint(RedactorConfig())
    assert len(make_key(text, NO_AMBIENT, fp)) == 32


def test_lone_surrogates_do_not_raise():
    """Text decoded with surrogateescape must not be what the cache dies on."""
    fp = config_fingerprint(RedactorConfig())
    assert make_key("bad \udcff byte", NO_AMBIENT, fp)


# ------------------------------------------------------------------- LRU


def _finding(sde="SDE_01"):
    return (
        Finding(
            sde_id=sde, mask="<X>", start=0, end=1, score=1.0,
            source=DetectionSource.PATTERN, matched_text="x",
        ),
    )


def test_capacity_must_be_positive():
    with pytest.raises(ValueError):
        FindingCache(0)


def test_the_cache_never_exceeds_its_capacity():
    cache = FindingCache(8)
    for i in range(200):
        cache.put(bytes([i % 256, i // 256]), _finding())
    assert len(cache) == 8


def test_eviction_is_least_recently_used():
    cache = FindingCache(2)
    a, b, c = b"a", b"b", b"c"
    cache.put(a, _finding("SDE_01"))
    cache.put(b, _finding("SDE_03"))
    cache.get(a)                      # a is now the most recent
    cache.put(c, _finding("SDE_05"))  # so b is the one that goes
    assert cache.get(a) is not None
    assert cache.get(b) is None
    assert cache.get(c) is not None


def test_a_re_requested_evicted_key_is_simply_a_miss():
    """The eviction boundary: nothing stale, nothing wrong, just recompute."""
    cache = FindingCache(1)
    cache.put(b"first", _finding("SDE_01"))
    cache.put(b"second", _finding("SDE_03"))
    assert cache.get(b"first") is None


def test_clear_drops_entries_and_counters():
    cache = FindingCache(4)
    cache.put(b"k", _finding())
    cache.get(b"k")
    cache.clear()
    assert len(cache) == 0
    assert cache.stats.hits == 0 and cache.stats.misses == 0


def test_stats_count_hits_and_misses():
    cache = FindingCache(4)
    cache.get(b"absent")
    cache.put(b"k", _finding())
    cache.get(b"k")
    cache.get(b"k")
    stats = cache.stats
    assert (stats.hits, stats.misses, stats.size) == (2, 1, 1)
    assert stats.hit_rate == pytest.approx(2 / 3)


def test_hit_rate_of_an_unused_cache_is_zero_not_an_error():
    assert FindingCache(4).stats.hit_rate == 0.0


def test_cache_stats_repr_names_its_numbers():
    assert "hit_rate" in repr(CacheStats(1, 1, 1, 4))


# ------------------------------------------------------- adaptive bail-out


def _hammer(cache, n, *, distinct):
    """``n`` lookups, either all-new keys or one key over and over."""
    for i in range(n):
        key = i.to_bytes(8, "big") if distinct else b"same"
        if cache.get(key) is None:
            cache.put(key, _finding())


def test_a_workload_with_no_repetition_switches_the_cache_off():
    """The worst case: pure overhead, so it must stop paying for it."""
    cache = FindingCache(200_000)
    _hammer(cache, _PROBE_LOOKUPS + 1, distinct=True)
    assert cache.enabled is False
    assert len(cache) == 0, "a disabled cache must not keep retaining entries"


def test_a_repetitive_workload_keeps_the_cache_on():
    cache = FindingCache(64)
    _hammer(cache, _PROBE_LOOKUPS * 2, distinct=False)
    assert cache.enabled is True
    assert cache.stats.hit_rate > _MIN_HIT_RATE


def test_the_probe_does_not_fire_early():
    cache = FindingCache(200_000)
    _hammer(cache, _PROBE_LOOKUPS - 1, distinct=True)
    assert cache.enabled is True


def test_a_disabled_cache_stops_storing():
    cache = FindingCache(200_000)
    _hammer(cache, _PROBE_LOOKUPS + 1, distinct=True)
    cache.put(b"anything", _finding())
    assert len(cache) == 0
    assert cache.get(b"anything") is None


def test_the_probe_decides_once_and_does_not_re_fire():
    """A cache that cleared the floor must not be re-judged mid-run."""
    cache = FindingCache(64)
    _hammer(cache, _PROBE_LOOKUPS, distinct=False)   # ~100% hit rate
    assert cache.enabled is True
    _hammer(cache, _PROBE_LOOKUPS * 2, distinct=True)  # now all misses
    assert cache.enabled is True


def test_clear_re_arms_a_disabled_cache():
    cache = FindingCache(64)
    _hammer(cache, _PROBE_LOOKUPS + 1, distinct=True)
    assert cache.enabled is False
    cache.clear()
    assert cache.enabled is True
    cache.put(b"k", _finding())
    assert cache.get(b"k") is not None


def test_disabling_never_changes_an_answer():
    """The property that makes an automatic decision acceptable."""
    cache = FindingCache(200_000)
    _hammer(cache, _PROBE_LOOKUPS + 1, distinct=True)
    assert cache.enabled is False
    # A miss is indistinguishable from "not cached", which is the whole point.
    assert cache.get(b"\x00" * 8) is None


def test_stats_report_that_the_cache_switched_itself_off():
    cache = FindingCache(200_000)
    _hammer(cache, _PROBE_LOOKUPS + 1, distinct=True)
    stats = cache.stats
    assert stats.enabled is False
    assert "enabled=False" in repr(stats)


# --------------------------------------------------------------- config


def test_result_cache_defaults_to_off():
    assert RedactorConfig().result_cache == 0


def test_negative_result_cache_is_rejected():
    with pytest.raises(ConfigError, match="result_cache"):
        RedactorConfig(result_cache=-1)
