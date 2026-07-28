"""Calibration: the ramp, the pick, the cache key, and every way they fail.

Nothing here loads the model. The ramp takes an injectable `Probe` precisely so
that its control flow — the early stop, the wall-clock bound, the rung that
never reached its concurrency — is pinned without an inference in sight. The
one test that does drive real ONNX lives in
`tests/integration/test_calibration_model.py` and is bounded to one rung.
"""
from __future__ import annotations

import json
import os
import stat
import time

import pytest

from amex_pii_redactor import ConfigError, RedactorConfig
from amex_pii_redactor import cores as cores_mod
from amex_pii_redactor.calibration import (
    CACHE_FILENAME,
    DEFAULT_SATURATION,
    MAX_RAMP_WINDOW_WORDS,
    NOISE_MARGIN,
    SCHEMA,
    Calibration,
    Rung,
    cache_dir,
    cache_file,
    cached_saturation,
    calibrate_saturation,
    calibration_key,
    forget_cached,
    load_calibration,
    machine_fingerprint,
    model_fingerprint,
    pick_saturation,
    ramp_levels,
    run_ramp,
    store_calibration,
    synthetic_window,
    window_words,
    workload_fingerprint,
)


class FakeProbe:
    """A ramp with a known throughput curve and no model behind it.

    ``sleep_per_window`` makes the fake burn real wall clock in proportion to
    the work it claims, which is what the budget's look-ahead estimate reasons
    about. Without it a fake can report a ten-second rung that costs nothing,
    and the bound would be untestable.
    """

    def __init__(self, throughput, *, observed=None, sleep=0.0, sleep_per_window=0.0):
        self.throughput = throughput
        self.observed = observed or {}
        self.sleep = sleep
        self.sleep_per_window = sleep_per_window
        self.calls: list[tuple[int, int]] = []
        self.closed = False

    def run(self, concurrency: int, windows: int) -> tuple[float, int]:
        self.calls.append((concurrency, windows))
        if self.sleep:
            time.sleep(self.sleep)
        if self.sleep_per_window:
            time.sleep(self.sleep_per_window * windows)
        tput = self.throughput[concurrency]
        wall = windows / tput if tput else 1.0
        return wall, self.observed.get(concurrency, concurrency)

    def close(self) -> None:
        self.closed = True

    @property
    def levels(self) -> list[int]:
        return [c for c, _ in self.calls]


def rung(concurrency, throughput, *, observed=None, windows=12):
    """A Rung with the given throughput, spelled as wall time."""
    return Rung(
        concurrency=concurrency,
        observed=concurrency if observed is None else observed,
        windows=windows,
        wall=windows / throughput,
    )


# ------------------------------------------------------- the promised function


def test_cores_exposes_the_function_its_docstring_promises():
    """The defect: `cores.py` documented `calibrate_saturation` and shipped no
    such name for two releases."""
    assert hasattr(cores_mod, "calibrate_saturation")
    assert cores_mod.calibrate_saturation is calibrate_saturation


def test_cores_still_rejects_unknown_attributes():
    """The lazy re-export must not turn every typo into an import attempt."""
    with pytest.raises(AttributeError, match="no attribute 'calibrate_nothing'"):
        cores_mod.calibrate_nothing  # noqa: B018


# ------------------------------------------------------------- the ramp ladder


@pytest.mark.parametrize(
    ("ceiling", "expected"),
    [
        (1, [1]),
        (2, [1, 2]),
        (3, [1, 2, 3]),
        (7, [1, 2, 4, 7]),
        (8, [1, 2, 4, 8]),
        (23, [1, 2, 4, 8, 16, 23]),
        (127, [1, 2, 4, 8, 16, 32, 64, 127]),
    ],
)
def test_ramp_levels_are_derived_from_the_ceiling(ceiling, expected):
    assert ramp_levels(ceiling) == expected


@pytest.mark.parametrize("ceiling", [0, -1, -100])
def test_ramp_levels_never_empty(ceiling):
    assert ramp_levels(ceiling) == [1]


@pytest.mark.parametrize("cpus", [1, 2])
def test_tiny_machine_ramp_never_tries_sixteen(monkeypatch, cpus):
    """A 1- or 2-core box must produce a sane budget, not a 16-way ramp."""
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: cpus)
    probe = FakeProbe({1: 5.0, 2: 6.0})
    result = calibrate_saturation(probe=probe, cache=False)
    assert probe.levels == [1], f"ramp climbed to {probe.levels} on {cpus} cpus"
    assert result.saturation == 1
    assert result.ceiling == 1


def test_ramp_never_exceeds_the_machine_ceiling(monkeypatch):
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 9)
    probe = FakeProbe({c: float(c) for c in (1, 2, 4, 8)})
    calibrate_saturation(probe=probe, cache=False)
    assert max(probe.levels) <= 8, probe.levels


def test_max_concurrency_lowers_but_never_raises_the_ceiling(monkeypatch):
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 25)
    probe = FakeProbe({c: float(c) for c in (1, 2, 4)})
    calibrate_saturation(probe=probe, cache=False, max_concurrency=4)
    assert probe.levels == [1, 2, 4]

    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 3)
    probe = FakeProbe({1: 1.0, 2: 2.0})
    calibrate_saturation(probe=probe, cache=False, max_concurrency=64)
    assert max(probe.levels) == 2, "max_concurrency must not exceed the machine"


def test_each_rung_runs_rounds_times_its_concurrency(monkeypatch):
    """Constant wall per rung while throughput scales — that is what makes
    windows-per-second comparable between rungs."""
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 9)
    probe = FakeProbe({c: float(c) for c in (1, 2, 4, 8)})
    calibrate_saturation(probe=probe, cache=False, rounds=3)
    assert probe.calls == [(1, 3), (2, 6), (4, 12), (8, 24)]


# --------------------------------------------------------------- picking the knee


def test_pick_reproduces_the_reference_box_decision():
    """The documented ramp: 16-way beat 8-way by 0.5%, and 8 is still right."""
    measured = {1: 6.3, 2: 11.5, 4: 19.7, 8: 26.2, 16: 25.2, 24: 23.7}
    assert pick_saturation([rung(c, t) for c, t in measured.items()]) == 8


def test_pick_reproduces_the_wall_clock_ramp_in_the_brief():
    walls = {1: 20.76, 2: 13.39, 4: 8.50, 8: 6.66, 16: 6.63, 23: 6.78}
    rungs = [rung(c, 1000.0 / w) for c, w in walls.items()]
    assert pick_saturation(rungs) == 8, "16 beats 8 by 0.5%; that is noise"


def test_a_wide_bus_gets_its_cores_when_it_earns_them():
    """The whole point of calibrating: a server that really scales to 32."""
    measured = {1: 6.0, 2: 12.0, 4: 24.0, 8: 47.0, 16: 92.0, 32: 180.0}
    assert pick_saturation([rung(c, t) for c, t in measured.items()]) == 32


def test_a_narrow_bus_gets_fewer_cores_than_the_default():
    """A single-channel VM whose knee is 2 must not be handed 8."""
    measured = {1: 5.0, 2: 8.0, 4: 7.6, 8: 6.0}
    assert pick_saturation([rung(c, t) for c, t in measured.items()]) == 2


def test_pick_prefers_the_smaller_concurrency_inside_the_margin():
    within = 1.0 + NOISE_MARGIN / 2
    assert pick_saturation([rung(4, 10.0), rung(8, 10.0 * within)]) == 4


def test_pick_takes_the_larger_concurrency_outside_the_margin():
    beyond = 1.0 + NOISE_MARGIN * 3
    assert pick_saturation([rung(4, 10.0), rung(8, 10.0 * beyond)]) == 8


def test_unreached_rungs_are_excluded_from_the_pick():
    """A rung that never ran at 8 is not evidence about 8, however fast it was."""
    rungs = [rung(1, 6.0), rung(2, 11.0), rung(8, 99.0, observed=2)]
    assert pick_saturation(rungs) == 2


def test_pick_falls_back_to_the_default_when_nothing_is_usable():
    assert pick_saturation([]) == DEFAULT_SATURATION
    assert pick_saturation([rung(8, 20.0, observed=1)]) == DEFAULT_SATURATION


def test_pick_ignores_a_zero_throughput_rung():
    zero = Rung(concurrency=4, observed=4, windows=0, wall=0.0)
    assert pick_saturation([rung(1, 6.0), zero]) == 1


# ------------------------------------------------------------ bounding the ramp


def test_ramp_stops_two_rungs_past_the_knee():
    """Climbing to 127 on a 128-core box, three rungs past the peak, would
    spend minutes proving what the second rung already showed."""
    probe = FakeProbe({1: 6.0, 2: 11.0, 4: 19.0, 8: 26.0, 16: 20.0, 32: 15.0, 64: 9.0})
    rungs, truncated = run_ramp(probe, ceiling=64)
    assert probe.levels == [1, 2, 4, 8, 16, 32], "should have stopped after two losses"
    assert pick_saturation(rungs) == 8
    assert truncated is False, "a knee found is not a budget truncation"


def test_one_slow_rung_does_not_stop_the_climb():
    """A single scheduling hiccup is not a knee."""
    probe = FakeProbe({1: 6.0, 2: 11.0, 4: 10.0, 8: 26.0, 16: 40.0})
    rungs, _ = run_ramp(probe, ceiling=16)
    assert probe.levels == [1, 2, 4, 8, 16]
    assert pick_saturation(rungs) == 16


def test_ramp_respects_the_wall_clock_budget():
    probe = FakeProbe({c: 10.0 for c in (1, 2, 4, 8, 16)}, sleep=0.02)
    _, truncated = run_ramp(probe, ceiling=16, budget_s=0.0)
    assert probe.levels == [1], "budget 0 must buy exactly one rung"
    assert truncated is True


def test_the_budget_stops_a_climb_before_the_expensive_rung_not_after():
    """Checking only after a rung bounds the ramp at 'budget plus one rung',
    and the last rung is the expensive one -- on a 128-core box that is the
    difference between 30 seconds and minutes."""
    probe = FakeProbe(
        {c: float(c) for c in (1, 2, 4, 8, 16, 32)}, sleep_per_window=0.002
    )
    started = time.perf_counter()
    _, truncated = run_ramp(probe, ceiling=32, budget_s=0.15)
    elapsed = time.perf_counter() - started
    assert truncated is True
    assert probe.levels[-1] < 32, probe.levels
    assert elapsed < 0.30, f"overran the 0.15s budget by more than 2x ({elapsed:.2f}s)"


def test_a_ramp_that_reaches_the_ceiling_is_not_truncated():
    probe = FakeProbe({1: 6.0, 2: 11.0, 4: 19.0, 8: 26.0})
    _, truncated = run_ramp(probe, ceiling=8, budget_s=60.0)
    assert probe.levels == [1, 2, 4, 8]
    assert truncated is False


def test_a_truncated_ramp_says_so():
    probe = FakeProbe(
        {c: float(c) for c in (1, 2, 4, 8, 16, 32)}, sleep_per_window=0.002
    )
    rungs, truncated = run_ramp(probe, ceiling=32, budget_s=0.15)
    result = Calibration(
        saturation=pick_saturation(rungs),
        rungs=tuple(rungs),
        key="k",
        detected_cpus=33,
        ceiling=32,
        truncated=truncated,
    )
    assert "floor on the knee" in result.table()


def test_an_unreached_rung_does_not_end_the_ramp():
    """A busy machine that misses one rung must still measure the rest."""
    probe = FakeProbe(
        {1: 6.0, 2: 11.0, 4: 3.0, 8: 26.0}, observed={4: 1}
    )
    run_ramp(probe, ceiling=8)
    assert probe.levels == [1, 2, 4, 8]


def test_the_budget_binds_even_when_no_rung_lands():
    """A machine so loaded that every rung degrades must still be bounded --
    an unreached rung spends wall clock like any other."""
    probe = FakeProbe(
        {c: 5.0 for c in (1, 2, 4, 8, 16, 32)},
        observed={c: 1 for c in (2, 4, 8, 16, 32)},
        sleep=0.02,
    )
    run_ramp(probe, ceiling=32, budget_s=0.0)
    assert probe.levels == [1]


def test_unreached_rungs_are_reported():
    probe = FakeProbe({1: 6.0, 2: 11.0, 4: 20.0}, observed={4: 2})
    rungs, _ = run_ramp(probe, ceiling=4)
    result = Calibration(
        saturation=2,
        rungs=tuple(rungs),
        key="k",
        detected_cpus=5,
        ceiling=4,
    )
    assert [r.concurrency for r in result.unreached] == [4]
    assert "never reached" in result.table()


def test_rung_reports_throughput_and_contended_latency():
    r = Rung(concurrency=8, observed=8, windows=24, wall=2.0)
    assert r.throughput == 12.0
    # 8 windows at a time, 24 windows, 2 s: three rounds of 667 ms each.
    assert r.latency_ms == pytest.approx(1000 * 8 * 2.0 / 24)
    assert r.reached


def test_latency_is_not_inverse_throughput():
    """Inverse throughput falls monotonically and would hide the knee. The
    latency column has to *rise* past saturation, as the docs' table does."""
    below = Rung(concurrency=4, observed=4, windows=12, wall=0.6)
    above = Rung(concurrency=16, observed=16, windows=48, wall=1.5)
    assert above.throughput > below.throughput
    assert above.latency_ms > below.latency_ms


def test_an_injected_probe_is_the_callers_to_close(monkeypatch):
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 3)

    class Exploding(FakeProbe):
        def run(self, concurrency, windows):
            raise RuntimeError("boom")

    probe = Exploding({})
    with pytest.raises(RuntimeError):
        calibrate_saturation(probe=probe, cache=False)
    assert probe.closed is False


def test_an_owned_session_is_released_even_when_the_ramp_raises(monkeypatch):
    """A failed ramp must not leak a 197 MB session into the caller's process."""
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 3)
    made: list[FakeProbe] = []

    class Exploding(FakeProbe):
        def run(self, concurrency, windows):
            raise RuntimeError("boom")

    def build(_config):
        probe = Exploding({})
        made.append(probe)
        return probe

    monkeypatch.setattr("amex_pii_redactor.calibration._InferenceProbe", build)
    with pytest.raises(RuntimeError):
        calibrate_saturation(cache=False)
    assert made and made[0].closed is True


def test_synthetic_window_is_deterministic_and_sized():
    assert synthetic_window(141) == synthetic_window(141)
    assert len(synthetic_window(141)) == 141
    assert len(synthetic_window(7)) == 7
    assert len(synthetic_window(0)) == 1


# ------------------------------------------------------- sizing the window
# Measured on the reference box: the same 80 KB document knees at **8** when
# cut into 141-word windows and at **16** under the shipping default, where the
# 464-token budget binds and windows run ~290 words. A hard-coded probe window
# therefore calibrates a document shape the caller may not have.


class _FakeTokenizer:
    """One token per word, so the window arithmetic is checkable by hand."""

    def count_total(self, words):
        return len(words)

    def count_tokens_per_word(self, words):
        return [1] * len(words)


def test_window_is_sized_from_the_token_budget():
    cfg = RedactorConfig(max_chunk_tokens=200)
    assert window_words(cfg, _FakeTokenizer(), ["a", "b"]) == 200


def test_the_encoder_limit_binds_below_a_large_token_budget():
    """512 minus two specials minus the label prompt, as the chunker computes."""
    labels = ["x"] * 11
    prompt = 2 * len(labels) + 1  # <<ENT>> label pairs, then <<SEP>>
    cfg = RedactorConfig(max_chunk_tokens=100_000)
    assert window_words(cfg, _FakeTokenizer(), labels) == 512 - 2 - prompt


def test_max_chunk_words_caps_the_window():
    """The measured failure mode: a caller who sets a word cap must be
    calibrated for the windows they will actually cut."""
    cfg = RedactorConfig(max_chunk_tokens=464, max_chunk_words=141)
    assert window_words(cfg, _FakeTokenizer(), ["a"]) == 141


def test_the_window_never_exceeds_the_hard_cap():
    cfg = RedactorConfig(max_chunk_tokens=100_000, max_chunk_words=100_000)
    assert window_words(cfg, _FakeTokenizer(), []) <= MAX_RAMP_WINDOW_WORDS


def test_the_window_is_never_empty():
    cfg = RedactorConfig(max_chunk_tokens=32)
    assert window_words(cfg, _FakeTokenizer(), ["x"] * 11) >= 1


def test_two_configs_with_different_windows_key_differently():
    """A window size that changes the knee has to change the cache key, or a
    `max_chunk_words` caller reuses the default's number."""
    default = RedactorConfig()
    narrow = RedactorConfig(max_chunk_words=141)
    assert calibration_key(default) != calibration_key(narrow)


# ---------------------------------------------------------------- the cache key


def test_key_is_stable_for_the_same_machine_and_model():
    cfg = RedactorConfig()
    assert calibration_key(cfg) == calibration_key(cfg)


def test_key_changes_when_the_machine_changes(monkeypatch):
    cfg = RedactorConfig()
    before = calibration_key(cfg)
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.machine_fingerprint",
        lambda: dict(machine_fingerprint(), cpu="Some Other CPU"),
    )
    assert calibration_key(cfg) != before


def test_key_changes_when_the_usable_core_count_changes(monkeypatch):
    """A cgroup that halves the cores changes the answer without changing the
    hardware, so it has to change the key."""
    cfg = RedactorConfig()
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 24)
    wide = calibration_key(cfg)
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 2)
    assert calibration_key(cfg) != wide


def test_key_changes_when_the_model_changes(monkeypatch):
    cfg = RedactorConfig()
    before = calibration_key(cfg)
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.model_fingerprint",
        lambda _c: {"model": "model_fp32.onnx", "bytes": "780000000"},
    )
    assert calibration_key(cfg) != before


def test_key_changes_with_the_schema(monkeypatch):
    cfg = RedactorConfig()
    before = calibration_key(cfg)
    monkeypatch.setattr("amex_pii_redactor.calibration.SCHEMA", SCHEMA + 1)
    assert calibration_key(cfg) != before


def test_key_components_cannot_run_together():
    """Length-prefixing: ('AMD', '24') and ('AMD2', '4') must not collide."""
    a = dict(machine_fingerprint(), cpu="AMD", host_cpus="24")
    b = dict(machine_fingerprint(), cpu="AMD2", host_cpus="4")
    cfg = RedactorConfig()
    keys = set()
    for fingerprint in (a, b):
        import amex_pii_redactor.calibration as cal

        original = cal.machine_fingerprint
        cal.machine_fingerprint = lambda f=fingerprint: f
        try:
            keys.add(calibration_key(cfg))
        finally:
            cal.machine_fingerprint = original
    assert len(keys) == 2


def test_model_fingerprint_survives_a_missing_model(tmp_path):
    """A cache lookup must not be the thing that raises ModelNotFoundError."""
    cfg = RedactorConfig(model_dir=str(tmp_path / "nowhere"))
    assert model_fingerprint(cfg)["bytes"] == ""
    assert calibration_key(cfg)


def test_a_lookup_never_copies_the_model(tmp_path, monkeypatch):
    """`resolve_model_files` copies 197 MB when `model_cache_dir` is set. A key
    that went through it would make every cache *miss* cost a full copy."""
    import amex_pii_redactor.ml.session as session_mod

    monkeypatch.setattr(
        session_mod,
        "_cached_copy",
        lambda *_a: pytest.fail("the calibration key copied the model"),
    )
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    calibration_key(cfg)
    cached_saturation(cfg)
    assert not (tmp_path / "model_quint8.onnx").exists()


def test_machine_fingerprint_has_no_empty_identity():
    fp = machine_fingerprint()
    assert fp["usable_cpus"].isdigit() and int(fp["usable_cpus"]) >= 1
    assert set(fp) == {
        "arch", "system", "cpu", "host_cpus", "usable_cpus", "memtotal"
    }


def test_workload_fingerprint_tracks_the_enabled_labels():
    """Fewer labels means a shorter prompt and a longer window, which moves the
    knee — so a narrowed SDE set may not reuse the full set's number."""
    full = workload_fingerprint(RedactorConfig())
    narrow = workload_fingerprint(RedactorConfig(enabled_sdes=frozenset({"SDE_55"})))
    assert full["labels"] != narrow["labels"]
    assert calibration_key(RedactorConfig()) != calibration_key(
        RedactorConfig(enabled_sdes=frozenset({"SDE_55"}))
    )


# --------------------------------------------------------------- the cache file


@pytest.fixture(autouse=True)
def _clean_memo():
    forget_cached()
    yield
    forget_cached()


def calibration_for(cfg, saturation=5):
    return Calibration(
        saturation=saturation,
        rungs=(rung(1, 6.0), rung(saturation, 20.0)),
        key=calibration_key(cfg),
        detected_cpus=8,
        ceiling=7,
    )


def test_model_cache_dir_is_the_home_when_set(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    assert cache_dir(cfg) == tmp_path
    assert cache_file(cfg) == tmp_path / CACHE_FILENAME


def test_xdg_cache_is_the_home_when_it_is_not(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache_dir(RedactorConfig()) == tmp_path / "amex-pii-redactor"


def test_a_hit_is_used(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    assert store_calibration(cfg, calibration_for(cfg, 5)) is not None
    assert cached_saturation(cfg) == 5


def test_a_miss_falls_back_to_the_documented_default(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path), saturation="auto")
    assert cached_saturation(cfg) is None
    assert cfg.core_budget().saturation == DEFAULT_SATURATION


def test_a_stale_machine_key_is_not_reused(tmp_path, monkeypatch):
    """The failure that would make the cache worse than no cache."""
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    store_calibration(cfg, calibration_for(cfg, 32))
    forget_cached()
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.machine_fingerprint",
        lambda: dict(machine_fingerprint(), cpu="Different Silicon"),
    )
    assert cached_saturation(cfg) is None


def test_a_stale_model_key_is_not_reused(tmp_path, monkeypatch):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    store_calibration(cfg, calibration_for(cfg, 32))
    forget_cached()
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.model_fingerprint",
        lambda _c: {"model": "model_fp32.onnx", "bytes": "780000000"},
    )
    assert cached_saturation(cfg) is None


def test_an_old_schema_is_not_reused(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    path = cache_file(cfg)
    path.write_text(
        json.dumps({calibration_key(cfg): {"schema": SCHEMA - 1, "saturation": 32}}),
        encoding="utf-8",
    )
    assert load_calibration(cfg) is None


@pytest.mark.parametrize(
    "payload",
    [
        "not json at all",
        "[]",
        '{"' + "k" * 8 + '": 5}',
        "null",
    ],
)
def test_a_corrupt_cache_is_a_miss_not_an_exception(tmp_path, payload):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    cache_file(cfg).write_text(payload, encoding="utf-8")
    assert load_calibration(cfg) is None
    assert cached_saturation(cfg) is None


@pytest.mark.parametrize("bad", [0, -3, "eight", 8.0, True, None])
def test_a_nonsense_saturation_in_the_record_is_a_miss(tmp_path, bad):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    cache_file(cfg).write_text(
        json.dumps({calibration_key(cfg): {"schema": SCHEMA, "saturation": bad}}),
        encoding="utf-8",
    )
    assert load_calibration(cfg) is None


def test_an_absent_cache_directory_is_a_miss_and_is_then_created(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path / "deep" / "nested"))
    assert cached_saturation(cfg) is None
    assert store_calibration(cfg, calibration_for(cfg, 4)) is not None
    forget_cached()
    assert cached_saturation(cfg) == 4


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the write bit")
def test_an_unwritable_cache_directory_falls_back_and_does_not_raise(tmp_path):
    ro = tmp_path / "readonly"
    ro.mkdir()
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
    cfg = RedactorConfig(model_cache_dir=str(ro))
    try:
        assert store_calibration(cfg, calibration_for(cfg, 6)) is None
        assert cached_saturation(cfg) is None
        assert cfg.core_budget().saturation == DEFAULT_SATURATION
    finally:
        ro.chmod(stat.S_IRWXU)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the read bit")
def test_an_unreadable_cache_file_is_a_miss(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    path = cache_file(cfg)
    store_calibration(cfg, calibration_for(cfg, 6))
    path.chmod(0)
    forget_cached()
    try:
        assert cached_saturation(cfg) is None
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_no_home_and_no_model_cache_dir_is_a_miss(monkeypatch):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.Path.home",
        lambda: (_ for _ in ()).throw(RuntimeError("no home")),
    )
    cfg = RedactorConfig()
    assert cache_dir(cfg) is None
    assert cache_file(cfg) is None
    assert cached_saturation(cfg) is None
    assert store_calibration(cfg, calibration_for(cfg)) is None


def test_storing_merges_rather_than_replaces(tmp_path, monkeypatch):
    """A shared model_cache_dir must accumulate one entry per machine."""
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    store_calibration(cfg, calibration_for(cfg, 4))
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.machine_fingerprint",
        lambda: dict(machine_fingerprint(), cpu="Second Machine"),
    )
    store_calibration(cfg, calibration_for(cfg, 16))
    raw = json.loads(cache_file(cfg).read_text(encoding="utf-8"))
    assert len(raw) == 2
    assert sorted(r["saturation"] for r in raw.values()) == [4, 16]


def test_storing_over_a_corrupt_file_still_works(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    cache_file(cfg).write_text("}{ not json", encoding="utf-8")
    assert store_calibration(cfg, calibration_for(cfg, 6)) is not None
    assert cached_saturation(cfg) == 6


def test_the_record_carries_the_evidence(tmp_path):
    """A number with no ramp behind it is not auditable."""
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    store_calibration(cfg, calibration_for(cfg, 5))
    record = load_calibration(cfg)
    assert record["saturation"] == 5
    assert [r["concurrency"] for r in record["ramp"]] == [1, 5]
    assert record["machine"]["usable_cpus"]
    assert record["model"]


def test_lookup_is_memoized_but_a_store_re_arms_it(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    assert cached_saturation(cfg) is None
    store_calibration(cfg, calibration_for(cfg, 7))
    # store_calibration drops the memo, so the fresh value is visible.
    assert cached_saturation(cfg) == 7


def test_memoized_lookup_does_not_re_read_the_file(tmp_path, monkeypatch):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    store_calibration(cfg, calibration_for(cfg, 7))
    forget_cached()
    assert cached_saturation(cfg) == 7
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.load_calibration",
        lambda _c: pytest.fail("cache file re-read after memoization"),
    )
    assert cached_saturation(cfg) == 7


def test_calibrate_writes_the_cache_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 5)
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    probe = FakeProbe({1: 6.0, 2: 11.0, 4: 20.0})
    result = calibrate_saturation(cfg, probe=probe, cache=True)
    assert result.saturation == 4
    assert cached_saturation(cfg) == 4


def test_calibrate_can_measure_without_storing(tmp_path, monkeypatch):
    monkeypatch.setattr("amex_pii_redactor.calibration.detect_cpus", lambda: 5)
    cfg = RedactorConfig(model_cache_dir=str(tmp_path))
    probe = FakeProbe({1: 6.0, 2: 11.0, 4: 20.0})
    calibrate_saturation(cfg, probe=probe, cache=False)
    assert cached_saturation(cfg) is None


# ------------------------------------------------------- wiring into the config


def test_auto_uses_the_calibrated_value(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path), cores=16, saturation="auto")
    store_calibration(cfg, calibration_for(cfg, 3))
    assert cfg.resolved_saturation() == 3
    assert cfg.core_budget().ml_concurrency == 3


def test_auto_falls_back_to_the_default_on_a_cold_machine(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path), cores=16, saturation="auto")
    assert cfg.resolved_saturation() is None
    assert cfg.core_budget().saturation == DEFAULT_SATURATION


def test_an_explicit_int_beats_any_cache(tmp_path):
    cfg = RedactorConfig(model_cache_dir=str(tmp_path), cores=16, saturation=2)
    store_calibration(
        RedactorConfig(model_cache_dir=str(tmp_path)), calibration_for(cfg, 32)
    )
    assert cfg.resolved_saturation() == 2
    assert cfg.core_budget().ml_concurrency == 2


def test_default_none_never_reads_the_cache(tmp_path, monkeypatch):
    """`saturation=None` is the documented default and must stay pure: no
    filesystem, no surprise change of behaviour on a calibrated box."""
    monkeypatch.setattr(
        "amex_pii_redactor.calibration.cached_saturation",
        lambda _c: pytest.fail("the default config read the calibration cache"),
    )
    cfg = RedactorConfig(model_cache_dir=str(tmp_path), cores=16)
    assert cfg.resolved_saturation() is None
    assert cfg.core_budget().saturation == DEFAULT_SATURATION


def test_nothing_in_the_library_runs_the_ramp(monkeypatch, tmp_path):
    """A calibration that fires inside CI is a flaky-timing generator."""
    import amex_pii_redactor.calibration as cal

    def explode(*_a, **_kw):
        pytest.fail("the ramp ran without being asked for")

    monkeypatch.setattr(cal, "_InferenceProbe", explode)
    monkeypatch.setattr(cal, "calibrate_saturation", explode)
    for saturation in (None, 4, "auto"):
        cfg = RedactorConfig(
            model_cache_dir=str(tmp_path), saturation=saturation, cores=2
        )
        cfg.core_budget()
        cfg.resolved_saturation()


@pytest.mark.parametrize("bad", ["Auto", "automatic", "", "8", "yes"])
def test_a_misspelled_auto_is_rejected_not_ignored(bad):
    with pytest.raises(ConfigError, match="saturation must be"):
        RedactorConfig(saturation=bad)


@pytest.mark.parametrize("bad", [True, False])
def test_a_bool_saturation_is_rejected(bad):
    """`True` is an `int` to Python and would silently mean 'one window'."""
    with pytest.raises(ConfigError, match="saturation must be"):
        RedactorConfig(saturation=bad)


def test_auto_is_picklable_and_fingerprints_distinctly():
    import pickle

    from amex_pii_redactor.cache import config_fingerprint

    auto = RedactorConfig(saturation="auto")
    assert pickle.loads(pickle.dumps(auto)) == auto
    assert config_fingerprint(auto) != config_fingerprint(RedactorConfig())
    assert config_fingerprint(auto) != config_fingerprint(RedactorConfig(saturation=8))
