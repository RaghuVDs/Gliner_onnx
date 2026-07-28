"""The one calibration test that drives real ONNX, and its budget.

Everything about the ramp's *logic* is pinned in `tests/unit/test_calibration.py`
against an injected probe, precisely so that CI does not run inference to test
control flow. What is left here is the part a fake cannot check: that the real
probe builds a session, that the window it scores is a legal one, and that
inferences really do run concurrently inside a rung.

It is deliberately tiny — one rung of two — because a calibration that fires
inside a test suite is a flaky-timing generator, and the fix for that is a
bounded ramp rather than a marker nobody remembers to apply.
"""
from __future__ import annotations

import time

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.calibration import (
    _InferenceProbe,
    cached_saturation,
    calibrate_saturation,
    forget_cached,
)

pytestmark = pytest.mark.model

#: One rung at 1 and one at 2, one round each: four inferences plus a warmup.
TINY = {"max_concurrency": 2, "rounds": 1}

#: Generous, because this asserts "bounded", not "fast on an idle box".
BUDGET_S = 60.0


@pytest.fixture
def cache_home(tmp_path, monkeypatch):
    """Redirect the calibration cache without setting ``model_cache_dir``.

    Setting `model_cache_dir` would be the obvious way to point the cache at a
    tmp directory, and it would also copy 197 MB of weights into it on the
    first `resolve_model_files` — per test.
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    forget_cached()
    yield tmp_path / "amex-pii-redactor"
    forget_cached()


@pytest.fixture(scope="module")
def probe():
    p = _InferenceProbe(RedactorConfig())
    yield p
    p.close()


def test_the_synthetic_window_is_a_legal_model_input(probe):
    """A window that overran the 512-token encoder limit would raise in
    `build_batch_inputs` rather than measure anything."""
    inputs = probe._inputs
    assert inputs["input_ids"].shape[0] == 1, "one window per run, never a batch"
    assert inputs["text_lengths"][0, 0] == probe.words
    assert inputs["input_ids"].shape[1] <= 512


def test_the_probe_window_matches_what_the_chunker_would_cut(probe):
    """The knee moves with the window size, so the probe's window has to be the
    one this config will actually issue — measured against the chunker itself,
    not against a constant that could drift away from it."""
    from amex_pii_redactor.ml import GlinerOnnxModel
    from amex_pii_redactor.ml.chunking import chunk_words

    model = GlinerOnnxModel(RedactorConfig())
    try:
        counts = [1] * 4000
        widths = [
            e - s
            for s, e in chunk_words(counts, model._budget, 24, None)
        ]
    finally:
        model.close()
    # One token per word here, so the chunker's widest window is the token
    # budget itself — and that is exactly what the probe sized itself to.
    assert probe.words == max(widths), (
        f"probe scores {probe.words}-word windows, the chunker cuts "
        f"{max(widths)}-word windows"
    )


def test_a_narrower_window_config_is_probed_narrower(cache_home):
    """`max_chunk_words=141` knees at 8 on the reference box where the default
    knees at 16, so the probe must not hand it the default's window."""
    narrow = _InferenceProbe(RedactorConfig(max_chunk_words=141))
    try:
        assert narrow.words == 141
    finally:
        narrow.close()


def test_the_probe_really_runs_concurrently(probe):
    """The rung assertion, against the real session: two threads on one session
    must overlap, or every rung above 1 is measuring serial execution."""
    wall, observed = probe.run(2, 6)
    assert observed == 2, "the probe never had two inferences in flight"
    assert wall > 0


def test_the_probe_reports_one_in_flight_at_concurrency_one(probe):
    _wall, observed = probe.run(1, 2)
    assert observed == 1


def test_a_bounded_ramp_produces_a_usable_number(cache_home):
    started = time.perf_counter()
    result = calibrate_saturation(cache=False, **TINY)
    elapsed = time.perf_counter() - started

    assert elapsed < BUDGET_S, f"a two-rung ramp took {elapsed:.1f}s"
    assert 1 <= result.saturation <= 2
    assert [r.concurrency for r in result.rungs] == [1, 2]
    for rung in result.rungs:
        assert rung.reached, f"rung {rung.concurrency} peaked at {rung.observed}"
        assert rung.throughput > 0
    assert "saturation" in result.table()


def test_a_calibrated_number_round_trips_through_the_cache(cache_home):
    """Measure, store, and have a fresh `saturation="auto"` config read it back
    — the whole invocation policy in one test."""
    config = RedactorConfig()
    result = calibrate_saturation(config, cache=True, **TINY)
    assert cached_saturation(config) == result.saturation
    auto = RedactorConfig(cores=8, saturation="auto")
    assert auto.resolved_saturation() == result.saturation
    assert auto.core_budget().ml_concurrency == min(8, result.saturation)


def test_the_cli_runs_and_reports(cache_home, capsys):
    from amex_pii_redactor.calibration import main

    code = main(["--max-concurrency", "2", "--rounds", "1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "saturation =" in out
    assert "saturation='auto'" in out
    assert (cache_home / "saturation.json").is_file()


def test_the_cli_can_measure_without_writing(cache_home, capsys):
    from amex_pii_redactor.calibration import cache_file, main

    assert main(["--max-concurrency", "1", "--rounds", "1", "--no-cache", "--json"]) == 0
    assert '"saturation"' in capsys.readouterr().out
    assert not cache_file(RedactorConfig()).exists()
