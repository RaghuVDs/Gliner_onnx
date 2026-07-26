"""The city-state-zip pattern must stay linear in the input length.

Found while writing ReDoS ceilings for the insurance and prefixed-licence
recognizers: both wanted a long hyphen-separated run as an adversarial input,
and both hung. The cause was neither of them.

`\\b[A-Z][A-Za-z.\\-]+...` is quadratic on a run of letters and hyphens.
Hyphens are non-word characters, so `\\b` matches before *every* letter, and at
each of those start positions the unbounded `+` consumes the rest of the run
and backtracks it one character at a time looking for the comma that never
comes. `"A-" * 200_000` took over ten minutes through the pipeline.

The existing ReDoS tests could not have caught it: they use digit runs
(`"9" * 1_000_000`) and single-token letter runs (`"A" * 200_000`), and neither
produces the repeated word boundary the blowup needs. A run of `A` has exactly
one `\\b` at its start, which is why it is fast and `A-A-A-...` is not.
"""
from __future__ import annotations

import time

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.regions.us import StreetAddressRecognizer


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.mark.parametrize(
    "text",
    [
        "A-" * 200_000,                       # the shape that hung
        "address " + "A-" * 200_000,          # with the context word present
        "Aa.-" * 100_000,                     # dots as well as hyphens
        "Xy-" * 130_000 + ", ZZ 1234",        # a near-miss tail to chase
        " ".join(["Abc"] * 100_000),          # word boundaries via spaces
    ],
)
def test_no_quadratic_blowup(redactor, text):
    t0 = time.perf_counter()
    redactor.redact(text)
    assert time.perf_counter() - t0 < 10.0


def test_the_scaling_is_linear_not_quadratic():
    """A ratio test, because a wall-clock ceiling alone would pass at 4x too.

    Doubling the input must roughly double the time. Before the bound it
    quadrupled: 0.078s, 0.290s, 1.146s, 5.369s across these four sizes.
    The threshold is loose because this runs on shared CI hardware; the
    behaviour it separates differs by two orders of magnitude, not by 20%.
    """
    rec = StreetAddressRecognizer()
    pat = rec._compiled[1]  # the city-state-zip pattern
    timings = []
    for n in (8_000, 16_000, 32_000):
        text = "A-" * n
        t0 = time.perf_counter()
        pat.search(text)
        timings.append(time.perf_counter() - t0)
    slowest_ratio = max(timings[1] / max(timings[0], 1e-6),
                        timings[2] / max(timings[1], 1e-6))
    assert slowest_ratio < 3.0, f"scaling looks super-linear: {timings}"


# ---------------- the bound must not change what matches ----------------

@pytest.mark.parametrize(
    "text",
    [
        "Phoenix, AZ 85001",
        "New York, NY 10001-1234",
        "Winston-Salem, NC 27101",
        "St. Louis, MO 63101",
        "Rancho Santa Margarita, CA 92688",
        "San Luis Obispo, CA 93401",
        "Ship to Phoenix, AZ 85001 by Friday.",
    ],
)
def test_real_city_state_zip_still_matches(redactor, text):
    assert "SDE_80" in {f.sde_id for f in redactor.analyze(text)}, text


def test_the_bound_is_past_the_longest_real_place_name():
    """`Winchester-on-the-Severn` is 24 characters; the bound is 30."""
    rec = StreetAddressRecognizer()
    text = "Winchester-on-the-Severn, MD 21146"
    assert [m.group() for m in rec._compiled[1].finditer(text)] == [text]
