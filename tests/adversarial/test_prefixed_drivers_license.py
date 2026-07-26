"""Adversarial tests for the `DL-` prefixed driver's licence arm (SDE_05).

The existing recognizer covers bare state shapes and requires a context word,
because `D2882096` on its own is indistinguishable from a part number. The
`DL-` prefix removes that ambiguity, so this arm takes no context — and the
whole risk of the change is therefore in what else `DL` followed by digits
could be.
"""
from __future__ import annotations

import time

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def found(redactor, text):
    return [(f.sde_id, text[f.start:f.end]) for f in redactor.redact(text).findings]


# ---------------- the leak this closed ----------------

#: Verbatim from the reference call transcript. Before this arm these went to
#: the model, which labelled them `USERNAME`, or were missed outright.
TRANSCRIPT_LICENCES = [
    "DL-83920194-OR", "DL-56473829-WA", "DL-90817263-TX",
    "DL-21436587-FL", "DL-97531864-AZ",
]


@pytest.mark.parametrize("value", TRANSCRIPT_LICENCES)
def test_prefixed_licences_are_redacted_as_drivers_licences(redactor, value):
    text = f"Driver's license number {value} is also logged."
    hits = found(redactor, text)
    assert ("SDE_05", value) in hits, hits


@pytest.mark.parametrize("value", TRANSCRIPT_LICENCES)
def test_no_context_word_is_needed(redactor, value):
    """The `DL-` prefix is the evidence; the sentence need not repeat it."""
    text = f"He read out {value} and then hung up."
    assert value not in redactor.redact(text).redacted_text


def test_the_whole_token_including_the_state_is_one_finding(redactor):
    """The bare-digit arm matches `83920194` and is the same SDE, hence the
    same P1 risk. Span length is what decides, so this is asserted after
    resolution rather than on the pattern."""
    text = "Driver's license DL-83920194-OR was verified."
    hits = [h for h in found(redactor, text) if h[0] == "SDE_05"]
    assert hits == [("SDE_05", "DL-83920194-OR")], hits


def test_the_state_suffix_is_optional(redactor):
    for text in ("licence DL-83920194 on file", "licence dl-83920194 on file"):
        assert "83920194" not in redactor.redact(text).redacted_text


@pytest.mark.parametrize("text", ["DL83920194 on file", "DL 83920194 on file"])
def test_the_hyphen_is_not_optional(redactor, text):
    """`DL` is Delta's IATA code, so `DL66778899` is a frequent-flyer number
    (SDE_68) at least as readily as a licence. The coverage corpus proved it:
    an earlier draft without this rule took three SDE_68 gold values.

    These forms are not abandoned -- they fall back to the context-required
    recognizer, which is the right gate for an ambiguous shape.
    """
    hits = [h for h in found(redactor, text) if h[0] == "SDE_05"]
    assert hits == [], hits


# ---------------- negatives ----------------

@pytest.mark.parametrize(
    "text",
    [
        # `DL` followed by too few digits is a tag, not a licence.
        "DL-2024 is the document library release tag for this quarter.",
        "The DL-99 connector shipped with the replacement chassis.",
        # `DL` inside a longer token.
        "Model MDL-83920194 is the part on the maintenance order.",
        "Handling code DLX-83920194 routes to the overflow queue.",
        # Ordinary prose containing the letters.
        "The download link expired, so please request a fresh one today.",
        "Deadline slipped again and the DL owner has not been reassigned.",
    ],
)
def test_near_misses_are_not_licences(redactor, text):
    hits = [h for h in found(redactor, text) if h[0] == "SDE_05"]
    assert hits == [], hits


def test_a_bad_state_suffix_does_not_swallow_the_number(redactor):
    """A rejected candidate must not delete the digits inside it.

    `finditer` resumes past a match its validator refused, so if the whole
    `DL-83920194-ZZ` token were matched and then rejected, nothing else would
    get a chance at it. The state group is optional in the pattern, so the
    shorter `DL-83920194` still matches.
    """
    text = "licence DL-83920194-ZZ on the form"
    assert "83920194" not in redactor.redact(text).redacted_text


# ---------------- offsets ----------------

@pytest.mark.parametrize(
    "text",
    ["licence DL-83920194-OR ok", "licence DL 56473829 ok",
     "licence\u200b DL-90817263-TX ok"],
)
def test_offsets_index_the_original_text(redactor, text):
    for f in redactor.redact(text).findings:
        assert text[f.start:f.end] == f.matched_text


def test_two_licences_on_one_line_are_both_found(redactor):
    text = "His licence is DL-83920194-OR and hers DL-56473829-WA."
    out = redactor.redact(text).redacted_text
    assert "DL-83920194-OR" not in out
    assert "DL-56473829-WA" not in out


# ---------------- ReDoS ceilings ----------------

@pytest.mark.parametrize(
    "text",
    [
        "DL-" + "9" * 400_000,                  # endless digits after a prefix
        "DL-9-" * 80_000,                       # endless prefixes
        ("DL-83920194-" * 40_000),              # repeated near-misses
        "licence " + "DL-8392019-" * 40_000,    # one digit short, repeated
    ],
)
def test_no_backtracking_blowup(redactor, text):
    """Note the digit in the repeated-prefix case.

    A hyphen-separated run of *letters only* (`DL-DL-DL-...`) is a quadratic
    input to `StreetAddressRecognizer`, which predates this arm and is pinned
    separately in `test_street_address_redos.py`. The digit keeps this test
    measuring these two patterns rather than that one.
    """
    t0 = time.perf_counter()
    redactor.redact(text)
    assert time.perf_counter() - t0 < 10.0
