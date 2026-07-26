"""Adversarial tests for the insurance policy recognizer (SDE_56).

This is the weakest shape added in this pass, so most of what is below is
negative. The failure it is written against is the one this codebase has fought
repeatedly: a generic token pattern plus a common context word redacts the
*sentence describing* the identifier rather than the identifier, and the
recognizer's own context words are long words sitting next to themselves.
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

@pytest.mark.parametrize(
    ("text", "value"),
    [
        # Verbatim from the reference call transcript.
        ("I'd like to link my WellPoint Healthcare policy number INS-POL-881920-A.",
         "INS-POL-881920-A"),
        ("Policy number INS-POL-881920-A is active.", "INS-POL-881920-A"),
        ("The insurance policy POL-2026-4471 covers the trip.", "POL-2026-4471"),
        ("policy no WPH00477120 was quoted by the carrier.", "WPH00477120"),
        ("Certificate number HLTH-88192-B is on the benefits record.",
         "HLTH-88192-B"),
    ],
)
def test_policy_numbers_are_redacted(redactor, text, value):
    out = redactor.redact(text).redacted_text
    assert value not in out, out


def test_the_policy_number_is_the_finding_not_the_sentence(redactor):
    text = "Policy number INS-POL-881920-A is active on the insurance record."
    hits = found(redactor, text)
    assert [v for _, v in hits] == ["INS-POL-881920-A"], hits


# ---------------- most of this file: negatives ----------------

@pytest.mark.parametrize(
    "text",
    [
        # The context words in ordinary prose, with nothing to find.
        "Our refund policy changed in March and the insurance team was told.",
        "The policy number has not been issued yet; the insurer will confirm.",
        "Insurance policy documentation is filed with the policyholder record.",
        "Group number assignments are handled by benefits, not by the helpdesk.",
        "The certificate number field on the form was left blank by the branch.",
        "Coverage number lookups now go through the self-service portal instead.",
        # The token guard: hyphenated English has no digit.
        "Policy number review is a mid-afternoon, follow-up-style task.",
        "policy no double-check on the co-payment write-off was completed.",
        # The letter guard: a date beside a policy context word.
        "Policy number effective 2026-07-24 and reviewed 2026-08-01 as usual.",
        "insurance policy dated 03-14-2026 was superseded the following week.",
        "policy id ranges 100-200 and 300-400 are reserved for the pilot.",
        # No context word at all.
        "Reference INS-POL-881920-A appeared in the unrelated shipping manifest.",
        "Part number SKU-8ZZ463-14 shipped with the replacement 4R3-99201-B.",
    ],
)
def test_prose_and_near_misses_are_not_policy_numbers(redactor, text):
    hits = [h for h in found(redactor, text) if h[0] == "SDE_56"]
    assert hits == [], hits


def test_context_word_itself_is_never_the_finding(redactor):
    """`policyholder` sitting beside `policy number` is the `merchant` bug."""
    text = "policy number INS-POL-881920-A for the policyholder certificate file"
    for sde, value in found(redactor, text):
        if sde == "SDE_56":
            assert value == "INS-POL-881920-A"


def test_an_all_digit_policy_number_is_the_accepted_cost(redactor):
    """Documented gap, pinned rather than discovered.

    A 6-14 digit run promoted by a context word is exactly the shape that put
    80 false positives on the coverage corpus. Requiring a letter is the price.
    """
    text = "policy number 8819204 on the benefits record"
    assert "8819204" in redactor.redact(text).redacted_text


# ---------------- offsets ----------------

@pytest.mark.parametrize(
    "text",
    ["policy number INS-POL-881920-A ok", "insurer POL-2026-4471 ok",
     "policy no\u200b WPH00477120 ok"],
)
def test_offsets_index_the_original_text(redactor, text):
    for f in redactor.redact(text).findings:
        assert text[f.start:f.end] == f.matched_text


# ---------------- ReDoS ceilings ----------------

@pytest.mark.parametrize(
    "text",
    [
        "policy number " + "A1-" * 130_000,          # endless hyphen groups
        "policy number " + "A1" * 200_000,           # one enormous alnum run
        "policy number " + "AB-12-CD-34-" * 50_000,  # repeated near-misses
        "policy number " + "-" * 400_000,            # nothing but separators
        "policy number " + "POL" + "9" * 200_000,    # a prefix then endless digits
    ],
)
def test_no_backtracking_blowup(redactor, text):
    """Note the digits in the hyphen-run case.

    A hyphen-separated run of *letters only* (`A-A-A-...`) is a quadratic
    input to `StreetAddressRecognizer`, which predates this recognizer and is
    pinned separately in `test_street_address_redos.py`. Keeping a digit in
    each group here means this test measures these two patterns rather than
    that one.
    """
    t0 = time.perf_counter()
    redactor.redact(text)
    assert time.perf_counter() - t0 < 10.0
