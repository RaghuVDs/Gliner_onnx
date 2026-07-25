"""Generic identifier shapes must not redact ordinary English.

SDE_07, SDE_23 and SDE_84 match any long alphanumeric run and require a context
word. That combination is unstable in prose: the context word satisfies the
requirement, and the surrounding long words satisfy the pattern — so the
recognizer redacts the sentence describing the identifier instead of the
identifier. Measured on the coverage corpus before the digit guard: 80 false
positives, including the recognizers' own context words.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.validators import contains_digit


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


# ------------------------------------------------------------- the predicate


@pytest.mark.parametrize(
    "text",
    ["GID-2295423", "USN-1882344", "AX7670432", "abd54beb34d4dcf43493a5698a5243d8",
     "MP37846930", "a1", "1", "token-9"],
)
def test_identifier_shapes_contain_a_digit(text):
    assert contains_digit(text)


@pytest.mark.parametrize(
    "text",
    ["merchant", "transaction", "settlement", "reference", "onboarding",
     "unusually", "mid-afternoon", "identity", "captured", "scanned",
     "National", "number", "", "-", "___"],
)
def test_words_do_not(text):
    assert not contains_digit(text)


def test_non_ascii_digits_count():
    """`str.isdigit` is Unicode-aware, and a fullwidth digit is still a digit."""
    assert contains_digit("ID１２３")


# ---------------------------------------------------- the regression itself


PROSE = [
    "Ticket queue depth was 411 at open and 911 by mid-afternoon, unusually high.",
    "The merchant reference was captured during onboarding and scanned again.",
    "Settlement and transaction totals reconciled against the reference file.",
    "National identity card processing continues for the remaining applicants.",
]


@pytest.mark.parametrize("text", PROSE)
def test_prose_near_a_context_word_is_left_alone(redactor, text):
    """These sentences contain the context words and nothing else. Every word
    in them used to be a candidate."""
    result = redactor.redact(text)
    assert result.redacted_text == text, [
        (f.sde_id, text[f.start:f.end]) for f in result.findings
    ]


@pytest.mark.parametrize(
    ("label", "value", "mask"),
    [
        ("national id", "GID-2295423", "<NATIONAL_ID>"),
        ("identity card", "USN-1882344", "<NATIONAL_ID>"),
        ("merchant id", "MRCH-88213004", "<REFERENCE_IDENTIFIER>"),
        ("reference number", "REF7741320099", "<REFERENCE_IDENTIFIER>"),
        ("session id", "1c64a510ef3de0a6de4f5d04f199a221", "<ONLINE_IDENTIFIER>"),
        ("cookie", "abd54beb34d4dcf43493a5698a5243d8", "<ONLINE_IDENTIFIER>"),
    ],
)
def test_real_identifiers_are_still_detected(redactor, label, value, mask):
    """The recall half: the guard must cost nothing."""
    out = redactor.redact(f"{label}: {value}").redacted_text
    assert value not in out
    assert mask in out


def test_an_all_letter_identifier_is_the_accepted_cost(redactor):
    """Documented gap.

    A token with no digit at all is indistinguishable from a word by shape
    alone, and every gold identifier measured has one. Stated here so the trade
    is explicit rather than discovered.
    """
    out = redactor.redact("merchant id: ABCDEFGHIJKL").redacted_text
    assert "ABCDEFGHIJKL" in out


def test_guid_needs_no_digit_guard(redactor):
    """The GUID shape is strong enough on its own and takes no context."""
    guid = "fd21bf4b-add6-a036-f788-f0dc0809bc51"
    assert guid not in redactor.redact(f"trace {guid} logged").redacted_text


def test_context_word_itself_is_never_the_finding(redactor):
    """`merchant` sitting beside `merchant id` was a 10x false positive."""
    text = "merchant id 88213004 for the merchant settlement batch"
    result = redactor.redact(text)
    for f in result.findings:
        assert text[f.start:f.end] != "merchant"
    assert "88213004" not in result.redacted_text
