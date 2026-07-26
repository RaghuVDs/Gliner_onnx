"""Two SDEs the model kept missing, moved onto the pattern path.

`SDE_83` (travel record locator) and `SDE_64` (mother's maiden name) were both
ML-only and both scored 6 of 9 values actually redacted. Neither is hard to
match once the context is used: a PNR is six mixed alphanumerics beside the
words "record locator", and a maiden name is a capitalised word beside the
phrase itself.

Because both patterns are weak on their own, the tests below spend most of
their weight on what must *not* match.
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


def found(redactor, text: str, sde: str) -> list[str]:
    return [text[f.start:f.end] for f in redactor.analyze(text) if f.sde_id == sde]


# ------------------------------------------------- SDE_83 record locator


@pytest.mark.parametrize(
    "text",
    [
        "The record locator XR7QP2 covers both legs of the trip.",
        "Booking reference MN3VD7 was cancelled and rebooked.",
        "Ticket record K2LPX9 shows the fare difference.",
        "PNR: AB12CD",
        "reservation code 7QP2XR for the return",
        "Confirmation number QZ4T8M issued at check-in.",
        "itinerary H3KP9L attached",
    ],
)
def test_locators_beside_their_context_are_found(redactor, text):
    assert len(found(redactor, text, "SDE_83")) == 1, text


@pytest.mark.parametrize(
    "text",
    [
        "Status code ABCDEF logged at the gateway.",   # six letters, no digit
        "record locator ABCDEF missing",               # ditto, with context
        "Batch 123456 completed.",                     # six digits, no letter
        "record locator 123456 missing",               # ditto, with context
        "The locator was not recorded anywhere.",      # context, no candidate
        "Order XR7QP2 shipped Tuesday.",               # candidate, no context
        "Shipment XR7QP29 tracked.",                   # seven characters
        "Ref XR7QP for the leg.",                      # five characters
    ],
)
def test_a_six_character_token_is_not_a_locator_on_its_own(redactor, text):
    assert found(redactor, text, "SDE_83") == [], text


def test_a_locator_must_mix_letters_and_digits(redactor):
    """Six letters is a word in caps; six digits is a number. Only the mix is
    a locator, and every one in the corpus mixes them."""
    assert found(redactor, "record locator AB12CD here", "SDE_83") == ["AB12CD"]
    assert found(redactor, "record locator ABCDEF here", "SDE_83") == []
    assert found(redactor, "record locator 123456 here", "SDE_83") == []


# ------------------------------------------------- SDE_64 maiden name


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("She gave her mother's maiden name as Abernathy to verify.", "Abernathy"),
        ("The maiden name on the profile reads Kowalczyk, not the married one.", "Kowalczyk"),
        ("Verification used the mother's maiden name, Delgado, and it matched.", "Delgado"),
        ("maiden name was O'Rourke on file", "O'Rourke"),
        ("mothers maiden name is Nakamura", "Nakamura"),
        ("maiden name: Bergstrom", "Bergstrom"),
    ],
)
def test_maiden_names_are_found_however_the_sentence_runs(redactor, text, expected):
    """The phrase is rarely adjacent to its value in real case notes."""
    assert expected not in redactor.redact(text).redacted_text


@pytest.mark.parametrize(
    "text",
    [
        "The maiden name field in Salesforce was empty.",
        "We could not confirm the maiden name at all.",
        "maiden name unknown",
        "maiden name is not recorded",
        "The maiden voyage was in Southampton.",
    ],
)
def test_the_phrase_alone_does_not_redact_the_next_capitalised_word(redactor, text):
    """The failure mode this pattern invites.

    `maiden name` plus any capitalised word within reach would have caught
    `Salesforce`; the connector list and a case-sensitive capital are what stop
    it. IGNORECASE on the pattern made `[A-Z]` match `empty` until the guard
    was scoped with `(?-i:)`.
    """
    assert redactor.redact(text).redacted_text == text


def test_the_value_is_the_name_and_not_the_phrase(redactor):
    text = "mother's maiden name as Abernathy"
    out = redactor.redact(text).redacted_text
    assert out.startswith("mother's maiden name as ")
    assert "Abernathy" not in out


# ------------------------------------------------------------------- ReDoS


@pytest.mark.parametrize(
    "text",
    [
        "maiden name" + " " * 50_000,
        "maiden name" + "a" * 50_000,
        "maiden name as " + "A" * 50_000,
        "maiden name, " * 10_000,
        "record locator " + "AB12CD " * 10_000,
        "record locator " + "A" * 50_000,
    ],
)
def test_bounded_runs_cannot_backtrack_catastrophically(redactor, text):
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0


def test_the_scan_scales_linearly_on_adversarial_input(redactor, assert_scales_linearly):
    """The load-independent half of the ReDoS guard.

    The absolute budgets above answer "did this hang"; they are generous
    because a busy CI box is not a slow regex. This answers the actual
    question: doubling adversarial input must not multiply the time by more
    than a small factor.
    """
    assert_scales_linearly(
        redactor.analyze, lambda n: "maiden name as " + "A" * n
    )
