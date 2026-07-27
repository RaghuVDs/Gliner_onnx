"""The widened separator run on the checksum-gated PAN arms, and its limits.

The user's phrasing was "it can be any special char". Four renderings were
reported; three are fixed here, one is refused, and the refusal is asserted
rather than described so that re-admitting it turns a test red.

The property being defended is not "the regex matches a pipe". It is:

- the widening is **additive** — every span found before is still found, at the
  same score, from the pattern that shipped before;
- it is confined to arms with a checksum, because a wrong join is a false
  positive with nothing behind it otherwise;
- the comma stays out, with the measurement that put it out;
- widening the class does not make the scan super-linear.
"""
from __future__ import annotations

import re

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.charset import (
    SEP_RUN,
    SEP_RUN_WIDE,
    SEPARATOR_CHARS,
    WIDE_SEPARATOR_CHARS,
    canonicalize_digits,
)
from amex_pii_redactor.recognizers.validators import is_amount_list, luhn


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _find(redactor, text):
    return [(f.sde_id, text[f.start:f.end]) for f in redactor.analyze(text)]


# ---------------- the renderings that were reported ----------------

AMEX = "378282246310005"

JOINED = [
    ("Amex card 3782 -- 822463 -- 10005", "3782 -- 822463 -- 10005"),
    ("Amex card 3782 | 822463 | 10005", "3782 | 822463 | 10005"),
    ("Amex card 3782~822463~10005", "3782~822463~10005"),
]


@pytest.mark.parametrize(("text", "span"), JOINED)
def test_a_group_separator_the_class_did_not_hold_now_joins(redactor, text, span):
    assert _find(redactor, text) == [("SDE_01", span)]
    assert canonicalize_digits(span, aggressive=True, wide=True) == AMEX


def test_the_double_hyphen_needed_the_bound_and_not_the_class(redactor):
    """` -- ` is space, hyphen, hyphen, space. Every one of those characters
    was already in `SEPARATOR_CHARS`; the run was bounded at three. Stating
    which half of the change each form needed is what stops the next person
    widening the class again to fix a length problem."""
    assert set(" -") <= SEPARATOR_CHARS
    assert SEP_RUN.endswith("{0,3}") and SEP_RUN_WIDE.endswith("{0,4}")


def test_the_forms_that_already_worked_still_work(redactor):
    """Checked before anything changed, so the widening is not credited with
    them. The ellipsis form goes through the dictation view, not this class."""
    for text, span in (
        ("Amex card 3782... 822463... 10005", "3782... 822463... 10005"),
        ("Amex card 3782 822463 10005", "3782 822463 10005"),
        ("Amex card 3782-822463-10005", "3782-822463-10005"),
        ("Amex card 378282246310005", "378282246310005"),
    ):
        assert _find(redactor, text) == [("SDE_01", span)], text


# ---------------- the comma, and why it is not here ----------------

def test_the_comma_is_not_a_group_separator(redactor):
    """`3782, 822463, 10005` was reported with the other three and is **not**
    fixed. It was implemented and then measured: in comma-delimited data the
    comma is the field delimiter, and joining across it merged adjacent columns
    into candidates that passed Luhn, won the overlap contest on span length,
    and thereby *deleted* the correct finding. `corpus_tabular.jsonl` lost
    eight true positives and gained eight false positives, among them
    `4063222519459677,584` (a PAN glued to the next column) and
    `533-7126,267-97-4646` (a phone tail glued to an SSN, reported as SDE_03).

    A checksum is not enough here: roughly one arbitrary sixteen-digit run in
    forty-six satisfies a real BIN, a real length and Luhn together, and a
    column boundary produces many more than forty-six candidates per file.
    """
    assert "," not in WIDE_SEPARATOR_CHARS
    # The class body, not the whole source -- `{0,4}` contains a comma itself.
    assert not re.compile(SEP_RUN_WIDE + "$").fullmatch(",")
    assert canonicalize_digits("3782,822463,10005", aggressive=True, wide=True) is None
    assert _find(redactor, "Amex card 3782, 822463, 10005") == []


def test_the_csv_shapes_the_comma_would_have_broken(redactor):
    """The two measured failures, as text. Both must stay clean."""
    row = "id,pan,seq\n7,4063222519459677,584\n"
    assert [f for f in _find(redactor, row)
            if f[1] != "4063222519459677"] == []
    row = "phone,ssn\n617-533-7126,267-97-4646\n"
    labels = {f[0] for f in _find(redactor, row)}
    assert "SDE_03" not in labels, "an SSN must not be reported as a card number"


# ---------------- the widening is additive ----------------

def test_the_shipped_pattern_is_still_pattern_zero(redactor):
    """The additivity argument, checked against the source rather than assumed.

    `_pan_patterns` returns the strict candidate first, unchanged, so every
    span found before this landed is still found at the same score and the
    wide pass can only add.
    """
    from amex_pii_redactor.recognizers.global_.payment_card import (
        _pan_candidate,
        _pan_patterns,
    )

    patterns = _pan_patterns()
    assert patterns[0].regex == _pan_candidate(aggressive=True)
    assert SEP_RUN in patterns[0].regex and SEP_RUN_WIDE not in patterns[0].regex
    assert SEP_RUN_WIDE in patterns[-1].regex


@pytest.mark.parametrize("recognizer_name", ["SsnShape", "ItinShape",
                                             "RoutingNumberShape", "PanShape"])
def test_no_context_only_arm_carries_the_wide_run(redactor, recognizer_name):
    """The rule the brief for this change turns on: a wrong join under a
    checksum is rejected; a wrong join under a context word is a finding."""
    for rec in redactor._recognizers:
        if recognizer_name in type(rec).__name__:
            assert rec.context_required, type(rec).__name__
            for pat in rec.patterns:
                assert SEP_RUN_WIDE not in pat.regex, type(rec).__name__


def test_the_wide_canonicalizer_is_opt_in():
    """`canonicalize_digits` must not drop the wide characters by default, or
    the confinement would be a property of the patterns alone."""
    assert canonicalize_digits("3782|822463|10005", aggressive=True) is None
    assert canonicalize_digits("3782|822463|10005", aggressive=True, wide=True) == AMEX


# ---------------- the amount-list guard ----------------

def test_a_column_of_money_is_not_a_card_number(redactor):
    """Found while measuring the widening, and pre-existing: the *shipped*
    `SEP_RUN` already joined this, because space, dot and slash were always in
    the class. It collapses to 19 digits beginning with 4 and passes Luhn, so
    the checksum does not reject it."""
    text = "Card batch 4 850.00 / 1 234.56 / 9 012.34 / 5 678.90 totals were checked."
    assert luhn(canonicalize_digits(
        "4 850.00 / 1 234.56 / 9 012.34 / 5", aggressive=True) or "0")
    assert _find(redactor, text) == []


@pytest.mark.parametrize("last", ["5 678.90", "6 678.90", "7 678.90", "8 678.90"])
def test_the_amount_guard_covers_the_shape_arm_and_not_only_the_checksum(
    redactor, last
):
    """The case no corpus contained, and the one that matters most.

    A money column that *fails* Luhn is invisible to the checksum arm and lands
    squarely on the shape arm, which is looking for exactly that. Measured with
    the guard on the checksum arms only: `... / 5 678.90` was clean and
    `... / 6 678.90` was reported as SDE_03 on a nineteen-digit run that is four
    currency amounts. The strong arm needs a wrong join to pass Luhn — one time
    in ten; the weak arm needs it to fail — the other nine. So the guard belongs
    on the shared path, and every parity is asserted rather than the one that
    happened to be tried.
    """
    text = f"Card batch 4 850.00 / 1 234.56 / 9 012.34 / {last} totals were checked."
    assert _find(redactor, text) == []


@pytest.mark.parametrize("raw", [
    "4 850.00 / 1 234.56 / 9 012.34 / 5",
    "1,240.55 | 1,318.02 | 1,441.19 | 1,502.33",
    "4,850.00",
])
def test_the_amount_guard_recognises_a_decimal_group(raw):
    assert is_amount_list(raw)


@pytest.mark.parametrize("raw", [
    "378282246310005", "3782 822463 10005", "3782-822463-10005",
    "3782... 822463... 10005", "3782 -- 822463 -- 10005", "3782~822463~10005",
    "4111 1111 1111 1111", "4111.1111.1111.1111",
])
def test_the_amount_guard_never_refuses_a_printed_card(raw, redactor):
    """A card is printed in groups of four, five or six — never two — so the
    guard cannot reach one. Asserted over every form the corpora contain."""
    assert not is_amount_list(raw)


# ---------------- cost ----------------

def test_the_wide_run_does_not_backtrack(redactor, assert_scales_linearly):
    """A bounded run over a class disjoint from every digit class leaves the
    engine nothing to split two ways. `assert_scales_linearly`, not a
    wall-clock budget — see `conftest`."""
    assert not (set("0123456789OoIlBSGZq") & WIDE_SEPARATOR_CHARS)
    assert_scales_linearly(
        lambda payload: redactor.analyze(payload),
        lambda n: "card " + ("3782 -- 822463 -- 1000" * (n // 22)),
    )


def test_separator_spam_between_card_context_does_not_backtrack(
    redactor, assert_scales_linearly
):
    """The adversarial shape for a widened class: nothing but separators."""
    assert_scales_linearly(
        lambda payload: redactor.analyze(payload),
        lambda n: "card 3" + ("~|.- " * (n // 5)),
    )
