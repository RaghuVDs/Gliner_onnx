"""SDE_40: a date of birth has to be a day somebody could have been born on.

`Date of birth is 2099-01-01.` was reported as SDE_40 at 0.90. The recognizer
had no ``validate()`` at all, and the pattern cannot supply one: its month and
day are independent alternations, so it rejects `1984-13-45` (month 13, day 45)
and accepts `1900-02-29` and `02/30/1985`, which are equally not days.

Three properties, tested here and nowhere else:

- the calendar decides, which finishes the rejection the pattern started;
- a strictly future date is not a birth date;
- the age cap is deliberately loose — see
  :data:`~amex_pii_redactor.recognizers.validators.MAX_BIRTH_AGE_YEARS`.

Everything that reaches the wall clock is either injected (``today=``) or
computed relative to :func:`datetime.date.today`, so no assertion here goes
stale on a future run.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import normalize
from amex_pii_redactor.recognizers.base import STD_VIEW, ScanInput
from amex_pii_redactor.recognizers.global_ import DateOfBirthRecognizer
from amex_pii_redactor.recognizers.validators import (
    MAX_BIRTH_AGE_YEARS,
    birth_date_plausible,
    parse_date_readings,
)

#: A fixed clock for every validator-level assertion. Injected, so these stay
#: true forever rather than until the next leap year.
NOW = date(2026, 7, 27)


def spans(text: str) -> list[str]:
    rec = DateOfBirthRecognizer()
    scan = ScanInput({STD_VIEW: normalize(text)})
    return [text[f.start:f.end] for f in rec.analyze(scan)]


# ------------------------------------------------------------ the reported gap

def test_a_date_of_birth_in_the_future_is_not_a_date_of_birth():
    """The defect as reported."""
    assert spans("Date of birth is 2099-01-01.") == []
    assert spans("Date of birth is 1985-03-04.") == ["1985-03-04"]


def test_a_birth_date_one_day_in_the_future_is_rejected():
    """ISO form deliberately: it has one reading, so the clock is the only variable."""
    # DTZ011 waived twice: the recognizer's own clock is the local calendar
    # day, so the test has to ask the same question the code asks.
    tomorrow = (date.today() + timedelta(days=1)).isoformat()  # noqa: DTZ011
    today = date.today().isoformat()  # noqa: DTZ011
    assert spans(f"DOB: {tomorrow}") == []
    assert spans(f"DOB: {today}") == [today]  # a newborn has a date of birth


# ------------------------------------------------------------- the calendar

@pytest.mark.parametrize(
    "text,kept",
    [
        # Leap days: the 4-year rule, the 100-year exception, the 400-year
        # exception to the exception. All three, because a hand-rolled modulo
        # check gets exactly one of them wrong.
        ("DOB: 2024-02-29", True),    # divisible by 4
        ("DOB: 1900-02-29", False),   # divisible by 100, not a leap year
        ("DOB: 2000-02-29", True),    # divisible by 400, is a leap year
        ("DOB: 1996-02-29", True),
        ("DOB: 2023-02-29", False),
        # Days the month does not have.
        ("DOB: 02/30/1985", False),
        ("DOB: 1985-04-31", False),
        ("DOB: 1985-06-31", False),
        ("born on 31 April 1985", False),
        ("born on February 30, 1985", False),
        ("born on Feb 29, 1900", False),
        # ...and the ones it does.
        ("DOB: 1985-01-31", True),
        ("born on 30 April 1985", True),
        ("born on February 28, 1985", True),
    ],
)
def test_the_calendar_decides(text, kept):
    assert bool(spans(text)) is kept, text


def test_the_pattern_already_rejected_the_impossible_field():
    """Not a regression guard for new code -- a statement of what was already true.

    These never reached ``validate()`` and still do not. The validator exists
    because this list stops exactly where the pattern's field bounds do.
    """
    assert spans("DOB: 1984-13-45") == []
    assert spans("DOB: 0000-00-00") == []
    assert spans("DOB: 1899-05-05") == []   # year prefix is 19xx/20xx
    assert spans("DOB: 05/10/85") == []     # two-digit year is not a candidate


# ------------------------------------------------- the ambiguous numeric form

def test_both_readings_of_the_bare_numeric_form_are_tried():
    """`13/04/1985` is 13 April to most of the world and nothing at all in the US.

    The pattern accepts 1-31 in both positions precisely because the token does
    not say which convention wrote it, so the validator must not pick one.
    """
    assert spans("DOB: 13/04/1985") == ["13/04/1985"]   # only d/m/y is a real date
    assert spans("DOB: 04/13/1985") == ["04/13/1985"]   # only m/d/y is
    assert spans("DOB: 04/11/1985") == ["04/11/1985"]   # both are
    assert spans("DOB: 31/31/1985") == []               # neither is


def test_the_future_slack_the_ambiguity_buys_is_bounded_to_the_current_year():
    """The one place the loose reading admits a future date, stated exactly.

    Both readings share the 4-digit year, so a year after this one is future
    under *both* and is rejected. Inside the current year the two readings can
    disagree, and accepting on either lets a date up to eleven months ahead
    through. That is the price of not guessing a locale, it is bounded, and it
    is pinned here rather than left to be discovered.
    """
    # 6 May 2026 (d/m/y) is past on 7 May 2026; 5 June 2026 (m/d/y) is not.
    assert birth_date_plausible("06/05/2026", today=date(2026, 5, 7)) is True
    # Next year: both readings are future, so nothing rescues it.
    assert birth_date_plausible("06/05/2027", today=date(2026, 5, 7)) is False
    assert birth_date_plausible("11/12/2027", today=date(2026, 5, 7)) is False


# ------------------------------------------------------------- the age cap

def test_the_age_cap_is_loose_enough_to_be_inert_against_the_pattern():
    """The lower bound is chosen not to bite, and this says by how much.

    The date patterns floor the year at 1900. The oldest person ever verified
    reached 122; the cap is 130. On any clock before 2031 the cap therefore
    rejects no year the pattern can even produce, which is the whole argument
    for it being safe: it costs zero recall today and states the rule anyway.
    """
    assert MAX_BIRTH_AGE_YEARS >= 130
    oldest_reachable = date(1900, 1, 1)
    assert birth_date_plausible(oldest_reachable.isoformat(), today=date(2030, 12, 31))
    assert spans("DOB: 1900-01-01") == ["1900-01-01"]


def test_the_age_cap_does_bite_eventually():
    """It is a real rule, not decoration -- injected clock, so this is testable now."""
    assert birth_date_plausible("1900-01-01", today=date(2030, 1, 1)) is True
    assert birth_date_plausible("1900-01-01", today=date(2031, 1, 1)) is False
    assert birth_date_plausible("1901-01-01", today=date(2031, 1, 1)) is True


def test_the_cap_counts_whole_years_not_year_numbers():
    """Age is whole years lived, so the cap turns over on the birthday.

    Subtracting year numbers would make somebody born on 31 December a year
    older on 1 January, and the cap would bite up to twelve months early.
    """
    assert birth_date_plausible("1900-12-31", today=date(2031, 12, 30)) is True
    assert birth_date_plausible("1900-12-31", today=date(2031, 12, 31)) is False


# --------------------------------------------------- the parser, on its own

@pytest.mark.parametrize(
    "text,expected",
    [
        ("1985-03-04", (date(1985, 3, 4),)),
        ("1985-3-4", (date(1985, 3, 4),)),
        ("03/04/1985", (date(1985, 3, 4), date(1985, 4, 3))),
        ("03-04-1985", (date(1985, 3, 4), date(1985, 4, 3))),
        ("03.04.1985", (date(1985, 3, 4), date(1985, 4, 3))),
        ("11/11/1985", (date(1985, 11, 11),)),   # the two readings coincide
        ("13/04/1985", (date(1985, 4, 13),)),
        ("March 4, 1985", (date(1985, 3, 4),)),
        ("Mar 4 1985", (date(1985, 3, 4),)),
        ("sept 4, 1985", (date(1985, 9, 4),)),
        ("SEPTEMBER 4, 1985", (date(1985, 9, 4),)),
        ("4 March 1985", (date(1985, 3, 4),)),
        ("1985-02-30", ()),
        ("Smarch 4, 1985", ()),
        ("not a date", ()),
        ("", ()),
    ],
)
def test_parse_date_readings(text, expected):
    assert parse_date_readings(text) == expected


def test_the_parser_is_not_stricter_than_the_pattern_it_validates():
    """Every gold DOB spelling in the corpora must survive the parser.

    A parser that silently fails to recognise a form the pattern matches turns
    into a non-detection, which is the failure mode nothing else here would
    catch: the recognizer would simply stop reporting that spelling.
    """
    for text in (
        "06/18/1956", "02/24/1988", "09/03/1973", "01/18/1981", "1985-04-17",
        "November 3, 1989", "January 15, 2001", "April 18, 1953",
        "September 16, 2003", "4 March 1985", "05/10/2004",
    ):
        assert parse_date_readings(text), text
        assert birth_date_plausible(text, today=NOW) is True, text


def test_full_width_digits_reach_the_validator_intact():
    """`corpus_messy` writes DOBs with full-width digits; NFKC folds them.

    Asserted at the validator, because ``int()`` reads any Unicode decimal digit
    and a validator written with ``[0-9]`` would have been stricter than the
    ``\\d`` pattern that fed it.
    """
    assert parse_date_readings("１985-03-04") == (date(1985, 3, 4),)
    assert spans("DOB 05/10/２004") == ["05/10/２004"]


# ---------------------------------------------------------------- end to end

def test_end_to_end_through_the_engine():
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert r.redact("Date of birth is 1985-03-04.").redacted_text == (
            "Date of birth is <DATE_OF_BIRTH>."
        )
        # The accepted cost, stated as a test rather than left implicit: a
        # rejected date stays in the clear. See `birth_date_plausible`.
        assert r.redact("Date of birth is 2099-01-01.").redacted_text == (
            "Date of birth is 2099-01-01."
        )
