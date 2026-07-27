"""Why `555-019-2831` leaks, which is not the reason it was reported to.

The defect report says: "`555-019-2831` and `555-018-3721` leak; `415-555-2831`
and `212-867-5309` work. The recognizer rejects area code 555." It does not.
`NanpPhoneRecognizer` has no rule about area code 555 anywhere, and both
`555-867-5309` and `555-555-5555` are redacted today.

What rejects those two numbers is the **exchange**. A NANP central-office code
must begin 2-9, `019` and `018` begin with `0`, and `validate` refuses on
`digits[3] < "2"`. The controlled experiment is the one that settles it: the
same exchange under a different area code leaks in exactly the same way, and
area 555 with an ordinary exchange does not leak at all. The area code is not
the variable.

**Decision: the rejection stays, and it is the exchange rule that is being
kept.** Relaxing `digits[3] >= "2"` would weaken an existing validator, which
is out of scope for the change this file accompanies, and it is also the rule
doing the most work — it is what keeps `Suite 300, ext 0192831`, part numbers
and date-like runs out of SDE_82. The residual is honest and recorded in the
report: a phone number whose exchange is impossible is still somebody's phone
number as it was typed, exactly as an SSN with an impossible area is, and the
two-arm treatment that fixed the SSN would fix this too. It was not applied
here because the brief scoped the shape arms to PAN, SSN, ITIN and ABA, and
because `NNN-NNN-NNNN` near the word `call` is a far weaker shape than any of
those four: it has no checksum, no issuer table and no allocation table to act
as a value guard.

Note also that `555-019-2831` is not the reserved fictional form. NANP reserves
`555-0100`..`555-0199` — exchange **555**, line `01XX`, as in `212-555-0123` —
and that form is redacted today.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _phones(redactor, text):
    return [text[f.start:f.end] for f in redactor.analyze(text) if f.sde_id == "SDE_82"]


@pytest.mark.parametrize("number", ["555-867-5309", "555-555-5555", "555-234-1000",
                                    "(555) 867-5309", "1-555-867-5309"])
def test_area_code_555_is_not_rejected(redactor, number):
    """The report's premise, checked directly. If any of these ever stops
    being redacted, the premise becomes true and this file is out of date."""
    assert _phones(redactor, f"call {number}") == [number]


@pytest.mark.parametrize("number", ["555-019-2831", "555-018-3721"])
def test_the_two_reported_numbers_do_leak(redactor, number):
    assert _phones(redactor, f"call {number}") == []


@pytest.mark.parametrize(("area", "leaks"), [("555", True), ("415", True),
                                             ("212", True), ("800", True)])
def test_the_exchange_is_the_variable_and_the_area_code_is_not(redactor, area, leaks):
    """The controlled experiment. Exchange `019` leaks under every area code,
    so `555` cannot be what rejects it."""
    assert (_phones(redactor, f"call {area}-019-2831") == []) is leaks


@pytest.mark.parametrize("number", ["555-867-5309", "415-019-2831", "212-018-3721"])
def test_swapping_only_the_exchange_flips_the_answer(redactor, number):
    """Same statement from the other side: with a legal exchange the number is
    found whatever the area code, and with an illegal one it is not."""
    exchange_ok = number[4] >= "2"
    assert bool(_phones(redactor, f"call {number}")) is exchange_ok


def test_the_reserved_fictional_range_is_redacted(redactor):
    """`212-555-0123` is the form NANP actually reserves for fiction —
    exchange 555, line 01XX — and it is not what was reported."""
    assert _phones(redactor, "call 212-555-0123") == ["212-555-0123"]


def test_the_exchange_rule_is_still_doing_its_job(redactor):
    """What keeping the rejection buys. Each of these is a ten-digit run in a
    sentence carrying phone context, and none of them is a phone number."""
    for text in (
        "call log ref 300-019-2831 filed",
        "please call about part 415-012-3456 in the catalogue",
        "phone the depot about crate 212-011-9000",
    ):
        assert _phones(redactor, text) == [], text
