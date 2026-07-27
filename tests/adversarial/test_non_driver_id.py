"""SDE_07 and the label a DMV prints on a card issued to someone who cannot drive.

`Non-Driver ID is NID-882019-CO` was reported as one of the leaked values, with
"no recognizer at all" beside it. That part of the report is wrong and the
distinction matters: `NationalIdRecognizer` exists, its pattern matches
`NID-882019-CO`, and `contains_digit` accepts it. The recognizer is
`context_required`, and none of its context words was the phrase the document
used — so the failure is a silent non-detection from a wording gap, not a
missing detector, and the fix is a context list rather than a new pattern.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.regions.us.passport_ids import NationalIdRecognizer


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def test_the_pattern_always_matched_the_reported_value():
    """The half of the report that was wrong, pinned so the next reader does
    not go looking for a recognizer that is already there."""
    rec = NationalIdRecognizer()
    matches = [m.group() for p in rec._compiled
               for m in p.finditer("Non-Driver ID is NID-882019-CO")]
    assert "NID-882019-CO" in matches


@pytest.mark.parametrize("text", [
    "Non-Driver ID is NID-882019-CO",
    "non driver id NID-882019-CO",
    "nondriver id NID-882019-CO",
    "NON-DRIVER ID: NID-882019-CO",
    "The non-driver license number is NID-882019-CO on the scan.",
    "Her state identification card reads NID-882019-CO in the corner.",
    "non_driver_id: NID-882019-CO",
])
def test_every_spelling_of_the_label_reaches_the_value(redactor, text):
    """`compile_context` joins a phrase's words with a bounded run of the
    separators real data uses, including none at all, so one catalog entry has
    to cover all of these — and a miss here is invisible in production."""
    out = redactor.redact(text).redacted_text
    assert "NID-882019-CO" not in out, out
    assert "SDE_07" in {f.sde_id for f in redactor.analyze(text)}


def test_the_wording_that_already_worked_still_does(redactor):
    for text in ("state id number NID-3780695 matched the address on file.",
                 "The identity card number is NID-2388725, per the document."):
        assert "SDE_07" in {f.sde_id for f in redactor.analyze(text)}


@pytest.mark.parametrize("text", [
    # `identification number` is two other elements' label and is deliberately
    # not a context word here; if it ever becomes one, these turn red.
    "Employee identification number 88192044 is on the badge.",
    "The employer identification number 31-8966233 was filed with the return.",
    # The label with no value beside it.
    "Non-driver id applications are processed by the branch office on Tuesdays.",
    "The non-driver license renewal window has not opened for this year yet.",
])
def test_the_new_wording_does_not_reach_another_elements_value(redactor, text):
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_07"] == []
