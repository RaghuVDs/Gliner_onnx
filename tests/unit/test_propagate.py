"""A value identified once is the same value everywhere in the document.

Detection is per-occurrence; identity is not. The guards matter more than the
mechanism here, because the failure mode is redacting the document instead of
the data in it.
"""
from __future__ import annotations

import itertools

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.catalog.registry import SDE_REGISTRY
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.propagate import is_distinctive, propagate
from amex_pii_redactor.result import DetectionSource, Finding


def finding(sde_id, start, end, text, score=0.9, source=DetectionSource.ML):
    return Finding(
        sde_id=sde_id,
        mask=SDE_REGISTRY[sde_id].mask,
        start=start,
        end=end,
        score=score,
        source=source,
        matched_text=text,
    )


# ------------------------------------------------------------- distinctive


@pytest.mark.parametrize(
    "value",
    ["Marcus Whitfield", "Highsmith", "123-45-6789", "4111111111111111",
     "O'Rourke", "555-019-2831"],
)
def test_specific_values_are_worth_propagating(value):
    assert is_distinctive(value)


@pytest.mark.parametrize("value", ["08/28", "341", "1984", "US", "ab", "", "12"])
def test_generic_values_are_not(value):
    """`08/28` is exactly as much a card expiry as it is a fraction, and the
    document cannot tell you which. Propagating it would redact every date."""
    assert not is_distinctive(value)


# ------------------------------------------------------------- the mechanism


def test_a_second_occurrence_is_claimed():
    text = "Marcus Whitfield called. Later Marcus Whitfield paid."
    got = propagate(text, [finding("SDE_55", 0, 16, "Marcus Whitfield")])
    assert [(f.start, f.end) for f in got] == [(31, 47)]
    assert got[0].source is DetectionSource.PROPAGATED
    assert got[0].sde_id == "SDE_55"


def test_every_later_occurrence_is_claimed():
    text = "A Smith-Jones here. " * 6
    got = propagate(text, [finding("SDE_55", 2, 13, "Smith-Jones")])
    assert len(got) == 5


def test_an_already_covered_occurrence_is_not_duplicated():
    text = "Marcus Whitfield and Marcus Whitfield"
    found = [finding("SDE_55", 0, 16, "Marcus Whitfield"),
             finding("SDE_55", 21, 37, "Marcus Whitfield")]
    assert propagate(text, found) == []


def test_the_strongest_evidence_wins_the_label():
    """A value seen weakly and strongly propagates as the strong one."""
    text = "Vance Vance Vance"
    found = [finding("SDE_55", 0, 5, "Vance", score=0.4),
             finding("SDE_64", 6, 11, "Vance", score=0.9)]
    got = propagate(text, found)
    assert [f.sde_id for f in got] == ["SDE_64"]


# ---------------------------------------------------------------- the guards


def test_a_value_inside_a_longer_word_is_not_claimed():
    """`Vance` must not match inside `Vancouver`."""
    text = "Vance flew to Vancouver."
    assert propagate(text, [finding("SDE_55", 0, 5, "Vance")]) == []


def test_a_partial_word_at_either_end_is_not_claimed():
    text = "Ann here, and Anniversary there."
    assert propagate(text, [finding("SDE_55", 0, 3, "Ann")]) == []


def test_an_attribute_sde_does_not_propagate():
    """A date of birth is an attribute, not an identity.

    Two people share a birthday, so a later occurrence of the same date is not
    the same fact about the same person. Which SDEs qualify is read from the
    catalog's categories, so this follows the classification rather than a list.
    """
    assert not SDE_REGISTRY["SDE_40"].identity_bearing
    text = "born 1985-04-17 and shipped 1985-04-17"
    assert propagate(text, [finding("SDE_40", 5, 15, "1985-04-17")]) == []


def test_an_identity_sde_does_propagate():
    assert SDE_REGISTRY["SDE_55"].identity_bearing
    assert SDE_REGISTRY["SDE_11"].identity_bearing


def test_a_generic_value_does_not_propagate_even_from_an_identity_sde():
    text = "exp 08/28 and also 08/28"
    assert propagate(text, [finding("SDE_35", 4, 9, "08/28")]) == []


def test_a_different_field_name_blocks_propagation():
    """The adapter knows something the shared text does not.

    Identity is evidence about a *value*; a column name is evidence about an
    *occurrence*, and the more specific evidence wins. Without this, one
    routing number appearing in a quantity column redacts the quantity column
    -- which broke seven adapter tests when propagation first landed.
    """
    from amex_pii_redactor.recognizers.base import AmbientContext

    text = "021000021 and 021000021"
    ambient = AmbientContext(
        bounds=((0, 9), (14, 23)), texts=("routing_number", "qty")
    )
    found = [finding("SDE_02", 0, 9, "021000021")]
    assert propagate(text, found, ambient=ambient) == []


def test_the_same_field_name_still_propagates():
    from amex_pii_redactor.recognizers.base import AmbientContext

    text = "021000021 and 021000021"
    ambient = AmbientContext(
        bounds=((0, 9), (14, 23)), texts=("routing_number", "routing_number")
    )
    found = [finding("SDE_02", 0, 9, "021000021")]
    assert len(propagate(text, found, ambient=ambient)) == 1


def test_an_unnamed_occurrence_is_not_contradicted():
    """Only a disagreement blocks it. Silence is not disagreement."""
    from amex_pii_redactor.recognizers.base import AmbientContext

    text = "021000021 and 021000021"
    ambient = AmbientContext(bounds=((0, 9),), texts=("routing_number",))
    found = [finding("SDE_02", 0, 9, "021000021")]
    assert len(propagate(text, found, ambient=ambient)) == 1


def test_empty_inputs():
    assert propagate("", [finding("SDE_55", 0, 5, "Vance")]) == []
    assert propagate("some text", []) == []


def test_a_regex_special_value_is_matched_literally():
    """A found value goes straight into a pattern, so it must be escaped.

    The decoy is what makes this test mean anything: unescaped, the `.` in
    `mrs.vance` matches any character, so `mrsXvance` would be claimed too.
    """
    text = "mrs.vance here, mrs.vance again, and mrsXvance"
    got = propagate(text, [finding("SDE_55", 0, 9, "mrs.vance")])
    assert [t.matched_text for t in got] == ["mrs.vance"]
    assert "mrsXvance" not in [t.matched_text for t in got]


# ------------------------------------------------------------- through the engine


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def test_a_repeated_ssn_is_redacted_everywhere(redactor):
    """The pattern path finds all of these anyway; the point is that adding
    propagation does not change a document it already handled."""
    text = "ssn 452-11-3402 ... later 452-11-3402 ... and 452-11-3402"
    out = redactor.redact(text).redacted_text
    assert "452-11-3402" not in out


def test_propagation_can_be_turned_off(redactor):
    text = "Name: Ada Lovelace. Later Ada Lovelace called."
    on = redactor.redact(text).redacted_text
    with Redactor(RedactorConfig.pattern_only(propagate=False)) as off_r:
        off = off_r.redact(text).redacted_text
    assert "Ada Lovelace" not in on
    assert "Ada Lovelace" in off, "the second occurrence is what propagation adds"


def test_a_propagated_finding_is_labelled_as_such(redactor):
    text = "Name: Ada Lovelace. Later Ada Lovelace called."
    sources = {f.source for f in redactor.analyze(text)}
    assert DetectionSource.PROPAGATED in sources, (
        "the audit trail must show which occurrences were matched by identity"
    )


def test_findings_stay_sorted_and_disjoint(redactor):
    text = "Name: Ada Lovelace. " * 8
    findings = redactor.analyze(text)
    for a, b in itertools.pairwise(findings):
        assert a.end <= b.start
