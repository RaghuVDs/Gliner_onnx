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


# ------------------------- the words of a value in plain text: measured, refused
#
# `restated` searches for one word of a confirmed value, because a spelled-out
# run is one word by construction and `E-L-E-A-N-O-R` is half of `Eleanor Vance`
# and appears nowhere alone. Doing the same *in plain text* — so that the bare
# `Vance` on the same line is claimed too — was measured and rejected.
#
# Two purpose-built sets, because the labeled corpora cannot answer this: their
# gold names are `Whitfield`, `Duarte`, `Adeyemi`, none of which recurs as an
# ordinary word, so all ten corpora move by (0, 0, 0) either way. That is a
# property of the fixtures, not evidence about the design.
#
#   gain: 10 documents with a bare surname after a confirmed full name
#         2/10 masked -> 10/10 masked            (+8)
#   cost: 22 documents whose identity's words are ordinary English
#         1 over-redaction -> 30                 (+29)
#
# and the 29 are not cosmetic. `Mild` and `Persistent` masked as health
# information, `Mobility` likewise, `scan` from `retina scan` masked in
# `scan the signed form`, `Sandy` as a security answer, and `Mark`, `Green`,
# `April`, `Frank`, `Faith`, `Long`, `Rich`, `Dawn`, `Sharp`, `Bill`, `Baker`,
# `Rose`, `Cook`, `Hope`, `Wells`, `Holly`, `Winter`, `Victor`, `Price`, `Jean`,
# `Banks`, `Rivers`, `Miller` as person names. That is a redacted document
# rather than redacted data, which is the exact failure `propagate`'s
# distinctiveness guard exists to prevent.
#
# No structural rule separates the two sets. Length does not: `Brody` (5) and
# `Chen` (4) are names, `Persistent` (10) and `Logistics` (9) are not. Position
# does not: `Green`, `Miller`, `Baker`, `Cook`, `Wells`, `Winter`, `Price` and
# `Banks` are all surnames *and* ordinary words. What would separate them is
# context around the occurrence — which is a detector, not propagation, and a
# detector is the thing this design deliberately does not add.
#
# So plain-text word propagation stays out, and the two tests below are the
# cost pinned rather than left to be rediscovered: the first fails if someone
# widens `propagate` without re-measuring, the second states the gap that
# leaves.

#: A confirmed identity whose words are ordinary English, and an ordinary use of
#: one of them in the same document. Every one of these is masked if the words of
#: a value propagate in plain text.
ORDINARY_WORDS_OF_A_NAME = [
    ("SDE_55", "Mark Green", "Mark the file Green when the dispute closes."),
    ("SDE_55", "April Rivers", "Statement cycle closes in April."),
    ("SDE_55", "Frank Miller", "Frank discussion with the Miller team followed."),
    ("SDE_55", "Faith Long", "Faith in the process is Long overdue."),
    ("SDE_55", "Rose Cook", "Rates Rose and the Cook was paid."),
    ("SDE_55", "Holly Winter", "Holly wreaths arrive each Winter."),
    ("SDE_25", "Mild Persistent Asthma", "Mild delays were Persistent through Q3."),
    ("SDE_25", "Lumbar Mobility Strain", "Mobility puts Strain on the ledger."),
    ("SDE_13", "retina scan", "We will scan the signed form."),
    ("SDE_49", "Northwind Logistics", "Reverse Logistics is another team."),
    ("SDE_49", "Halcyon Dental Group", "The Dental waiting Group meets Fridays."),
]


@pytest.mark.parametrize(("sde_id", "value", "prose"), ORDINARY_WORDS_OF_A_NAME)
def test_a_word_of_a_confirmed_value_does_not_propagate_in_plain_text(
    sde_id, value, prose
):
    """The cost of the rejected design, one document at a time.

    Every `prose` here uses an ordinary English word that is also a word of the
    identity in front of it, and every one of them is masked if `propagate`
    decomposes a value into its words. It does not, so nothing here is claimed.
    """
    text = f"{value}. {prose}"
    assert propagate(text, [finding(sde_id, 0, len(value), value)]) == []


def test_the_bare_surname_of_a_confirmed_name_is_a_documented_gap():
    """`Vance` on its own survives, and that is the measured trade.

    The finding covered the bigram `Eleanor Vance`; the later bare surname is a
    separate occurrence and no detector claimed it. Claiming it means claiming
    `Miller`, `Baker` and `Winter` too — see the note above. The *spelled*
    restatements on the same line are closed, because a run of single letters is
    not something an ordinary word does.
    """
    text = "it's Eleanor Vance. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E."
    assert propagate(text, [finding("SDE_55", 5, 18, "Eleanor Vance")]) == []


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
