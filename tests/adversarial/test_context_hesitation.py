"""A speaker who stalls before reading a value must not lose the redaction.

    And my Social Security is... hang on, let me grab my wallet... okay,
    it's 000-12-3401.

leaked, from a real 30 KB call-centre document. `My Social Security is
000-12-3401` does not. The words are the same; the hesitation is the whole
difference, and the arm it defeats is `SsnShapeRecognizer` — the half of the
SSN pair with no checksum behind it, which fires *only* when context is present.

Everything here is about the distance rule in `recognizers/context.py`, so it
applies to all twenty `context_required` recognizers at once. The refusals are
as load-bearing as the recoveries: a rule that let a context word reach across
a real sentence would turn every one of those arms loose on ordinary numbers.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.context import BRIDGE_REACH

TRANSCRIPT = (
    "And my Social Security is... hang on, let me grab my wallet... okay, "
    "it's 000-12-3401."
)


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def spans(redactor, text: str, sde_id: str) -> list[str]:
    return [text[f.start:f.end] for f in redactor.analyze(text) if f.sde_id == sde_id]


# --------------------------------------------------------------- the defect

def test_the_transcript_that_leaked(redactor):
    assert spans(redactor, TRANSCRIPT, "SDE_11") == ["000-12-3401"]


def test_the_adjacent_form_still_works(redactor):
    """The control. If this ever fails the recovery above means nothing."""
    assert spans(redactor, "My Social Security is 000-12-3401.", "SDE_11") == [
        "000-12-3401"
    ]


def test_the_transcript_is_redacted_not_merely_found(redactor):
    assert "000-12-3401" not in redactor.redact(TRANSCRIPT).redacted_text


@pytest.mark.parametrize(
    "stall",
    [
        "... ",
        "... um... ",
        "... hold on... ",
        ", uh, hold on, that is ",
        "... hold on... one second... let me see... it's ",
        "... hang on, let me grab my wallet... okay, it's ",
        "... hold on... okay... it's ",
        # a transcript wraps a spoken sentence mid-hesitation
        "... hold on...\none second... let me see... it's ",
    ],
)
def test_a_stall_does_not_move_the_value_out_of_reach(redactor, stall):
    text = f"The member's social security number is{stall}000-12-3403."
    assert spans(redactor, text, "SDE_11") == ["000-12-3403"]


#: One real case per `context_required` recognizer: a value that arm accepts,
#: its own context word, and a stall long enough that the ordinary window
#: cannot reach across it. Values are read off the recognizers themselves over
#: the labeled corpora rather than invented, so each one is a shape that arm
#: really fires on.
_STALL = "... hold on... one second... let me see... it's "

_EVERY_REQUIRED_RECOGNIZER = [
    ("SDE_83", "record locator", "XR7QP2"),
    ("SDE_01", "card number", "3787-000000-00010"),
    ("SDE_03", "card number", "4000-1234-5678-9010"),
    ("SDE_02", "iban", "US33CHEM00000012345678"),
    ("SDE_36", "cvv", "5300"),
    ("SDE_84", "merchant id", "MID-4471902"),
    ("SDE_23", "session id", "a4f9c2e8b7d10356"),
    ("SDE_48", "employee id", "E4471902"),
    ("SDE_62", "membership rewards", "021000022"),
    ("SDE_68", "frequent flyer", "AA4471902"),
    ("SDE_40", "dob", "06/18/1956"),
    ("SDE_56", "policy number", "AB736885"),
    ("SDE_11", "ssn", "000-12-3403"),
    ("SDE_02", "routing number", "021000022"),
    ("SDE_02", "account number", "65556727487"),
    ("SDE_05", "driver's license", "D1447190"),
    ("SDE_08", "passport", "487440021"),
    ("SDE_06", "green card", "LIN8067668975"),
    ("SDE_07", "national id", "NID-44719021"),
    ("SDE_81", "itin", "900-12-3404"),
]


@pytest.mark.parametrize(("sde_id", "phrase", "value"), _EVERY_REQUIRED_RECOGNIZER)
def test_every_context_required_recognizer_survives_a_stall(
    redactor, sde_id, phrase, value
):
    """The blast radius, stated as a test rather than as a claim.

    The change is to `has_context`, the distance half of the context-scoring
    path, so it reaches every arm that requires context — and the arms it
    reaches are the ones with no validator behind them: with the context
    requirement lifted, `BankAccountRecognizer` and `NationalIdRecognizer`
    alone match over 1,800 raw shapes each across the labeled corpora. The
    window is the only thing holding them off ordinary numbers.

    Each recognizer is asserted to find its own value
    adjacent *and* behind the stall — the adjacent half is what makes a
    failure here readable as a regression rather than as a bad example.
    """
    adjacent = f"The {phrase} is {value}."
    assert value in spans(redactor, adjacent, sde_id), "adjacent case is broken"
    stalled = f"The {phrase} is{_STALL}{value}."
    assert value in spans(redactor, stalled, sde_id)


# --------------------------------------------------------------- refusals
#
# What the bridge must not cross. Each of these is a shape the naive fixes do
# cross; the numbers are in the commit message.

#: (sde, value, refused, recovered). Both halves put the *same value* the same
#: sort of distance from the same context word, and only the gap differs. The
#: recovered half is what makes each refusal evidence rather than an assertion
#: that a sentence happens to be too long: without it, a refusal proves only
#: that the ordinary window did not reach.
_REFUSED_AND_RECOVERED = [
    # The shape the brief names: a context word, a sentence about something
    # else, and a number belonging to the something else.
    (
        "SDE_02", "021000022",
        ("The routing number checked out. The technician replaced the "
         "compressor and the invoice came to 021000022 on the meter."),
        ("The routing number is... hold on... one second... let me see... "
         "it's 021000022 on the meter."),
    ),
    # The same sentence *ending* in a hesitation. A rule that discounted only
    # the filler run adjacent to the value crosses this, because the sentence
    # in front of the `— um —` is never examined: 4,938 new findings over the
    # generated negatives, against 0 for requiring the whole gap to be filler.
    (
        "SDE_02", "US33CHEM00000012345678",
        ("Iban. The engineer replaced the compressor, and — um — "
         "US33CHEM00000012345678 was the reference."),
        ("Iban is... hold on... one second... let me check... it's "
         "US33CHEM00000012345678 was the reference."),
    ),
    (
        "SDE_11", "000-12-3403",
        ("The ssn on the file was verified on Tuesday afternoon. Crate "
         "000-12-3403 was logged by the courier."),
        ("The ssn is... hold on... one second... let me see... "
         "it's 000-12-3403 for the courier."),
    ),
    (
        "SDE_08", "487440021",
        ("The passport was returned to the member and the folder was refiled "
         "in the cabinet. Crate 487440021 was logged."),
        ("The passport is... hold on... one second... let me see... it's "
         "487440021 in the cabinet."),
    ),
    # The rejected design, pinned. A general `let me <any four words>` recovers
    # not one gold value more and doubles the new findings, and these are the
    # sentences it fails: it cannot tell `let me grab my wallet`, where the
    # caller is fetching the thing the number is written on, from `let me check
    # the invoice total`, where the number that follows belongs to the invoice.
    # The closed set names objects a caller holds, never objects that carry a
    # number of their own.
    (
        "SDE_56", "AB736885",
        ("The policy number, let me read the invoice total off the receipt, "
         "AB736885 even."),
        ("The policy number, hang on, let me grab my wallet, okay, it's "
         "AB736885 even."),
    ),
    (
        "SDE_56", "AB736885",
        ("The policy number... um... hold on... let me check the invoice "
         "total, AB736885 even."),
        ("The policy number... um... hold on... let me grab my wallet, it's "
         "AB736885 even."),
    ),
    (
        "SDE_02", "65556727487",
        ("The account number... um... hold on... let me transfer you to "
         "billing, 65556727487 even."),
        ("The account number... um... hold on... let me get my statement, "
         "it's 65556727487 even."),
    ),
]


@pytest.mark.parametrize(
    ("sde_id", "value", "refused", "recovered"), _REFUSED_AND_RECOVERED
)
def test_a_real_sentence_is_not_a_hesitation(
    redactor, sde_id, value, refused, recovered
):
    assert spans(redactor, refused, sde_id) == []
    assert spans(redactor, recovered, sde_id) == [value]


@pytest.mark.parametrize(
    "text",
    [
        # A bare full stop is a sentence boundary, not a pause mark, so the
        # bridge cannot be entered at all.
        ("The ssn on the account file was verified on Tuesday afternoon. "
         "Crate 000-12-3403 was filed."),
        # A blank line is a paragraph break, and a transcript's next speaker
        # turn opens with a timestamp. The bridge crosses one newline, never two.
        ("The passport was returned to the member.\n\n... hold on... one "
         "second... it's 487440021 on the crate."),
    ],
)
def test_a_sentence_boundary_is_not_crossed(redactor, text):
    assert redactor.analyze(text) == []


def test_a_label_already_at_the_edge_still_falls_out(redactor):
    """The cost of refusing to widen, pinned rather than left to be found.

    The bridge does not lengthen the window; it only declines to count filler
    inside the extension. So a label that content words have *already* pushed to
    the edge of its window still loses its value when a stall is added, because
    the gap is not filler all the way. 544 of the 1,408 measured distance losses
    are this shape. Widening to 72 recovers them, and costs 25,038 findings
    across a real sentence over the generated negatives; the trade is stated
    here so that reversing it is a decision rather than an accident.
    """
    near = "The ssn we hold on the servicing file reads 000-12-3403 today."
    far = "The ssn we hold on the servicing file reads... um... 000-12-3403."
    assert spans(redactor, near, "SDE_11") == ["000-12-3403"]
    assert spans(redactor, far, "SDE_11") == []


def test_a_stall_of_more_than_eight_atoms_is_a_miss(redactor):
    """The atom bound is a stated ceiling, not a tuned optimum.

    Eight is one above the seven the transcript this exists for uses. What buys
    the safety is that the *whole* gap has to be filler, not how many pieces it
    arrives in — so this is a documented cost rather than a guard.

    A pause mark is an atom too, so `... um... erm... hm... bear with me` is
    eight and adding one ellipsis makes it nine. Both gaps clear the ordinary
    window and both sit inside :data:`BRIDGE_REACH`, so the *only* difference
    between the two lines is the atom count.
    """
    eight = "... um... erm... hm... bear with me "
    nine = "... um... erm... hm... bear with me... "
    assert spans(redactor, f"social security is{eight}000-12-3403.", "SDE_11") == [
        "000-12-3403"
    ]
    assert spans(redactor, f"social security is{nine}000-12-3403.", "SDE_11") == []


def test_beyond_the_reach_is_a_miss(redactor):
    """`BRIDGE_REACH` is the ceiling on how far a stall may carry a label.

    Both gaps here are legal filler well inside the atom cap; only the length
    differs, so the refusal is the reach and nothing else.
    """
    near = "... bear with me... give me a moment... it's "
    far = ("... bear with me... give me a moment... bear with me... "
           "give me a moment ")
    reached = f"social security is{near}000-12-3403."
    unreached = f"social security is{far}000-12-3403."
    # The reach is measured from where the label *starts*, so that is what has
    # to straddle the bound for these two lines to bracket it.
    assert reached.index("000-12-3403") <= 48 + BRIDGE_REACH
    assert unreached.index("000-12-3403") > 48 + BRIDGE_REACH
    assert spans(redactor, reached, "SDE_11") == ["000-12-3403"]
    assert spans(redactor, unreached, "SDE_11") == []


def test_the_bridge_does_not_run_backwards(redactor):
    """Forward context is unchanged: the stall rule is backward-only.

    A record separator is sized to the widest forward window, so lengthening
    the forward reach would let one CSV row label the row below it.
    """
    text = "000-12-3403" + "." * 40 + " is the social security number."
    assert spans(redactor, text, "SDE_11") == []


def test_a_record_separator_cannot_be_bridged(redactor):
    """The longer backward reach must not join two rows of a file.

    `GROUP_SEP` is sized to the widest *forward* window, so backward context
    crossing it is already possible and already measured — a 48-character
    window reaches 23 characters past 25 newlines. The reach is now 80, which
    would put a whole extra row inside it if the bridge could cross a blank
    line. It cannot: the bridge's whitespace takes at most one newline, so a
    record separator is unbridgeable by construction rather than by arithmetic.
    """
    from amex_pii_redactor.adapters.driver import GROUP_SEP

    text = f"ssn{GROUP_SEP}... hold on... one second... it's 000-12-3403."
    assert spans(redactor, text, "SDE_11") == []


def test_a_negative_context_word_gets_no_extra_reach(redactor):
    """The suppressing channel keeps the window it was measured with.

    ``bridge`` is a keyword argument and ``analyze`` passes it only for the
    positive channel. Extending the *negative* reach would remove findings —
    `version ... um ... 10.2.14.3` already suppresses inside its window, and
    letting a stall carry `version` further would start deleting real IPs. The
    asymmetry is deliberate: a longer positive reach can only over-redact, a
    longer negative reach leaks.
    """
    from amex_pii_redactor.normalize import normalize
    from amex_pii_redactor.recognizers.context import compile_context, has_context

    text = "The build version... um... hold on... one second... it's 10.20.14.3"
    view = normalize(text)
    matcher = compile_context(["version"])
    start = text.index("10.20")
    assert not has_context(view, start, start + 10, matcher, 24, 0)
    assert has_context(view, start, start + 10, matcher, 24, 0, bridge=True)
    # ...and the recognizer does not ask for it, so the address survives.
    assert spans(redactor, text, "SDE_57") == ["10.20.14.3"]


def test_camel_case_field_names_are_reached_across_a_stall(redactor):
    text = "routingNumber is... hold on... one second... it's 021000022."
    assert spans(redactor, text, "SDE_02") == ["021000022"]


# --------------------------------------------------------------- ReDoS
#
# A bounded filler run between two whitespace runs is the shape that backtracks
# quadratically. Measured as super-linear growth rather than against a
# wall clock: a ratio is immune to the CI box being busy.

@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("dot run", lambda n: "social security is" + "." * n + " 000-12-3403"),
        ("space run", lambda n: "social security is..." + " " * n + "000-12-3403"),
        ("filler run", lambda n: "social security is" + " um" * n + " 000-12-3403"),
        ("pause run", lambda n: "social security is" + " ," * n + " 000-12-3403"),
        ("filler between spaces",
         lambda n: "social security is" + " " * (n // 2) + "um" + " " * (n // 2)
         + "000-12-3403"),
        ("whole bridge repeated",
         lambda n: "social security is" + "... um... it's " * (n // 15)
         + "000-12-3403"),
        ("retrieval clause repeated",
         lambda n: "social security is" + "... let me grab my wallet " * (n // 26)
         + "000-12-3403"),
        ("dot run with a tail",
         lambda n: "social security is" + "." * 200 + "x" * n + " 000-12-3403"),
        ("many context words",
         lambda n: "ssn " * (n // 4) + "000-12-3403"),
        ("newline run", lambda n: "social security is..." + "\n" * n + "000-12-3403"),
    ],
)
def test_the_bridge_scales_linearly(redactor, assert_scales_linearly, name, build):
    assert_scales_linearly(redactor.analyze, build)
