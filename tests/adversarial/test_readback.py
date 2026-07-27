"""A credential masked and then dictated in full in the next breath.

    it's "<PASSWORD>". Capital T, r, zero, p, one, c, a, l, pound sign,
    2026, exclamation mark.

Neither of the other two restatement forms can reach this. A spelled run only
ever produces letters; a dictated pause only ever removes separators. `zero` and
`pound sign` are characters that appear nowhere in the source, and the dictation
view is forbidden from inventing one -- that rule is what bounds the damage a
wrong rewrite there can do. So this is a pass over the original text, gated the
same way: it must reconstruct a confirmed value exactly, in order, or it matches
nothing at all.

The decoys are the point of this file. Every construct that must be read as a
character is stated next to prose using the same word ordinarily, because the
whole risk is a rule that cannot tell `pound sign` from `pound the star into a
mark`.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from amex_pii_redactor import Redactor, RedactorConfig
from amex_pii_redactor.catalog.registry import SDE_REGISTRY
from amex_pii_redactor.readback import readback
from amex_pii_redactor.result import DetectionSource, Finding

_LINE = (
    'The temporary passcode is... let me see... it\'s "Tr0p1cal#2026!". '
    "Capital T, r, zero, p, one, c, a, l, pound sign, 2026, exclamation mark."
)
_READBACK = (
    "Capital T, r, zero, p, one, c, a, l, pound sign, 2026, exclamation mark"
)


def finding(sde_id, start, end, text, score=0.9, source=DetectionSource.PATTERN):
    return Finding(
        sde_id=sde_id, mask=SDE_REGISTRY[sde_id].mask, start=start, end=end,
        score=score, source=source, matched_text=text,
    )


def confirm(text: str, value: str, sde_id: str = "SDE_09"):
    at = text.index(value)
    return [finding(sde_id, at, at + len(value), value)]


def read(text: str, value: str, sde_id: str = "SDE_09", **kw):
    return readback(text, confirm(text, value, sde_id), **kw)


# ------------------------------------------------------------ the mechanism


def test_the_transcript_readback_is_claimed_whole():
    got = read(_LINE, "Tr0p1cal#2026!")
    assert [f.matched_text for f in got] == [_READBACK]
    assert got[0].sde_id == "SDE_09"
    assert got[0].source is DetectionSource.PROPAGATED


def test_the_span_slices_back_to_its_own_text():
    f = read(_LINE, "Tr0p1cal#2026!")[0]
    assert _LINE[f.start:f.end] == f.matched_text


@pytest.mark.parametrize(
    ("value", "spoken"),
    [
        ("abcd1234", "a b c d one two three four"),
        ("abcd1234", "a, b, c, d, 1234"),
        ("Hunter2xyz", "H u n t e r two x y z"),
        # a two-word symbol name, each beside the one-word reading of the word
        # it starts with
        ("abc#def", "a b c pound sign d e f"),
        ("abc#def", "a b c hash d e f"),
        ("abc!def", "a b c exclamation mark d e f"),
        ("abc?def", "a b c question mark d e f"),
        ("abc@def", "a b c at sign d e f"),
        ("abc$def", "a b c dollar sign d e f"),
        ("abc/def", "a b c forward slash d e f"),
        ("abc.def", "a b c dot d e f"),
        ("abc-def", "a b c dash d e f"),
        ("abc_def", "a b c underscore d e f"),
        # case words are stepped over, not interpreted
        ("AbcDef", "capital a b c capital d e f"),
        ("AbcDef", "uppercase a b c lowercase d e f"),
        # `oh` is a zero and it is also the letter `o`; both readings are live
        ("abc0def", "a b c oh d e f"),
        ("abcodef", "a b c oh d e f"),
    ],
)
def test_each_spoken_form_reconstructs_its_value(value, spoken):
    text = f'passcode "{value}" set. It reads {spoken}.'
    got = read(text, value)
    assert [f.matched_text for f in got] == [spoken], text


def test_a_space_spelled_name_is_reached_here_and_only_here():
    """The dictation view refuses a space separator on purpose -- allowing it
    turned `I a m fine` into `Iam fine`. This pass reaches the same construct
    without reopening that gap, because it has to rebuild a confirmed value
    rather than guess where a word ends."""
    text = "Name Highsmith on file. It is h i g h s m i t h."
    got = read(text, "Highsmith", "SDE_64")
    assert [f.matched_text for f in got] == ["h i g h s m i t h"]


# ------------------------------------------------------------ number words


_SSN_LINE = (
    "My Social Security is 000-12-3401. So, triple zero, twelve, "
    "thirty-four, zero one."
)
_SSN_READBACK = "triple zero, twelve, thirty-four, zero one"


def test_the_transcript_ssn_readback_is_claimed_whole():
    """The defect. Nine digits named in four groups, none of them a character.

    `triple zero` is a multiplier, `twelve` and `thirty-four` are multi-digit
    words, and the hyphens of the value are never said at all -- so a pass that
    reads one character per token reconstructed none of it.
    """
    got = read(_SSN_LINE, "000-12-3401", "SDE_11")
    assert [f.matched_text for f in got] == [_SSN_READBACK]
    assert got[0].sde_id == "SDE_11"
    assert got[0].source is DetectionSource.PROPAGATED
    assert _SSN_LINE[got[0].start:got[0].end] == got[0].matched_text


@pytest.mark.parametrize(
    ("value", "spoken", "sde"),
    [
        # multipliers
        ("004071", "double zero four oh seven one", "SDE_02"),
        ("000071", "triple zero zero seven one", "SDE_02"),
        ("8800071", "double eight triple zero seven one", "SDE_02"),
        ("88800071", "treble eight zero zero zero seven one", "SDE_02"),
        # a multiplier over a symbol phrase is three tokens for two characters
        ("abc$$de", "a b c double dollar sign d e", "SDE_09"),
        ("abc..de", "a b c double dot d e", "SDE_09"),
        # and over a letter
        ("abbcd", "a double b c d", "SDE_09"),
        # teens and tens
        ("101112", "ten eleven twelve", "SDE_02"),
        ("192021", "nineteen twenty twenty-one", "SDE_02"),
        ("345678", "thirty-four fifty-six seventy-eight", "SDE_02"),
        # a ten with no unit after it is still a ten
        ("305060", "thirty fifty sixty", "SDE_02"),
        # hundreds, the shape a phone number is read in
        ("800555", "eight hundred five five five", "SDE_02"),
        # mixed with the character-at-a-time forms this pass already had
        ("Abc12de34", "capital a b c twelve d e thirty-four", "SDE_09"),
    ],
)
def test_a_number_word_group_reconstructs_its_digits(value, spoken, sde):
    text = f"on file {value}. It reads {spoken}."
    assert [f.matched_text for f in read(text, value, sde)] == [spoken], text


def test_a_multiplier_repeats_a_character_and_never_a_group():
    """`double twelve` is not `1212`. Only a reading that produces exactly one
    character may be repeated, which is what keeps a multiplier from turning
    into arithmetic."""
    text = "ref 121200 then double twelve zero zero here"
    assert read(text, "121200", "SDE_02") == []


def test_a_multiplier_does_not_nest():
    """`double triple zero` is not nine zeros. A multiplier repeats a character
    somebody named, and `triple zero` is not a character."""
    text = "ref 000000000 then double triple zero end"
    assert read(text, "000000000", "SDE_02") == []


#: Ordinary prose using the number-word vocabulary next to a confirmed value
#: whose digits it could be mistaken for. The first is the shape the whole
#: vocabulary is aimed at, written as English.
NUMBER_PROSE_DECOYS = [
    ("ssn 000-12-3401 on file. We triple checked the twelve invoices in May.",
     "000-12-3401", "SDE_11"),
    # `triple zero` really is `000` -- and the sentence goes on to something
    # that is not the rest of the value, so there is no partial credit
    ("ssn 000-12-3401 on file. Triple zero is the emergency number here.",
     "000-12-3401", "SDE_11"),
    # a prefix of the real readback
    ("ssn 000-12-3401 on file. So, triple zero, twelve, thirty-four.",
     "000-12-3401", "SDE_11"),
    # every group, in the wrong order
    ("ssn 000-12-3401 on file. twelve, thirty-four, triple zero, zero one.",
     "000-12-3401", "SDE_11"),
    # multipliers and case words used as English
    (('passcode "Tr0p1cal#2026!" set. He ordered a double espresso and a '
      "triple shot, then signed the capital account point by point."),
     "Tr0p1cal#2026!", "SDE_09"),
    (("account 987201938210 held. We shipped twelve, thirty-four and fifty-six "
      "units in May."), "987201938210", "SDE_02"),
    ("account 800555123456 held. About eight hundred five five five staff.",
     "800555123456", "SDE_02"),
]


@pytest.mark.parametrize(("text", "value", "sde"), NUMBER_PROSE_DECOYS)
def test_number_word_prose_is_not_claimed(text, value, sde):
    """The vocabulary is only reachable through a value already confirmed, and
    only by reconstructing the whole of it in order. Both halves are load
    bearing here: `triple zero` genuinely is `000`, and it is still refused
    because the rest of the sentence is not the rest of the SSN."""
    assert read(text, value, sde) == [], text


def test_prose_that_names_every_digit_in_order_is_claimed_and_always_was():
    """The cost of the number vocabulary, stated rather than discovered.

    A sentence that names every digit of a confirmed value, in order, with
    nothing unreadable in between, is claimed -- there is nothing in the text
    that distinguishes it from somebody reading the number out.

    This is not a class this change introduced. The same sentence in single
    digit words was claimed before it, and the widening is from `one, two,
    three, four, five, six` to also `twelve, thirty-four, fifty-six`. What
    bounds it is unchanged: a recognizer must already have confirmed the value
    in this document, `is_distinctive` requires six digits before any of it is
    looked for, and the whole value must be reconstructed.
    """
    text = "account 123456 held. There were twelve, thirty-four, fifty-six of them."
    assert [f.matched_text for f in read(text, "123456", "SDE_02")] == [
        "twelve, thirty-four, fifty-six"
    ]
    older = "account 123456 held. There were one, two, three, four, five, six of them."
    assert [f.matched_text for f in read(older, "123456", "SDE_02")] == [
        "one, two, three, four, five, six"
    ]


def test_a_multiplied_digit_counts_as_spoken():
    """`double 5` is `55` and somebody said `double`, so the spoken rule is
    satisfied even though the `5` was sitting there as a digit."""
    text = "ref 551234 then double 5 one two three four here"
    assert [f.matched_text for f in read(text, "551234", "SDE_02")] == [
        "double 5 one two three four"
    ]


# ---------------------------------------- a month inside a credential


#: The password dictated in the transcript, and the words that dictate it.
#: `double dollar sign` is a multiplier over a two-word symbol name, and `May`
#: is the one multi-letter word read as its own letters.
_PW_SPOKEN = (
    "capital P, lowercase a, double dollar sign, w, zero, r, d, underscore, "
    "May, 2026, exclamation mark"
)
_PW_VALUE = "Pa$$w0rd_May2026!"


def test_the_transcript_password_readback_is_claimed_whole():
    text = f'The temporary password is "{_PW_VALUE}". That\'s {_PW_SPOKEN}.'
    got = read(text, _PW_VALUE)
    assert [f.matched_text for f in got] == [_PW_SPOKEN]
    assert text[got[0].start:got[0].end] == got[0].matched_text


def test_those_words_do_not_claim_a_password_they_do_not_spell():
    """The same sentence against `P@ssw0rd_May2026!`, which it does not spell.

    Two characters differ and they differ in opposite directions: `lowercase a`
    is `a` where that value has `@`, and `double dollar sign` is `$$` where it
    has `ss`. Claiming it would need the letter `a` to read as `@` -- making
    every `a` in prose a candidate symbol -- and `double dollar sign` to read as
    `ss`, which is not a reading of anything. The pass refuses, and refusing is
    the correct answer: a readback that does not reconstruct the value is not a
    readback of it.
    """
    other = "P@ssw0rd_May2026!"
    text = f'The temporary password is "{other}". That\'s {_PW_SPOKEN}.'
    assert read(text, other) == []


@pytest.mark.parametrize(
    "spoken",
    [
        ("capital P, at sign, s, s, w, zero, r, d, underscore, May, 2026, "
         "exclamation mark"),
        ("capital P, at sign, double s, w, zero, r, d, underscore, May, 2026, "
         "exclamation mark"),
        ("capital P, at symbol, double s, w, zero, r, d, underscore, may, "
         "twenty twenty-six, exclamation point"),
    ],
)
def test_the_corpus_password_reads_back_when_the_words_spell_it(spoken):
    """`P@ssw0rd_May2026!` is the corpus's own credential, and every form of
    words that actually names its characters reconstructs it -- including
    `twenty twenty-six` for the year."""
    value = "P@ssw0rd_May2026!"
    text = f'password is "{value}". That\'s {spoken}.'
    assert [f.matched_text for f in read(text, value)] == [spoken]


@pytest.mark.parametrize(
    ("value", "spoken"),
    [
        ("Login_Jan2026", "l o g i n underscore Jan 2026"),
        ("Sept2026x", "Sept 2026 x"),
        ("acmeDecember99", "a c m e December ninety-nine"),
    ],
)
def test_a_month_is_read_as_its_own_letters(value, spoken):
    text = f'passcode "{value}" set. It reads {spoken}.'
    assert [f.matched_text for f in read(text, value)] == [spoken], text


def test_a_month_beside_a_year_is_not_evidence_anybody_spoke():
    """The decisive property, and the whole reason a month may be read at all.

    `May 2026` reconstructs the credential `May2026` character for character.
    It is refused because neither token is evidence of speech -- a month is read
    the way a run of digits is -- so the "somebody has to have said something"
    rule turns it down exactly as it turns down three cells of a CSV.

    Note that no other guard would: the span is longer than the value, so the
    plain-occurrence check passes it through.
    """
    text = 'passcode "May2026" set. The May 2026 statement was mailed.'
    assert read(text, "May2026") == []
    spelled = 'passcode "May2026" set. That is m a y two zero two six.'
    assert [f.matched_text for f in read(spelled, "May2026")] == [
        "m a y two zero two six"
    ]


MONTH_PROSE_DECOYS = [
    (('passcode "Tr0p1cal#2026!" set. Payment is due in May, and the March '
      "and August statements were mailed in October."),
     "Tr0p1cal#2026!", "SDE_09"),
    ("ssn 000-12-3401 on file. He may sign in May or June, or march in April.",
     "000-12-3401", "SDE_11"),
    ('passcode "May2026" set. She may travel in May 2026 and again in Dec 2026.',
     "May2026", "SDE_09"),
]


@pytest.mark.parametrize(("text", "value", "sde"), MONTH_PROSE_DECOYS)
def test_month_prose_is_not_claimed(text, value, sde):
    assert read(text, value, sde) == [], text


#: The two shapes that fall out the moment the month table is generalized to
#: "any word read as its own letters, marked unspoken" -- the obvious way to
#: avoid enumerating 24 months, and the reason it was not taken.
#:
#: Both were measured under that rule and claimed. Neither shows up in any
#: corpus: under the general rule all eight pattern corpora keep byte-identical
#: `(tp, fp, fn)` and `corpus_negatives.jsonl` stays at zero, so the corpora
#: cannot report this and the decoys are the only place it is visible.
GENERALIZED_MONTH_RULE_DECOYS = [
    # exactly the false positive the first structural property exists to
    # prevent, reached because one spoken token anywhere satisfies the third
    ("Name Highsmith-1 on file. The high smith dash one signed.",
     "Highsmith-1", "SDE_64"),
    # ordinary prose that names the characters of a credential
    ('passcode "Summer2026!" set. Summer 2026, exclamation mark, was the theme.',
     "Summer2026!", "SDE_09"),
]


@pytest.mark.parametrize(("text", "value", "sde"), GENERALIZED_MONTH_RULE_DECOYS)
def test_a_word_outside_the_month_table_is_not_read_as_its_own_letters(
    text, value, sde
):
    """The month table is closed at 24 entries, and this is what that buys.

    `high smith dash one` rebuilding `Highsmith-1` is the case the module's
    first structural property is written against; `dash` and `one` are spoken,
    so the third property does not save it. Enumerating months keeps every
    other multi-letter word unreadable.
    """
    assert read(text, value, sde) == [], text


# ------------------------------------------- the separators nobody says aloud


@pytest.mark.parametrize(
    ("value", "spoken", "sde"),
    [
        # the hyphens of an SSN are how it is printed, not part of it
        ("000-12-3401", "zero zero zero one two three four zero one", "SDE_11"),
        # saying them is still a readback -- both readings stay live
        ("000-12-3401", "zero zero zero dash one two dash three four zero one",
         "SDE_11"),
        ("000-12-3401", "zero zero zero dash one two three four zero one", "SDE_11"),
        # a space groups a card number the same way a hyphen groups an SSN
        ("3782 822463 10005",
         "three seven eight two eight two two four six three one zero zero zero five",
         "SDE_01"),
        # and it is what separates the two words of a name
        ("Eleanor Vance", "e l e a n o r v a n c e", "SDE_64"),
    ],
)
def test_a_grouping_separator_need_not_be_read_aloud(value, spoken, sde):
    text = f"on file {value}. It reads {spoken}."
    assert [f.matched_text for f in read(text, value, sde)] == [spoken], text


@pytest.mark.parametrize(
    ("value", "spoken", "sde"),
    [
        # a dot means something inside an email and an IP; it is not formatting
        ("abc.def", "a b c d e f", "SDE_09"),
        # nor is any character of a credential the speaker is expected to say
        ("abc_def", "a b c d e f", "SDE_09"),
        ("abc@def", "a b c d e f", "SDE_09"),
        ("abc/def", "a b c d e f", "SDE_09"),
        ("abc:def", "a b c d e f", "SDE_09"),
        # the elision is interior only, so a value still starts and ends where
        # it says it does
        ("-4471902", "four four seven one nine zero two", "SDE_02"),
        ("4471902-", "four four seven one nine zero two", "SDE_02"),
    ],
)
def test_only_an_interior_grouping_separator_may_be_elided(value, spoken, sde):
    """Everything else has to be spoken, or the readback is not the value.

    Eliding `@` would let `a b c d e f` claim `abc@def` -- a reconstruction
    missing a character of the credential it claims to reconstruct.
    """
    text = f'passcode "{value}" set. It reads {spoken}.'
    assert read(text, value, sde) == [], text


def test_eliding_a_hyphen_does_not_reopen_digit_regrouping():
    """The elision is on the target, so the spoken rule still does its work.

    `000 12 34 01` reconstructs `000-12-3401` character for character once the
    hyphens are elidable -- and is still refused, because every one of those
    tokens is a run of digits sitting there as digits.
    """
    assert read("ssn 000-12-3401 then 000 12 34 01 in the ledger",
                "000-12-3401", "SDE_11") == []


# ------------------------------------------------------------------ decoys


#: Prose that uses the vocabulary ordinarily, next to a confirmed value whose
#: characters it could be mistaken for. None of these may be claimed.
DECOYS = [
    (
        ('The passcode is "Tr0p1cal#2026!". A capital investment, one dot at '
         "a time, will pound the star into a mark."),
        "Tr0p1cal#2026!", "SDE_09",
    ),
    (
        ('Passcode "abcd1234" issued. The a, b, c and d grades plus one, two, '
         "three, four students each."),
        "abcd1234", "SDE_09",
    ),
    (
        ('Password "Hunter2xyz" set. He got an A, then a B, then a C, and one '
         "more, plus a dash of luck."),
        "Hunter2xyz", "SDE_09",
    ),
    # the whole value, restated in the wrong order
    ('passcode "abcd1234" set. one two three four a b c d', "abcd1234", "SDE_09"),
    # a prefix only: there is no partial credit
    ('passcode "abcd1234" set. a b c d one two three', "abcd1234", "SDE_09"),
    # a line break says the readback ended
    ('passcode "abcd1234" set. a b c d\none two three four', "abcd1234", "SDE_09"),
    # so does a gap wider than a speaker's comma
    (
        'passcode "abcd1234" set. a b c d ................... one two three four',
        "abcd1234", "SDE_09",
    ),
    # a multi-letter word is never read as itself
    (
        "Name Highsmith on file. The high smith and the low smith both signed.",
        "Highsmith", "SDE_64",
    ),
]


@pytest.mark.parametrize(("text", "value", "sde"), DECOYS)
def test_a_decoy_is_not_claimed(text, value, sde):
    assert read(text, value, sde) == []


#: Adjacent digit groups that concatenate into a confirmed value. Every one of
#: these was claimed before the "somebody has to have said something" rule, and
#: the first is three cells of a CSV.
DIGIT_REGROUPINGS = [
    ("id,part,qty\n987201938210,98,7201938210\n", "987201938210", "SDE_02"),
    ("ref 987201938210\nrow 987 201 938 210 end\n", "987201938210", "SDE_02"),
    ("ref 987201938210 and 987, 201, 938, 210 later", "987201938210", "SDE_02"),
    ("total 123456 then 12 34 56 in the ledger", "123456", "SDE_02"),
    ("card 378282246310005 then 3782 8224 6310 005 spaced",
     "378282246310005", "SDE_01"),
]


@pytest.mark.parametrize(("text", "value", "sde"), DIGIT_REGROUPINGS)
def test_digits_sitting_next_to_each_other_are_not_a_readback(text, value, sde):
    """Numbers being adjacent is not evidence that anybody read them out.

    At least one character has to come from a spoken token -- a letter, a digit
    word, a symbol name. Without that rule `98,7201938210` is claimed, which is
    a quantity column redacted because its digits happen to concatenate into an
    account number.
    """
    assert read(text, value, sde) == []


def test_the_spaced_pan_that_rule_gives_up_is_still_found_by_its_recognizer():
    """The cost of the rule above, and the reason it is affordable."""
    text = "card 378282246310005 then 3782 8224 6310 005 spaced"
    with Redactor(RedactorConfig.pattern_only()) as r:
        found = [f.matched_text for f in r.analyze(text) if f.sde_id == "SDE_01"]
    assert "3782 8224 6310 005" in found


# ------------------------------------------------------------------- guards


def test_nothing_is_claimed_without_a_confirmed_finding():
    assert readback(_LINE, []) == []


def test_a_plain_occurrence_is_left_to_the_standard_pass():
    """A run of digits read as itself, and nothing else, is the value sitting
    there -- `propagate` claims those."""
    text = "account 987201938210 and later 987201938210 again"
    assert read(text, "987201938210", "SDE_02") == []


def test_a_value_that_is_not_identity_bearing_does_not_read_back():
    assert not SDE_REGISTRY["SDE_40"].identity_bearing
    text = "born 1985-04-17. one nine eight five dash zero four dash one seven"
    assert read(text, "1985-04-17", "SDE_40") == []


def test_a_generic_value_is_not_searched_for():
    """`08/28` fails `is_distinctive`, so no readback of it is looked for."""
    text = "exp 08/28. zero eight slash two eight"
    assert read(text, "08/28", "SDE_35") == []


def test_an_occurrence_a_detector_already_claimed_is_not_doubled():
    at = _LINE.index(_READBACK)
    found = confirm(_LINE, "Tr0p1cal#2026!") + [
        finding("SDE_09", at, at + len(_READBACK), _READBACK)
    ]
    assert readback(_LINE, found) == []


def test_a_different_field_name_blocks_a_readback_too():
    from amex_pii_redactor.recognizers.base import AmbientContext

    text = "abcd1234|a b c d one two three four"
    ambient = AmbientContext(
        bounds=((0, 8), (9, len(text))), texts=("password", "qty")
    )
    assert read(text, "abcd1234", ambient=ambient) == []


def test_the_same_field_name_still_reads_back():
    from amex_pii_redactor.recognizers.base import AmbientContext

    text = "abcd1234|a b c d one two three four"
    ambient = AmbientContext(
        bounds=((0, 8), (9, len(text))), texts=("password", "password")
    )
    assert len(read(text, "abcd1234", ambient=ambient)) == 1


# ------------------------------------------------------------- offset safety


def test_every_readback_span_slices_back_to_its_own_text():
    """The fuzz. A span that does not match its own `matched_text` redacts the
    wrong characters while appearing to redact."""
    rng = random.Random(20260726)
    pieces = [
        "one", "two", "zero", "oh", "dot", "star", "capital", "pound", "sign",
        "mark", "exclamation", "a", "b", "c", "l", "T", "r", "p", "2026",
        "the", "and", "of", "1234", "56", "78", ", ", " ", ".", "\n", "; ",
        "nine", "hash", "at", "slash", "plus", "Tr0p1cal#2026!", "Highsmith",
        "987201938210", "café", "…", "\t", '"',
    ]
    values = [("SDE_09", "Tr0p1cal#2026!"), ("SDE_64", "Highsmith"),
              ("SDE_02", "987201938210")]
    for _ in range(4000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(2, 40)))
        found = [
            finding(sde, text.index(v), text.index(v) + len(v), v)
            for sde, v in values if v in text
        ]
        if not found:
            continue
        for f in readback(text, found):
            assert text[f.start:f.end] == f.matched_text, repr(text)
            assert 0 <= f.start < f.end <= len(text)


def test_readback_spans_never_overlap_each_other():
    text = 'set "abcd1234". ' + " ".join(["a b c d one two three four"] * 12)
    got = read(text, "abcd1234")
    assert len(got) == 12
    for a, b in pairwise(got):
        assert a.end <= b.start


# ---------------------------------------------------------- engine plumbing


@pytest.mark.model
def test_the_dictated_credential_does_not_survive_redaction():
    with Redactor(RedactorConfig()) as r:
        out = r.redact(_LINE).redacted_text
    assert "Tr0p1cal" not in out
    assert "pound sign" not in out
    assert out.count("<PASSWORD>") == 2


def test_turning_propagation_off_turns_this_off_too():
    cfg = RedactorConfig.pattern_only()
    with Redactor(replace(cfg, propagate=False)) as r:
        assert "pound sign" in r.redact(_LINE).redacted_text


def test_turning_dictation_off_turns_this_off_too():
    """A readback is a dictated construct, so it answers to the same switch as
    the other two even though it needs no view."""
    cfg = RedactorConfig.pattern_only()
    with Redactor(cfg) as on, Redactor(replace(cfg, dictation=False)) as off:
        assert "pound sign" not in on.redact(_LINE).redacted_text
        assert "pound sign" in off.redact(_LINE).redacted_text


# --------------------------------------------------------------- differential


def _corpus_gold() -> dict[str, set[tuple[str, int, int]]]:
    """``{document text: its gold spans}`` over every labeled corpus."""
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    gold: dict[str, set[tuple[str, int, int]]] = {}
    for path in sorted(fixtures.glob("corpus_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            gold.setdefault(doc["text"], set()).update(
                (e["sde_id"], e["start"], e["end"]) for e in doc["entities"]
            )
    return gold


def test_readback_never_loses_a_finding_and_only_gains_gold_ones(
    differential_texts,
):
    """The differential, restated now that six corpus documents *are* readbacks.

    It used to assert that nothing changed anywhere, which held only because no
    corpus document contained one — the pass was invisible to every corpus gate.
    Six documents now exercise it, so the assertion that carries the same weight
    is stronger than the old one: turning the pass on may never *remove* a
    finding from any document, every span it adds anywhere in eleven corpora
    must be one the corpus itself calls gold, and the number of documents that
    change must be exactly the number written to change.
    """
    gold = _corpus_gold()
    cfg = RedactorConfig.pattern_only()
    changed = []
    with Redactor(cfg) as on, Redactor(replace(cfg, dictation=False)) as off:
        for text in differential_texts:
            before = {(f.sde_id, f.start, f.end) for f in off.analyze(text)}
            after = {(f.sde_id, f.start, f.end) for f in on.analyze(text)}
            assert before <= after, f"readback lost a finding on {text[:60]!r}"
            extra = after - before
            if not extra:
                continue
            changed.append(text)
            unlabelled = extra - gold.get(text, set())
            assert not unlabelled, (
                "readback claimed a span no corpus calls gold: "
                f"{[text[s:e] for _, s, e in sorted(unlabelled)]}"
            )
    assert len(changed) == 6, (
        f"{len(changed)} documents changed, expected the 6 dictated readbacks"
    )


# ------------------------------------------------------------------ bounded


@pytest.mark.slow
@pytest.mark.parametrize(
    ("blob", "value"),
    [
        ("aaaa " + "a " * 100_000, "aaaa"),
        ("abcz " + "a b c " * 40_000, "abcz"),
        ("Tr0p1cal#2026! " + "capital " * 100_000, "Tr0p1cal#2026!"),
        ("987201938210 " + "9 8 7 2 0 1 9 3 8 2 1 " * 20_000, "987201938210"),
        ("Tr0p1cal#2026! "
         + "capital t r zero p one c a l pound sign 2026 exclamation point "
         * 4_000, "Tr0p1cal#2026!"),
    ],
)
def test_the_alignment_stays_bounded_on_readback_spam(blob, value):
    """A memoized table, an opener index and a step budget, in that order of
    importance. Unbounded, 300 confirmed values over 20 000 single-letter
    tokens cost 4.3 s; the budget caps it at 0.6 s and the realistic shapes
    here use under 1 % of it."""
    found = confirm(blob, value, "SDE_09" if not value.isdigit() else "SDE_02")
    t0 = time.perf_counter()
    readback(blob, found)
    assert time.perf_counter() - t0 < 10.0, len(blob)


@pytest.mark.slow
def test_many_confirmed_values_over_many_single_letters_is_bounded():
    """The shape the opener index cannot help with: every value starts with the
    same letter and every letter of the document is a candidate."""
    values = [f"val{i:05d}" for i in range(300)]
    text = " ".join(values) + " " + ("v a l 0 0 0 0 1 " * 5_000)
    found, at = [], 0
    for v in values:
        at = text.index(v, at)
        found.append(finding("SDE_09", at, at + len(v), v))
        at += len(v)
    t0 = time.perf_counter()
    readback(text, found)
    assert time.perf_counter() - t0 < 10.0


def _reads(value: str, sde: str):
    """``readback`` of one confirmed value, as a one-argument callable."""

    def run(payload: str) -> None:
        at = payload.index(value)
        readback(payload, [finding(sde, at, at + len(value), value)])

    return run


@pytest.mark.parametrize(
    ("name", "value", "sde", "build"),
    [
        # the transcript shape, repeated: every group is a live reading and
        # every one of them opens on `0`
        ("the ssn readback", "000-12-3401", "SDE_11",
         lambda n: "ssn 000-12-3401. "
         + "triple zero twelve thirty four zero one " * (n // 40)),
        # nothing but multipliers, which are the one reading that has to look
        # at the token after it
        ("multiplier spam", "000-12-3401", "SDE_11",
         lambda n: "ssn 000-12-3401. " + "double triple zero " * (n // 19)),
        # nothing but tens, every one of which has both a one-token and a
        # two-token reading
        ("tens spam", "000-12-3401", "SDE_11",
         lambda n: "ssn 000-12-3401. " + "thirty four " * (n // 12)),
        # a value that is all elidable separators between single characters,
        # over text that could start a reading at every token
        ("elision spam", "Eleanor Vance", "SDE_64",
         lambda n: "name Eleanor Vance. " + "e l e a n o r v a n c e " * (n // 24)),
        ("hundreds spam", "800555", "SDE_02",
         lambda n: "acct 800555. " + "eight hundred five five five " * (n // 30)),
    ],
)
def test_the_new_readings_do_not_backtrack(
    assert_scales_linearly, name, value, sde, build
):
    """A ratio, not a wall-clock budget -- see `conftest`.

    The number vocabulary makes several readings live at one token (`thirty` is
    both `30` and the first half of `34`), which is exactly the shape that turns
    a search exponential if the memo table stops covering the state. Doubling
    the input must at worst double the time.
    """
    assert_scales_linearly(_reads(value, sde), build)
