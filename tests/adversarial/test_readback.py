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

import random
import time
from dataclasses import replace
from itertools import pairwise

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


def test_no_corpus_document_gains_or_loses_a_finding(differential_texts):
    cfg = RedactorConfig.pattern_only()
    with Redactor(cfg) as on, Redactor(replace(cfg, dictation=False)) as off:
        for text in differential_texts:
            before = [(f.sde_id, f.start, f.end) for f in off.analyze(text)]
            after = [(f.sde_id, f.start, f.end) for f in on.analyze(text)]
            assert before == after, f"readback changed {text[:60]!r}"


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
