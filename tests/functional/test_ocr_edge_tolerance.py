"""OCR tolerance at the FIRST and LAST character of a checksum-gated number.

The middle of a number has tolerated OCR letters since `d1359ef`; the edges
stayed strict `[0-9]` because relaxing them re-opened two failures at once —
"card no 4111..." gluing the ``o`` of "no" onto the number, and a greedy
separator run reaching across ``". "`` into the next word. Both show up as
*false negatives* rather than false positives, because ``finditer`` resumes
past a match the validator rejected, so an inflated candidate deletes the valid
one inside it.

The tests here are paired throughout: every corrupted form that must now be
caught sits next to the innocent text that must still not match.
"""
from __future__ import annotations

import re
import time

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.charset import AGGRESSIVE_MAP, CONSERVATIVE_MAP
from amex_pii_redactor.recognizers.global_.payment_card import _pan_candidate
from amex_pii_redactor.regions.us.bank import _routing_candidate

LOOKALIKES = {**CONSERVATIVE_MAP, **AGGRESSIVE_MAP}

AMEX = "378282246310005"
VISA = "4111111111111111"
ABA = "021000021"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


#: The three checksum-gated SDEs this file touches. Assertions filter to them
#: so that an unrelated recognizer firing on the surrounding prose — the IP in
#: "logged in from 1.1.1.1" — is not read as an edge-tolerance failure.
NUMERIC_SDES = ("SDE_01", "SDE_02", "SDE_03")


def found(redactor, text: str) -> set[tuple[str, str]]:
    return {
        (f.sde_id, text[f.start : f.end])
        for f in redactor.analyze(text)
        if f.sde_id in NUMERIC_SDES
    }


# --------------------------------------------------------- valid-number search
#
# The edge sweeps need a *valid* identifier with a chosen first or last digit,
# because a candidate that fails its checksum proves nothing about the pattern.
# Both check digits are determined by the digits before them, so these search
# the free prefix rather than guessing whole numbers.


def _luhn_check_digit(body: str) -> str:
    total, parity = 0, (len(body) + 1) % 2
    for i, ch in enumerate(body):
        d = ord(ch) - 48
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return str(-total % 10)


def _pan_ending(prefix: str, length: int, last: str) -> str:
    """A Luhn-valid PAN with the given IIN prefix, length and final digit."""
    free = length - len(prefix) - 1
    for n in range(10**free):
        body = prefix + str(n).zfill(free)
        if _luhn_check_digit(body) == last:
            return body + last
    raise AssertionError(f"no {length}-digit PAN under {prefix} ends in {last}")


def _aba_ending(prefix: str, last: str) -> str:
    """An ABA-valid routing number with the given prefix and final digit."""
    for n in range(10**(8 - len(prefix))):
        d = [int(c) for c in prefix + str(n).zfill(8 - len(prefix))]
        check = -(3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + d[2] + d[5]) % 10
        if str(check) == last:
            return "".join(map(str, d)) + last
    raise AssertionError(f"no routing number under {prefix} ends in {last}")


# ------------------------------------------------------------- the two pins
#
# The failures that stopped this being done before. Both are recall assertions:
# the number must still be found, whole and unglued.


@pytest.mark.parametrize(
    "text",
    [
        f"card no {VISA}",           # the ``o`` of "no" must not join the number
        f"card no. {VISA}",
        f"card No {VISA}",
        f"info {VISA} on file",
        f"hello {VISA} there",
        f"the memo {VISA} was attached",
    ],
)
def test_a_preceding_word_cannot_donate_its_last_letter(redactor, text):
    assert found(redactor, text) == {("SDE_03", VISA)}


@pytest.mark.parametrize("punct", [".", ",", ";", ")", "!", "?", ":", "]"])
@pytest.mark.parametrize(
    "value,sde,lead",
    [(VISA, "SDE_03", "card"), (AMEX, "SDE_01", "amex"), (ABA, "SDE_02", "routing")],
)
def test_sentence_punctuation_is_not_absorbed(redactor, value, sde, lead, punct):
    """A number at the end of a sentence, followed by a word full of lookalikes.

    "logged", "on", "of" and "See" all begin with a character the aggressive
    map treats as a digit. Absorbing one is what took structured F1 to 0.998.
    """
    for tail in ("logged in from 1.1.1.1", "on file", "of record", "See attached"):
        text = f"{lead} {value}{punct} {tail}"
        assert found(redactor, text) == {(sde, value)}, text


# ---------------------------------------------------- every letter, both edges


@pytest.mark.parametrize("letter", sorted(LOOKALIKES))
def test_every_lookalike_letter_as_the_last_character(redactor, letter):
    """The final digit is a check digit, so every letter is reachable here."""
    digit = LOOKALIKES[letter]
    for sde, template, value in (
        ("SDE_01", "amex card {v} on file", _pan_ending("37", 15, digit)),
        ("SDE_03", "visa card {v} on file", _pan_ending("4", 16, digit)),
        ("SDE_02", "routing number {v} on file", _aba_ending("02", digit)),
    ):
        corrupted = value[:-1] + letter
        text = template.format(v=corrupted)
        assert (sde, corrupted) in found(redactor, text), text


#: Which letters can legally *start* each identifier, derived from the
#: validators rather than from the pattern: a leading letter has to stand for a
#: digit the IIN / ABA prefix rules accept. 3 and 4 have no lookalike at all,
#: which is why no Amex PAN and no Visa can begin with a letter.
HEAD_CASES = [
    ("SDE_03", "visa card {v} on file", "S", _pan_ending("51", 16, "0")),
    ("SDE_03", "visa card {v} on file", "G", _pan_ending("65", 16, "0")),
    ("SDE_03", "visa card {v} on file", "Z", _pan_ending("2221", 16, "0")),
    ("SDE_02", "routing number {v} on file", "O", _aba_ending("02", "0")),
    ("SDE_02", "routing number {v} on file", "o", _aba_ending("02", "0")),
    ("SDE_02", "routing number {v} on file", "I", _aba_ending("11", "0")),
    ("SDE_02", "routing number {v} on file", "l", _aba_ending("11", "0")),
    ("SDE_02", "routing number {v} on file", "Z", _aba_ending("21", "0")),
    ("SDE_02", "routing number {v} on file", "G", _aba_ending("61", "0")),
    ("SDE_02", "routing number {v} on file", "B", _aba_ending("80", "0")),
]


@pytest.mark.parametrize("sde,template,letter,value", HEAD_CASES)
def test_every_reachable_lookalike_letter_as_the_first_character(
    redactor, sde, template, letter, value
):
    assert LOOKALIKES[letter] == value[0], "test case does not corrupt the leading digit"
    corrupted = letter + value[1:]
    text = template.format(v=corrupted)
    assert (sde, corrupted) in found(redactor, text), text


def test_both_edges_corrupted_at_once(redactor):
    value = _aba_ending("02", "1")
    corrupted = "O" + value[1:-1] + "I"
    text = f"routing number {corrupted} on file"
    assert (("SDE_02", corrupted)) in found(redactor, text), text


def test_no_letter_can_head_an_amex_pan(redactor):
    """A documented consequence, pinned so it is not mistaken for a bug.

    Amex IINs are 34 and 37 and no OCR letter stands for 3, so an Amex PAN
    whose leading `3` was misread is unrecoverable by this route. The tolerant
    head class is narrowed to the letters that *can* start a valid number, and
    this is what that narrowing costs.
    """
    assert not any(d == "3" for d in LOOKALIKES.values())
    for letter in LOOKALIKES:
        text = f"amex card {letter}{AMEX[1:]} on file"
        assert found(redactor, text) == set(), text


# ------------------------------------------------- innocent text stays clean


@pytest.mark.parametrize(
    "text",
    [
        "the GLASSES on the shelf were dusty",
        "account for BOSSES only, no exceptions",
        "assess the success of the business unit",
        "1000S of dollars in projected savings",
        "SKU 8ZZ463 restocked this morning",
        "routing the SGZB shipment to the depot",
        "the ZZBS module failed its self-test",
        "GOOSE and MOOSE grazed by the lake",
        # Bad checksums with a lookalike-rich word on each side. `reference`
        # and `order` name no payment instrument, so the context-gated card
        # shape arm declines them; `routing 021000022 failed validation` used
        # to be here and is not a negative -- a routing number one digit off
        # the Fed's example is a routing number. It is asserted as a finding in
        # tests/adversarial/test_checksum_fail_shape.py instead.
        "reference 4486140357607863 logged for audit",
        "SO the order 4486140357607863 lOOked wrong",
        "upgraded to version 1.20.15.3 today",
        "order total was 123.45 last month",
    ],
)
def test_edge_tolerance_adds_no_findings_to_clean_text(redactor, text):
    fs = redactor.analyze(text)
    assert fs == [], [(f.sde_id, f.matched_text) for f in fs]


def test_edge_tolerance_is_still_what_finds_a_damaged_instrument(redactor):
    """The shape arms take strict edges only, so this stays the tolerant
    pattern's job and the two changes cannot be confused for each other."""
    fs = redactor.analyze("routing number GS844O1ZZ today")
    assert [(f.sde_id, f.matched_text) for f in fs] == [("SDE_02", "GS844O1ZZ")]


def test_the_ocr_hard_negatives_survive_a_banking_context(redactor):
    """The same words with a context word beside them, which is the shape that
    would promote a weak candidate if the pattern let one through."""
    for word in ("GLASSES", "BOSSES", "1000S", "GOOSE", "SGZB", "ZZBS", "SUCCESS"):
        for text in (f"routing the {word} shipment", f"account for {word} only",
                     f"card {word} on file", f"the {word}"):
            assert found(redactor, text) == set(), text


@pytest.mark.parametrize(
    "text",
    [
        f"O {ABA} routing",          # a standalone lookalike word before the number
        f"I {ABA} routing",
        f"routing SO {ABA} today",
        f"card SO {VISA} today",
    ],
)
def test_a_separated_lookalike_word_is_not_a_leading_digit(redactor, text):
    """The adjacency rule: a number does not start "O 0210...".

    The number itself must still be found whole — this is the case where the
    strict companion pattern does the work.
    """
    spans = {t for _, t in found(redactor, text)}
    assert spans and all(s in (ABA, VISA) for s in spans), text


# ------------------------------------ the strict pattern is not redundant


@pytest.mark.parametrize(
    "text", [f"card S1 {AMEX} on file", f"card SO {AMEX} today", f"amex Sl.{AMEX} on file"]
)
def test_the_strict_pattern_rescues_what_the_tolerant_one_swallows(redactor, text):
    """Why edge tolerance is a *second* pattern rather than a widened one.

    The tolerant pattern matches the whole ``S1 378282246310005`` run, which
    canonicalizes to 17 digits and fails Luhn. ``finditer`` then resumes past
    it, so on its own the tolerant pattern loses a PAN it would otherwise have
    found — a leak, not a miss. Running the unchanged strict pattern alongside
    is what makes the widening provably additive.
    """
    tolerant = re.compile(_pan_candidate(True, tolerant_edges=True))
    assert [m.group() for m in tolerant.finditer(text)] != [AMEX], (
        "this case no longer exercises the swallow it was written for"
    )
    assert found(redactor, text) == {("SDE_01", AMEX)}


def test_the_tolerant_pattern_requires_a_letter_at_an_edge():
    """It must re-find none of the strict pattern's matches.

    That is what keeps the second pass cheap on undamaged text: the per-
    candidate Luhn check the strict pass already paid is not paid twice.
    """
    for strict, tolerant in (
        (_pan_candidate(True), _pan_candidate(True, tolerant_edges=True)),
        (_routing_candidate(), _routing_candidate(tolerant_edges=True)),
    ):
        clean = f"card {VISA} amex {AMEX} routing {ABA} on file"
        assert re.compile(strict).search(clean) is not None
        assert re.compile(tolerant).search(clean) is None


def test_the_strict_candidate_is_unchanged_by_the_tolerant_option():
    """The additive claim rests on this: pattern one is the pattern that shipped."""
    assert _pan_candidate(True) == (
        r"(?<![0-9OoIlBSGZq])[0-9](?:[ \t.\-_/\\!]{0,3}[0-9OoIlBSGZq]){11,17}"
        r"[ \t.\-_/\\!]{0,3}[0-9](?![0-9OoIlBSGZq])"
    )
    assert _routing_candidate() == (
        r"(?<![0-9OoIlBSGZq\-.])[0-9](?:[ \t.\-_/\\!]{0,3}[0-9OoIlBSGZq]){7}"
        r"[ \t.\-_/\\!]{0,3}[0-9](?![0-9OoIlBSGZq\-])(?!\.\d)"
    )


# ------------------------------------------- differential: nothing was lost


#: The three recognizers edge tolerance touches, with the pattern list each one
#: carried before it. Named explicitly rather than sniffed out of the compiled
#: regexes: several *other* recognizers also hold two patterns whose second one
#: spells `[A-Za-z0-9…]`, and a filter that caught one of those would quietly
#: compare against a baseline that had lost findings of its own.
STRICT_PATTERNS = {
    "AmexPanRecognizer": (_pan_candidate(True),),
    "OtherPanRecognizer": (_pan_candidate(True),),
    "RoutingNumberRecognizer": (_routing_candidate(),),
}


@pytest.fixture(scope="module")
def strict_only_redactor():
    """A redactor carrying only the pre-change pattern on those three.

    ``_pan_candidate()`` and ``_routing_candidate()`` with no argument are
    asserted byte-identical to the shipped patterns above, so this is the old
    path rather than an approximation of it. ``_interleaves`` has to come back
    with them: it is derived from the pattern count, and the dedup shortcut it
    selects is part of what is being compared.
    """
    with Redactor(RedactorConfig.pattern_only()) as r:
        patched = set()
        for rec in r._recognizers:
            regexes = STRICT_PATTERNS.get(type(rec).__name__)
            if regexes is None:
                continue
            assert [p.regex for p in rec.patterns[: len(regexes)]] == list(regexes)
            rec.patterns = tuple(rec.patterns[: len(regexes)])
            rec._compiled = tuple(p.compiled() for p in rec.patterns)
            rec._interleaves = len(rec.patterns) > 1 or len(rec.views) > 1
            patched.add(type(rec).__name__)
        assert patched == set(STRICT_PATTERNS), f"only patched {patched}"
        yield r


def test_edge_tolerance_only_ever_adds(redactor, strict_only_redactor, differential_texts):
    """Every finding the strict-only path produces must survive, over all ten
    corpora plus the adversarial set.

    This is the property the whole design is for. Widening a pattern is not
    safe by construction: a longer candidate that fails its checksum consumes
    the valid one inside it, and the first attempt at edge tolerance lost 9
    findings on the OCR corpus and 2 on the structured one exactly that way.
    Subset, not equality — adding findings is the point.
    """
    for text in differential_texts:
        before = {(f.sde_id, f.start, f.end, round(f.score, 9)) for f in strict_only_redactor.analyze(text)}
        after = {(f.sde_id, f.start, f.end, round(f.score, 9)) for f in redactor.analyze(text)}
        assert before <= after, f"edge tolerance dropped {before - after} in {text[:70]!r}"


# ------------------------------------------------------------------- ReDoS


@pytest.mark.parametrize(
    "blob",
    [
        "O" * 200_000,                 # every character a head candidate
        "S1" * 100_000,                # letter/digit alternation, both edges live
        ("O" * 19 + " ") * 10_000,     # near-length all-lookalike tokens
        ("3782822463100O5" + "!") * 10_000,
        "1" * 200_000,
        ("1" + "!" * 3) * 50_000,      # separator spam at the run bound
    ],
)
def test_edge_alternations_cannot_backtrack_catastrophically(blob):
    """Both new branches are unambiguous — a position is a letter or a digit,
    never both — so widening the edges must not add a backtracking path."""
    for pattern in (
        _pan_candidate(True, tolerant_edges=True),
        _routing_candidate(tolerant_edges=True),
    ):
        compiled = re.compile(pattern)
        t0 = time.perf_counter()
        compiled.findall(blob)
        assert time.perf_counter() - t0 < 5.0, pattern
