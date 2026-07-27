"""The offset map is the leak surface — this is where it gets fuzzed.

`normalize()` no longer walks the document run by run; it walks only the
characters that actually change, and it returns the identity map whenever
every character maps one-to-one. That guard is the delicate part, and the
tempting weaker version of it is documented as unsafe: a **dropped zero-width
character and an expanding ligature cancel in total length while shifting
every offset between them**, so `len(normalized) == len(original)` proves
nothing. The guard here is "one character in, one character out".

A wrong map does not crash. It redacts the wrong characters — leaking the
entity while the output looks redacted — so the tests below are:

1. a differential against the previous implementation, bit for bit, on
   generated strings mixing zero-width characters, ligatures, bidi marks,
   homoglyphs, fullwidth forms, combining marks, foreign decimal digits and
   invisible marks -- the last two being the classes the digit-fold and
   strip rules added, which reach the same 1 -> 1 and 1 -> 0 shapes by a
   different route and so have to clear the same differential;
2. the offset invariants, checked on the same strings;
3. end to end, `original[f.start:f.end] == f.matched_text` for every finding,
   plus the assertion that actually matters: the entity is gone from the
   output.
"""
from __future__ import annotations

import random
import re
import unicodedata

import numpy as np
import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import deobfuscate, dictate, normalize
from amex_pii_redactor.normalize.confusables import CONFUSABLES, STRIP_CHARS
from amex_pii_redactor.normalize.normalizer import _normalize_char

# ------------------------------------------------------- the previous version

_ASCII_RUN = re.compile(r"[\x00-\x7f]+")


def _normalize_v1(text: str):
    """`normalize()` as it stood: one np.arange per ASCII run.

    Kept verbatim as the reference the optimization is judged against — the
    claim is not "still finds the same entities" but "produces the same five
    fields, bit for bit".
    """
    n = len(text)
    if text.isascii():
        idx = np.arange(n, dtype=np.int32)
        return text, text.lower(), idx, idx + 1

    parts: list[str] = []
    s_chunks: list[np.ndarray] = []
    e_chunks: list[np.ndarray] = []
    pos = 0

    def flush(start, end):
        chars, starts = [], []
        for i in range(start, end):
            for c in _normalize_char(text[i]):
                chars.append(c)
                starts.append(i)
        if not chars:
            return
        parts.append("".join(chars))
        arr = np.asarray(starts, dtype=np.int32)
        s_chunks.append(arr)
        e_chunks.append(arr + 1)

    for m in _ASCII_RUN.finditer(text):
        ms, me = m.span()
        if ms > pos:
            flush(pos, ms)
        parts.append(m.group())
        idx = np.arange(ms, me, dtype=np.int32)
        s_chunks.append(idx)
        e_chunks.append(idx + 1)
        pos = me
    if pos < n:
        flush(pos, n)

    norm = "".join(parts)
    starts = np.concatenate(s_chunks) if s_chunks else np.empty(0, dtype=np.int32)
    ends = np.concatenate(e_chunks) if e_chunks else np.empty(0, dtype=np.int32)
    lowered = norm.lower()
    if len(lowered) != len(norm):
        lowered = "".join(c if len(low := c.lower()) != 1 else low for c in norm)
    return norm, lowered, starts, ends


# ------------------------------------------------------- the generator

# Escapes throughout, as in `normalize/confusables.py`: test data that is
# invisible on the page cannot be reviewed.
ZW = "\u200b"      # ZERO WIDTH SPACE  -- dropped, 1 -> 0
LIG = "\ufb01"     # LATIN SMALL LIGATURE FI -> "fi", expanding, 1 -> 2
RLO = "\u202e"     # RIGHT-TO-LEFT OVERRIDE

ZERO_WIDTH = sorted(STRIP_CHARS)                       # every drop the map knows
LIGATURES = [                                          # expansions, 1 -> 2 or 3
    "\ufb01", "\ufb02", "\ufb00", "\ufb03", "\ufb04",   # fi fl ff ffi ffl
    "\ufb06", "\u0132", "\u01c6", "\u33a2", "\u2116", "\u2121",  # st IJ dz km2 No TEL
]
HOMOGLYPHS = sorted(CONFUSABLES)                       # 1 -> 1, but the text changes
FULLWIDTH = [                                          # 1 -> 1 via NFKC
    "\uff43", "\uff56", "\uff10", "\uff11", "\uff19",   # c v 0 1 9
    "\uff20", "\uff0e", "\uff0d", "\uff21",             # @ . - A
]
COMBINING = ["\u0301", "\u0308", "\u0327", "\u0330"]  # acute diaeresis cedilla tilde
ACCENTED = ["\xe9", "\xef", "\xe7", "\xf1", "\xfc", "\xe5", "\xf8"]  # NFKC-stable
BIDI = ["\u202e", "\u2066", "\u200f"]                  # RLO, LRI, RLM
#: Digits that are not `[0-9]`. 1 -> 1, so they never move an offset on their
#: own; they are here for the case where they sit next to something that does.
FOREIGN_DIGITS = [                                     # ar deva thai fa beng
    "\u0661", "\u0967", "\u0e51", "\u06f1", "\u09e7",
]
#: Invisible marks: 1 -> 0, the same shape as ZERO_WIDTH but reached by a
#: different rule and `Mn`/`Lo` rather than `Cf`. The astral member is included
#: because a dropped surrogate pair is where an offset bug would hide.
INVISIBLE = [                                          # VS16 VS1 VS17 CGJ
    "\ufe0f", "\ufe00", "\U000e0100", "\u034f",
    "\u3164", "\uffa0", "\u180b",                      # Hangul fillers, MFVS
]
ASCII_BITS = [
    "SSN 123-45-6789", "card 3782 822463 10005", "j@example.com",
    "routing 021000021", " ", "\n", "abc", "0", "-", ".", "Case note: ",
    "accountNumber", "cvv 419", "192.168.1.77",
    # Dictated forms. The dictation view deletes separators, so these are the
    # fragments that make the offset map non-identity in a *second* way -- a
    # rewrite of a rewrite -- and they have to be fuzzed against the same
    # invariants as the ligatures and the zero-width drops.
    "e-l-e-a-n-o-r", "V-A-N-C-E", "e l e a n o r", "a-b-c",
    "Coca-Cola", "T-Mobile", "e-mail", "That's ",
    " dot ", " at ", "example",
]
ALPHABET = (
    ZERO_WIDTH + LIGATURES + HOMOGLYPHS + FULLWIDTH + COMBINING + ACCENTED
    + BIDI + FOREIGN_DIGITS + INVISIBLE + ASCII_BITS
)


def _fuzz(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append("".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 24))))
    return out


CASES = (
    _fuzz(20260725, 6000)
    + [
        "", " ", ZW, LIG, ZW + LIG, LIG + ZW, ZW + LIG + ZW,
        LIG * 50, ZW * 50, "caf\xe9" * 50, "\uff43\uff56\uff56 123",
        ZW + "cvv" + ZW + " 123", "caf\xe9 SSN 123-45-6789",
        RLO + "SSN 123-45-6789", "j\u043ehn@gm\u0430il.com",
        LIG + ZW + "SSN 123" + ZW + "-45-6789",
        # The classes added when the invisible-mark and foreign-digit rules
        # landed: a 1 -> 0 drop that is not `Cf`, and a 1 -> 1 fold, each
        # paired with the expansion they have to cancel against.
        "\ufe0f" + LIG, LIG + "\ufe0f", "\u034f" + LIG + "\u3164",
        "SSN 1\ufe0f23-45-67\u034f89",
        "SSN ١٢٣-٤٥-\u3164٦٧٨٩",
        "\U000e0100" * 20, "\uffa0" * 20,
    ]
)


# ------------------------------------------------------- 1. differential


def test_normalize_is_bit_identical_to_the_previous_implementation():
    for text in CASES:
        got = normalize(text)
        want_text, want_lower, want_start, want_end = _normalize_v1(text)
        assert got.text == want_text, repr(text)
        assert got.text_lower == want_lower, repr(text)
        assert np.array_equal(got.to_orig_start, want_start), repr(text)
        assert np.array_equal(got.to_orig_end, want_end), repr(text)


# ------------------------------------------------------- 2. offset invariants


def test_offset_map_invariants_hold_on_every_fuzz_case():
    for text in CASES:
        n = normalize(text)
        length = len(n.text)
        assert len(n.to_orig_start) == length, repr(text)
        assert len(n.to_orig_end) == length, repr(text)
        if not length:
            continue
        starts = n.to_orig_start
        assert np.all(np.diff(starts) >= 0), f"map not monotonic for {text!r}"
        assert starts[0] >= 0 and starts[-1] < len(text), repr(text)
        assert np.array_equal(n.to_orig_end, starts + 1), repr(text)
        # Every normalized character must be derivable from the original
        # character its map points at — the property redaction relies on.
        for i in range(0, length, max(1, length // 8)):
            source = text[int(starts[i]):int(n.to_orig_end[i])]
            assert n.text[i] in _normalize_char(source) or source.isascii(), (
                f"{n.text[i]!r} at {i} does not come from {source!r} in {text!r}"
            )


def test_derived_view_offset_invariants_hold_on_every_fuzz_case():
    """The same invariants for the *rewritten* views, which are weaker in one
    specific way: a derived character may map to a span WIDER than one original
    character, because ``derive`` points every character of a replacement at the
    whole match it came from. ``to_orig_end == to_orig_start + 1`` is therefore
    the one assertion above that must NOT be carried over -- asserting it would
    be asserting that no rewrite ever collapsed anything.

    What has to hold instead is coverage: the map stays monotonic and in bounds,
    so a finding's span still contains every original character that produced
    it. That is the property redaction rides on, and the dictation view is the
    first thing in the codebase to exercise it with a multi-character match.
    """
    for text in CASES:
        std = normalize(text)
        for view in (dictate(std), deobfuscate(dictate(std))):
            length = len(view.text)
            assert len(view.to_orig_start) == length, repr(text)
            assert len(view.to_orig_end) == length, repr(text)
            if not length:
                continue
            starts, ends = view.to_orig_start, view.to_orig_end
            assert np.all(np.diff(starts) >= 0), f"starts not monotonic: {text!r}"
            assert np.all(np.diff(ends) >= 0), f"ends not monotonic: {text!r}"
            assert np.all(ends > starts), f"empty source span: {text!r}"
            assert starts[0] >= 0 and ends[-1] <= len(text), repr(text)
            # And the public accessor agrees with the arrays it reads.
            assert view.to_original(0, length) == (int(starts[0]), int(ends[-1]))


def test_a_collapsed_run_maps_back_to_all_of_its_source():
    """The direction that would leak if it were wrong: too little, not too much.

    A finding over `eleanor` must cover every character of `e-l-e-a-n-o-r`.
    """
    text = "mail e-l-e-a-n-o-r@example.com now"
    view = dictate(normalize(text))
    i = view.text.index("eleanor")
    assert view.to_original(i, i + 7) == (5, 18)
    assert text[5:18] == "e-l-e-a-n-o-r"


def test_the_equal_length_shortcut_is_unsafe_and_is_not_used():
    """The documented counterexample, pinned so nobody re-derives it.

    A dropped zero-width space and an expanding ligature cancel in total
    length while shifting every offset. Any guard based on total length would
    hand back arange(2) here and redact one character to the left.
    """
    text = ZW + LIG
    n = normalize(text)
    assert len(n.text) == len(text) == 2
    assert n.text == "fi"
    assert list(n.to_orig_start) == [1, 1], "not the identity map"
    assert n.to_original(0, 2) == (1, 2)


def test_the_identity_map_is_taken_only_when_every_char_maps_one_to_one():
    one_to_one = normalize("caf\xe9 j\u043ehn \uff43\uff56\uff56")     # accents, homoglyph, fullwidth
    assert list(one_to_one.to_orig_start) == list(range(len(one_to_one.text)))
    dropped = normalize("ca" + ZW + "f\xe9")
    assert list(dropped.to_orig_start) != list(range(len(dropped.text)))
    expanded = normalize("ca" + LIG + "e")
    assert list(expanded.to_orig_start) != list(range(len(expanded.text)))


def test_accented_text_is_unchanged_and_identity_mapped():
    """The 76x case: `é` is already NFKC, so nothing is rewritten at all."""
    text = "Jos\xe9 Mart\xednez a t\xe9l\xe9phon\xe9 au 555-867-5309"
    n = normalize(text)
    assert n.text is text
    assert list(n.to_orig_start) == list(range(len(text)))


# ------------------------------------------------------- 3. end to end


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def test_findings_slice_the_original_exactly(redactor):
    """`original[f.start:f.end] == f.matched_text` for every finding."""
    checked = 0
    for text in CASES:
        for f in redactor.analyze(text):
            assert text[f.start:f.end] == f.matched_text, repr(text)
            assert 0 <= f.start < f.end <= len(text)
            checked += 1
    assert checked > 200, f"only {checked} findings fuzzed; too weak to conclude"


#: Frames whose value is delimited by something other than whitespace — a
#: quote pair, or a spoken connector. The fuzz alphabet above is built from
#: numeric entities, so these spans are otherwise never offset-checked, and
#: they are exactly the ones that gained a conditional group.
_DELIMITED_FRAMES = [
    'password: "{v}"',
    "The temporary password is: “{v}”",
    "password is set to {v}",
    "passcode was reset to '{v}'",
    "pin is set to 4920 and the password is {v}",
    "My name is {n}",
    "Her legal name is: {n}",
    "cardmember name was {n}",
]
_FRAME_VALUES = ["Copper#Kettle9", "Tr0ub4dor&3", LIG + "reball9",
                 "Zephyr-Quill-42", "P@ss" + ZW + "w0rd_2026!"]
_FRAME_NAMES = ["Aisha Patel", LIG + "ona Sato", "Marcus" + ZW + " Whitfield",
                "Colin O’Rourke"]


@pytest.mark.parametrize("prefix", ["", ZW, "\u00ad", "\ufeff", "  "])
def test_quoted_and_spoken_values_slice_the_original_exactly(redactor, prefix):
    """The invariant on the spans whose delimiter is a quote, not a space.

    A conditional group gives up the closing quote on backtracking, and a
    ligature or a zero-width character moves every offset after it. Both at
    once is where an off-by-one would hide: the redacted text would still look
    redacted while the mask sat one character off the value.
    """
    checked = 0
    for frame in _DELIMITED_FRAMES:
        for value in _FRAME_VALUES:
            for name in _FRAME_NAMES:
                text = prefix + frame.format(v=value, n=name)
                for f in redactor.analyze(text):
                    assert text[f.start:f.end] == f.matched_text, repr(text)
                    assert 0 <= f.start < f.end <= len(text)
                    checked += 1
    assert checked > 100, f"only {checked} findings fuzzed; too weak to conclude"


_NOISE = ZERO_WIDTH + BIDI + COMBINING


@pytest.mark.parametrize(
    "prefix,entity,digits",
    [
        ("Verified SSN ", "123-45-6789", "123456789"),
        ("Amex card ", "378282246310005", "378282246310005"),
        ("card number ", "4111 1111 1111 1111", "4111111111111111"),
        ("routing number ", "021000021", "021000021"),
    ],
)
def test_an_obfuscated_entity_is_actually_removed(redactor, prefix, entity, digits):
    """The failure a wrong offset map produces: output that *looks* redacted.

    Noise is injected between the entity's characters, so detection runs on a
    view whose offsets differ from the original's at every position after the
    first insertion. If the map were wrong the mask would land beside the
    number rather than on it and the digits would survive — visibly redacted,
    actually leaked.

    Only cases the redactor *detected* are asserted on. Some noise (a
    combining mark, which is neither a confusable nor a format character)
    survives normalization and legitimately breaks the digit run; that is a
    recall question and not what this test is about. The count guards against
    the whole thing quietly becoming vacuous.
    """
    rng = random.Random(4242)
    detected = 0
    for _ in range(300):
        noisy = "".join(
            ch + (rng.choice(_NOISE) if rng.random() < 0.4 else "") for ch in entity
        )
        text = f"Case note: {prefix}{noisy} on file."
        result = redactor.redact(text)
        if not result.findings:
            continue
        detected += 1
        surviving = "".join(
            c for c in unicodedata.normalize("NFKC", result.redacted_text) if c.isdigit()
        )
        assert digits not in surviving, (
            f"{digits} survived redaction of {text!r} -> {result.redacted_text!r}"
        )
    assert detected > 30, f"only {detected}/300 detected; the assertion proves little"
