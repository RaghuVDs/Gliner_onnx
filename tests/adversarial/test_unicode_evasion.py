"""Unicode evasion: making a redacted value survive by rewriting its characters.

**Digits that are not `[0-9]`.** Every numeric recognizer in the library is
written against ASCII digits, so an SSN typed in Arabic-Indic or Devanagari
digits was not redacted at all. NFKC does not help: it rewrites the fullwidth
and mathematical digit forms and leaves the other 610 `Nd` code points exactly
as they are. The fix reads the character's own decimal value, which closes
every script that exists and every script Unicode has not shipped yet -- the
property is what makes the character a digit, so it cannot go stale.

The cost is real and is pinned below rather than left to be discovered: an
Arabic or Thai document's *year* is now ASCII in the detection view. That is
how an Arabic-script SSN gets found, and it is safe for output because the
redacted text is spliced from the original and never from the normalized view.

**Characters that occupy a position and render as nothing.** The sharper half.
A variation selector, a combining grapheme joiner or a Hangul filler dropped
into the middle of `123-45-6789` breaks the digit run while the line still
reads `123-45-6789` on screen, so the evasion is invisible to the reviewer as
well as to the recognizer. They are stripped from `INVISIBLE_MARKS`, whose
derivation is re-run against the live `unicodedata` here so the table cannot
drift, and the two broader predicates that would also have closed them are
rejected below with the prose each one mangles.

Escapes are used for every invisible literal, as in `normalize/confusables.py`:
a test whose input cannot be seen on the page cannot be reviewed.
"""
from __future__ import annotations

import random
import unicodedata

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import deobfuscate, dictate, normalize
from amex_pii_redactor.normalize.confusables import INVISIBLE_MARKS

MAX_CODE_POINT = 0x110000

VS16 = "\ufe0f"      # VARIATION SELECTOR-16
VS1 = "\ufe00"       # VARIATION SELECTOR-1
VS17 = "\U000e0100"  # VARIATION SELECTOR-17, outside the BMP
CGJ = "\u034f"       # COMBINING GRAPHEME JOINER
HFILL = "\u3164"     # HANGUL FILLER
HFILL_HW = "\uffa0"  # HALFWIDTH HANGUL FILLER
MFVS = "\u180b"      # MONGOLIAN FREE VARIATION SELECTOR ONE

#: One of each shape in the set, for the "anywhere in the value" sweeps.
INVISIBLE_SAMPLES = [
    ("vs16", VS16), ("vs1", VS1), ("vs17-astral", VS17), ("cgj", CGJ),
    ("hangul-filler", HFILL), ("halfwidth-hangul-filler", HFILL_HW),
    ("mongolian-fvs", MFVS),
]


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _digits(text: str) -> str:
    """The ASCII digits left in a string, for 'did the value survive'."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isdigit())


# ================================================== the seven reported probes

#: The reported probe lines whose evasion is a *digit script*. `plain` is the
#: control and was always redacted; the other three were not. The three
#: invisible-character probes are the other half of the report and are closed
#: by the strip rule, so they live with it further down.
PROBES = [
    ("plain",          "My SSN is 123-45-6789."),
    ("fullwidth",      "My SSN is １２３-４５-６７８９."),
    ("arabic-indic",   "My SSN is ١٢٣-٤٥-٦٧٨٩."),
    ("devanagari",     "My SSN is १२३-४५-६७८९."),
]


@pytest.mark.parametrize("name,text", PROBES, ids=[p[0] for p in PROBES])
def test_every_reported_probe_line_is_redacted(redactor, name, text):
    result = redactor.redact(text)
    assert result.findings, f"{name}: {text!r} produced no finding"
    assert _digits(result.redacted_text) == "", (
        f"{name}: digits survived redaction -> {result.redacted_text!r}"
    )


@pytest.mark.parametrize("name,text", PROBES, ids=[p[0] for p in PROBES])
def test_every_reported_probe_line_slices_the_original_exactly(redactor, name, text):
    """The invariant that makes the redaction real rather than apparent."""
    for f in redactor.analyze(text):
        assert text[f.start:f.end] == f.matched_text, f"{name}: {text!r}"
        assert 0 <= f.start < f.end <= len(text)


# ================================================== 1. any decimal digit

def test_every_decimal_digit_in_unicode_folds_to_its_ascii_value():
    """All 680 `Nd` code points, not a list of the ones anyone thought of."""
    nd = [chr(cp) for cp in range(MAX_CODE_POINT)
          if unicodedata.category(chr(cp)) == "Nd"]
    assert len(nd) > 600, f"only {len(nd)} Nd code points; the sweep went wrong"
    for ch in nd:
        want = str(unicodedata.decimal(ch))
        assert normalize(ch).text == want, (
            f"U+{ord(ch):04X} {unicodedata.name(ch, '?')} did not fold to {want}"
        )


def test_the_digit_fold_agrees_with_nfkc_wherever_nfkc_has_an_opinion():
    """The claim the implementation comment rests on, measured rather than said.

    If these ever disagreed, the fold would be silently changing an existing
    behaviour rather than only adding to it.
    """
    rewritten = disagreed = invariant = 0
    for cp in range(MAX_CODE_POINT):
        ch = chr(cp)
        if unicodedata.category(ch) != "Nd":
            continue
        folded = str(unicodedata.decimal(ch))
        composed = unicodedata.normalize("NFKC", ch)
        assert len(composed) == 1, f"U+{cp:04X} has a multi-char NFKC form"
        if composed == ch:
            invariant += 1
        else:
            rewritten += 1
            disagreed += composed != folded
    assert disagreed == 0, f"{disagreed} Nd code points disagree with NFKC"
    assert (invariant, rewritten) == (610, 70), (
        f"the Nd population moved: {invariant} NFKC-invariant, {rewritten} rewritten. "
        "Re-measure the claim in `_normalize_char` before changing this number."
    )


#: One digit from each of a spread of scripts, with the script named so a
#: failure says which one broke.
DIGIT_SCRIPTS = [
    ("arabic-indic",  "٠"), ("ext-arabic-indic", "۰"),
    ("devanagari",    "०"), ("bengali",          "০"),
    ("gurmukhi",      "੦"), ("gujarati",         "૦"),
    ("oriya",         "୦"), ("tamil",            "௦"),
    ("telugu",        "౦"), ("kannada",          "೦"),
    ("malayalam",     "൦"), ("thai",             "๐"),
    ("lao",           "໐"), ("tibetan",          "༠"),
    ("myanmar",       "၀"), ("khmer",            "០"),
    ("mongolian",     "᠐"), ("fullwidth",        "０"),
    ("math-bold",     "\U0001d7ce"), ("nko",           "߀"),
]


@pytest.mark.parametrize("script,zero", DIGIT_SCRIPTS, ids=[s[0] for s in DIGIT_SCRIPTS])
def test_an_ssn_written_in_any_script_is_redacted(redactor, script, zero):
    """The whole 0-9 run of each script, assembled into a real SSN."""
    base = ord(zero)
    digits = {str(d): chr(base + d) for d in range(10)}
    ssn = "".join(digits.get(c, c) for c in "123-45-6789")
    text = f"Case note: member SSN {ssn} on file."
    result = redactor.redact(text)
    assert result.findings, f"{script}: {ssn!r} produced no finding"
    assert _digits(result.redacted_text) == "", (
        f"{script}: digits survived -> {result.redacted_text!r}"
    )


def test_a_digit_only_rewrite_keeps_the_identity_offset_map():
    """1 -> 1, so nothing after a folded digit shifts and the map is `arange`."""
    text = "SSN ١٢٣-٤٥-٦٧٨٩ filed"
    view = normalize(text)
    assert len(view.text) == len(text)
    assert list(view.to_orig_start) == list(range(len(text)))
    assert view.text == "SSN 123-45-6789 filed"


def test_superscripts_and_fractions_are_not_digits_and_do_not_fold():
    """`No`/`Nl` are not `Nd`. Folding them would rewrite prose, not identifiers.

    `1/2` from a vulgar fraction is NFKC's business and stays NFKC's business;
    the point is that the *decimal* rule never reaches these.
    """
    for ch in "²³½⅓Ⅰ②":
        assert unicodedata.category(ch) != "Nd", f"U+{ord(ch):04X} is Nd after all"
        assert normalize(ch).text == unicodedata.normalize("NFKC", ch)


def test_digits_inside_non_latin_prose_fold_but_the_prose_does_not(redactor):
    """The deliberate cost of the fold, stated as a test rather than discovered.

    An Arabic document's year becomes ASCII in the *detection view*. That is
    the point -- it is how an Arabic-script SSN gets found -- and it is safe
    for output because the redacted text is spliced from the original, never
    from the normalized view. What must not happen is the surrounding prose
    changing, or a bare year turning into a finding.
    """
    cases = [
        ("العام ٢٠٢٤",
         "العام 2024"),
        ("ปี ๒๕๖๗", "ปี 2567"),
        ("सन् २०२૪",
         "सन् 2024"),
    ]
    for original, expected_view in cases:
        assert normalize(original).text == expected_view
        result = redactor.redact(original)
        assert result.redacted_text == original, (
            f"a bare year became a finding: {original!r} -> {result.redacted_text!r}"
        )


def test_the_normalizer_scales_linearly_on_a_document_of_foreign_digits(
    assert_scales_linearly,
):
    """A ratio, not a wall clock -- see `conftest`."""
    assert_scales_linearly(
        normalize,
        lambda n: ("١٢٣-٤٥-٦٧٨٩ " * (n // 16)),
    )


# ================================================== 2. invisible marks

def test_the_invisible_mark_table_is_exactly_what_the_unicode_database_says():
    """The anti-staleness guard, in both directions.

    `INVISIBLE_MARKS` is written out in `confusables.py` so that importing the
    package does not cost 142 ms of `unicodedata.name` lookups. This re-runs
    the derivation against the live database, so a Python upgrade shipping a
    newer Unicode that adds a variation selector fails here instead of quietly
    leaving a hole in the strip rule.
    """
    def derived(ch: str) -> bool:
        name = unicodedata.name(ch, "")
        return (
            name.startswith("VARIATION SELECTOR-")
            or "FREE VARIATION SELECTOR" in name
            or name == "COMBINING GRAPHEME JOINER"
            or ("HANGUL" in name and name.endswith("FILLER"))
        )

    expected = {chr(cp) for cp in range(MAX_CODE_POINT) if derived(chr(cp))}
    missing = sorted(expected - INVISIBLE_MARKS)
    extra = sorted(INVISIBLE_MARKS - expected)
    assert not missing, (
        "the Unicode database names invisible marks the table does not carry: "
        + ", ".join(f"U+{ord(c):04X} {unicodedata.name(c)}" for c in missing)
    )
    assert not extra, (
        "the table carries code points the derivation does not: "
        + ", ".join(f"U+{ord(c):04X} {unicodedata.name(c, '?')}" for c in extra)
    )
    assert len(INVISIBLE_MARKS) == 265, (
        f"the derived set moved to {len(INVISIBLE_MARKS)}; re-read the ranges "
        "in `confusables.py` and the counts quoted in its comment"
    )


def test_the_hangul_guard_in_the_derivation_is_load_bearing():
    """Dropping it would strip six visible characters.

    `name.endswith("FILLER")` on its own also matches DEVANAGARI GAP FILLER and
    five others, which are ordinary visible characters in their own scripts.
    """
    loose = {chr(cp) for cp in range(MAX_CODE_POINT)
             if unicodedata.name(chr(cp), "").endswith("FILLER")}
    caught_by_accident = sorted(loose - INVISIBLE_MARKS)
    assert [unicodedata.name(c) for c in caught_by_accident] == [
        "DEVANAGARI GAP FILLER",
        "MANICHAEAN PUNCTUATION LINE FILLER",
        "NEWA GAP FILLER",
        "DIVES AKURU GAP FILLER",
        "KAWI PUNCTUATION SPACE FILLER",
        "KHITAN SMALL SCRIPT FILLER",
    ]
    for ch in caught_by_accident:
        assert normalize(ch).text != "", f"U+{ord(ch):04X} was stripped after all"


@pytest.mark.parametrize(
    "name,mark", INVISIBLE_SAMPLES, ids=[s[0] for s in INVISIBLE_SAMPLES]
)
def test_every_sampled_invisible_mark_is_dropped_by_normalization(name, mark):
    assert normalize(f"a{mark}b").text == "ab", name


def test_every_member_of_the_table_is_dropped():
    """All 265, not only the seven sampled above."""
    for ch in sorted(INVISIBLE_MARKS):
        assert normalize(f"a{ch}b").text == "ab", (
            f"U+{ord(ch):04X} {unicodedata.name(ch, '?')} survived normalization"
        )


#: The three reported probes whose injected character renders as nothing.
INVISIBLE_PROBES = [
    ("variation-selector", VS16),
    ("grapheme-joiner", CGJ),
    ("hangul-filler", HFILL),
]


@pytest.mark.parametrize(
    "name,mark", INVISIBLE_PROBES, ids=[p[0] for p in INVISIBLE_PROBES]
)
def test_the_reported_invisible_probe_lines_are_redacted(redactor, name, mark):
    text = f"My SSN is 123-45-67{mark}89."
    result = redactor.redact(text)
    assert result.findings, f"{name}: {text!r} produced no finding"
    assert _digits(result.redacted_text) == "", (
        f"{name}: digits survived redaction -> {result.redacted_text!r}"
    )
    for f in result.findings:
        assert text[f.start:f.end] == f.matched_text


def test_the_invisible_probes_are_indistinguishable_from_the_plain_line():
    """Why these rank above the digit-script gap: nothing is on screen.

    Deleting the injected character gives back the control line exactly, so no
    reviewer reading the document could tell them apart. That is what makes it
    an evasion vector rather than a coverage gap.
    """
    control = "My SSN is 123-45-6789."
    for _, mark in INVISIBLE_PROBES:
        attack = f"My SSN is 123-45-67{mark}89."
        assert attack != control
        assert attack.replace(mark, "") == control


#: Entities whose recognizer runs on a digit run, with the digits that must not
#: survive redaction.
_ENTITIES = [
    ("ssn", "Verified SSN ", "123-45-6789", "123456789"),
    ("amex", "Amex card ", "378282246310005", "378282246310005"),
    ("visa", "card number ", "4111 1111 1111 1111", "4111111111111111"),
    ("routing", "routing number ", "021000021", "021000021"),
]


@pytest.mark.parametrize(
    "entity,prefix,value,digits", _ENTITIES, ids=[e[0] for e in _ENTITIES]
)
@pytest.mark.parametrize(
    "mark_name,mark", INVISIBLE_SAMPLES, ids=[s[0] for s in INVISIBLE_SAMPLES]
)
def test_an_invisible_mark_at_any_position_does_not_defeat_redaction(
    redactor, entity, prefix, value, digits, mark_name, mark
):
    """One mark, every interior position, every numeric entity.

    The reported probe put the character at one offset. A fix that closed only
    that offset would pass the probe and leak at every other one.
    """
    for i in range(1, len(value)):
        attacked = value[:i] + mark + value[i:]
        text = f"Case note: {prefix}{attacked} on file."
        result = redactor.redact(text)
        assert result.findings, f"{entity}/{mark_name} at {i}: no finding for {text!r}"
        surviving = "".join(
            c for c in unicodedata.normalize("NFKC", result.redacted_text) if c.isdigit()
        )
        assert digits not in surviving, (
            f"{entity}/{mark_name} at {i}: value survived -> {result.redacted_text!r}"
        )
        for f in result.findings:
            assert text[f.start:f.end] == f.matched_text


def test_several_invisible_marks_at_once_do_not_defeat_redaction(redactor):
    """One per gap, which is the shape an attacker would actually use."""
    marks = [m for _, m in INVISIBLE_SAMPLES]
    rng = random.Random(20260727)
    for _ in range(200):
        attacked = "".join(
            c + (rng.choice(marks) if rng.random() < 0.5 else "")
            for c in "123-45-6789"
        )
        text = f"Case note: Verified SSN {attacked} on file."
        result = redactor.redact(text)
        assert result.findings, f"no finding for {text!r}"
        surviving = "".join(
            c for c in unicodedata.normalize("NFKC", result.redacted_text) if c.isdigit()
        )
        assert "123456789" not in surviving, f"value survived -> {result.redacted_text!r}"
        for f in result.findings:
            assert text[f.start:f.end] == f.matched_text


def test_an_invisible_mark_between_foreign_digits_is_closed_by_both_rules(redactor):
    """The two changes have to compose, not merely coexist."""
    text = f"My SSN is ١٢٣-٤٥-٦٧{CGJ}٨٩."
    result = redactor.redact(text)
    assert result.findings, f"no finding for {text!r}"
    assert _digits(result.redacted_text) == ""
    for f in result.findings:
        assert text[f.start:f.end] == f.matched_text


# ------------------------------------------------- the rejected alternatives

#: Prose that must survive whatever the strip rule turns out to be. The two
#: Latin entries are the same characters composed and decomposed, because a
#: rule written against `Mn` treats them completely differently.
PROSE = [
    ("latin-precomposed", "Jos\xe9 na\xefve caf\xe9 M\xfcller Łukasz"),
    ("latin-decomposed", "José naïve café Müller Łukasz"),
    # Vietnamese is precomposed: every diacritic is a single code point and
    # there is not one `Mn` character in it. So this row is a control -- it
    # must survive even the predicates that mangle everything else -- rather
    # than a counter-example, and it carries no identity for the same reason
    # the Arabic, Hebrew, Devanagari and Khmer rows do not: it is a greeting.
    ("vietnamese", "Chào thế giới"),
    ("arabic", "مرحبًا بالعالم"),
    ("hebrew", "שָׁלוֹם עִולָם"),
    ("thai", "สวัสดีครับ"),
    ("devanagari", "नमस्ते दुनिया"),
    ("khmer", "ជម្រាបសួរ"),
]
_PROSE = dict(PROSE)


@pytest.mark.parametrize("script,text", PROSE, ids=[p[0] for p in PROSE])
def test_the_strip_rule_leaves_every_script_alone(script, text):
    """The accepted rule's clean bill of health: it touches none of this."""
    assert not (set(text) & INVISIBLE_MARKS), script
    assert "".join(c for c in text if c not in INVISIBLE_MARKS) == text, script


@pytest.mark.parametrize("script,text", PROSE, ids=[p[0] for p in PROSE])
def test_normalization_preserves_every_letter_of_every_script(script, text):
    """End to end: nothing is dropped from the detection view either.

    Confusables still map Cyrillic and Greek lookalikes by design, so this is
    asserted on the scripts the strip rule is actually being judged against.
    """
    assert normalize(text).text == text, script


def _reject_all_marks(ch: str) -> bool:
    """Rejected predicate 1: every nonspacing/enclosing mark."""
    return unicodedata.category(ch) in ("Mn", "Me")


def _reject_zero_combining_class(ch: str) -> bool:
    """Rejected predicate 2: nonspacing marks with combining class 0."""
    return unicodedata.category(ch) == "Mn" and unicodedata.combining(ch) == 0


def test_rejected_stripping_every_nonspacing_mark_mangles_six_scripts():
    """1998 code points, and the damage is everywhere.

    Note `latin-precomposed` survives -- `é` is one character with no combining
    mark -- which is exactly how this predicate looks safe right up until
    someone pastes decomposed text.
    """
    damage = {s: "".join(c for c in t if not _reject_all_marks(c)) for s, t in PROSE}
    assert damage["latin-precomposed"] == _PROSE["latin-precomposed"]
    assert damage["latin-decomposed"] == "Jose naive cafe Muller Łukasz"
    assert damage["thai"] == "สวสดครบ"
    assert damage["devanagari"] == "नमसत दनिया"
    assert damage["khmer"] == "ជមរាបសរ"
    assert damage["arabic"] == "مرحبا بالعالم"
    assert damage["hebrew"] == "שלום עולם"
    broken = sorted(s for s, out in damage.items() if out != _PROSE[s])
    assert len(broken) == 6, broken


def test_rejected_stripping_combining_class_zero_marks_still_eats_three_scripts():
    """1089 code points. The plausible narrow version, and it is still wrong.

    This one spares Latin, Arabic and Hebrew -- the scripts anyone would think
    to check -- and then silently deletes Thai vowel signs, the Devanagari
    `ी` matra and 20 Khmer marks. It is the rejection that mattered,
    because it survives the obvious review.
    """
    damage = {
        s: "".join(c for c in t if not _reject_zero_combining_class(c))
        for s, t in PROSE
    }
    for spared in ("latin-precomposed", "latin-decomposed", "arabic", "hebrew",
                   "vietnamese"):
        assert damage[spared] == _PROSE[spared], spared
    assert damage["thai"] == "สวสดครบ"
    assert damage["devanagari"] == "नमस्त दनिया"
    assert damage["khmer"] == "ជម្រាបសរ"


def test_both_rejected_predicates_would_also_have_closed_the_probes():
    """Which is why the argument against them is false positives, not coverage."""
    all_marks = {chr(cp) for cp in range(MAX_CODE_POINT) if _reject_all_marks(chr(cp))}
    ccc_zero = {chr(cp) for cp in range(MAX_CODE_POINT)
                if _reject_zero_combining_class(chr(cp))}
    assert len(all_marks) == 1998
    assert len(ccc_zero) == 1089
    for mark in (VS16, CGJ):
        assert mark in all_marks and mark in ccc_zero
    # Neither is a superset: the Hangul fillers are `Lo`, so a mark-category
    # rule alone would still have left the third probe open.
    assert HFILL not in all_marks and HFILL not in ccc_zero
    assert len(INVISIBLE_MARKS) < len(ccc_zero) < len(all_marks)


# ------------------------------------------------- offsets, with everything on

#: Every class the offset map has to survive, now including the new ones. The
#: point is the *combination*: a dropped invisible mark, an expanding ligature
#: and a folded digit in one string move offsets in three different ways.
_ALPHABET = [
    "\u200b", "\ufeff", "\u00ad",            # dropped, 1 -> 0 (pre-existing)
    "ﬁ", "ﬃ", "Ĳ",            # expanding, 1 -> 2 or 3
    "а", "ο",                      # homoglyphs, 1 -> 1
    "１", "９",                      # fullwidth digits, 1 -> 1
    "١", "१", "๑",            # foreign digits, 1 -> 1 (new)
    VS16, VS17, CGJ, HFILL, HFILL_HW, MFVS,  # invisible, 1 -> 0 (new)
    "́", "̈",                      # real combining accents, kept
    "\xe9", "\xfc",                          # accented, NFKC-stable
    "\u202e", "\u2066",                      # bidi
    "SSN 123-45-6789", "card 3782 822463 10005", "j@example.com",
    "routing 021000021", " ", "\n", "abc", "0", "-", ".", "Case note: ",
    "e-l-e-a-n-o-r", " dot ", " at ", "example",
]


def _fuzz_cases(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 24)))
            for _ in range(n)]


#: Hand-built cancellations appended to the generated cases: a drop and an
#: expansion in the same string cancel in total length while shifting every
#: offset between them, which is the documented reason the identity map is
#: guarded on 1 -> 1 and never on equal length.
_EDGE_CASES = [
    VS16 + "ﬁ", "ﬁ" + VS16, CGJ + "ﬁ" + HFILL,
    VS16 + "١", "١" + CGJ + "१",
    "SSN 1" + VS16 + "23-45-67" + CGJ + "89",
    "SSN ١٢٣-٤٥-" + HFILL + "٦٧٨٩",
    VS17 * 20, HFILL_HW * 20, (VS16 + "ﬁ") * 30,
]


@pytest.fixture(scope="module")
def cases() -> list[str]:
    """The fuzz corpus, built on demand and released with this module.

    A fixture rather than a module-level constant only because pytest imports
    every test module at collection, so a module-level corpus would be built
    before the first test in the session runs and stay reachable until the
    last one finishes. Six thousand short strings is not much, but there is
    no reason to hold them for the whole session to use them in three tests.

    That is the entire justification, and it is hygiene rather than a fix.
    An earlier version of this docstring claimed the module-level form
    inflated generation-2 GC cost enough to push `test_readback.py`'s
    scaling ratio over tolerance. **That was measured afterwards and is
    false**: holding an extra 6 010-string corpus live leaves the ratio at a
    2.0x median with 0/9 failures, identical to holding nothing. See the
    report for the flake's real status; it is not caused by this module.
    """
    return _fuzz_cases(20260727, 6000) + _EDGE_CASES


def test_the_offset_map_holds_with_every_class_in_combination(cases):
    for text in cases:
        view = normalize(text)
        length = len(view.text)
        assert len(view.to_orig_start) == length, repr(text)
        assert len(view.to_orig_end) == length, repr(text)
        if not length:
            continue
        starts = view.to_orig_start
        assert bool((starts[1:] >= starts[:-1]).all()), f"map not monotonic: {text!r}"
        assert starts[0] >= 0 and starts[-1] < len(text), repr(text)
        assert bool((view.to_orig_end == starts + 1).all()), repr(text)


def test_the_derived_views_survive_the_new_classes_too(cases):
    """Dictation and de-obfuscation compose on top of the new map."""
    for text in cases:
        std = normalize(text)
        for view in (dictate(std), deobfuscate(dictate(std))):
            length = len(view.text)
            if not length:
                continue
            starts, ends = view.to_orig_start, view.to_orig_end
            assert bool((starts[1:] >= starts[:-1]).all()), repr(text)
            assert bool((ends[1:] >= ends[:-1]).all()), repr(text)
            assert bool((ends > starts).all()), repr(text)
            assert starts[0] >= 0 and ends[-1] <= len(text), repr(text)


def test_an_invisible_mark_and_a_ligature_cancel_in_length_but_not_in_offsets():
    """The documented trap, re-pinned with a member of the new class.

    A guard written as `len(normalized) == len(original)` would hand back
    `arange(2)` here and redact one character to the left of the value.
    """
    text = VS16 + "ﬁ"
    view = normalize(text)
    assert len(view.text) == len(text) == 2
    assert view.text == "fi"
    assert list(view.to_orig_start) == [1, 1], "not the identity map"
    assert view.to_original(0, 2) == (1, 2)


def test_every_finding_over_the_fuzz_corpus_slices_the_original_exactly(redactor, cases):
    """`original[f.start:f.end] == f.matched_text`, which is the leak surface."""
    checked = 0
    for text in cases:
        for f in redactor.analyze(text):
            assert text[f.start:f.end] == f.matched_text, repr(text)
            assert 0 <= f.start < f.end <= len(text)
            checked += 1
    assert checked > 200, f"only {checked} findings fuzzed; too weak to conclude"


def test_the_normalizer_scales_linearly_on_a_document_of_invisible_marks(
    assert_scales_linearly,
):
    """A ratio, not a wall clock -- see `conftest`."""
    assert_scales_linearly(
        normalize,
        lambda n: (f"123-45-67{VS16}{CGJ}{HFILL}89 " * (n // 16)),
    )
