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
"""
from __future__ import annotations

import unicodedata

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import normalize

MAX_CODE_POINT = 0x110000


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
