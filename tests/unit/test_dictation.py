"""The dictation view: spelled-out letter runs.

The adversarial pairs are the point of this file. Every construct that must now
collapse is stated next to the near-miss that must not, because the whole risk
of this feature is a rule that cannot tell `e-l-e-a-n-o-r` from `Coca-Cola`.
"""
from __future__ import annotations

import re
import time
from dataclasses import replace

import pytest

from amex_pii_redactor import Redactor, RedactorConfig
from amex_pii_redactor.engine import Redactor as _Engine
from amex_pii_redactor.normalize import deobfuscate, dictate, normalize
from amex_pii_redactor.normalize.dictation import _SPELLED_SEPARATOR, _applicable
from amex_pii_redactor.recognizers import (
    DEOBF_VIEW,
    DICTATION_VIEW,
    STD_VIEW,
    PatternDef,
    PatternRecognizer,
)


def _view(text: str) -> str:
    return dictate(normalize(text)).text


# --------------------------------------------------------------- unit: rules

#: (input, expected view). The form that must collapse.
MUST_COLLAPSE = [
    ("e-l-e-a-n-o-r", "eleanor"),
    ("V-A-N-C-E", "VANCE"),
    ("E-L-E-A-N-O-R", "ELEANOR"),
    ("c-o-m", "com"),                       # exactly three letters, the minimum
    ("e.l.e.a.n.o.r", "eleanor"),           # dots instead of hyphens
    ("E L E A N O R", "ELEANOR"),           # spaces instead of hyphens
    ("spelled v-a-n-c-e ok", "spelled vance ok"),
    ("That's E-L-E-A-N-O-R, then V-A-N-C-E", "That's ELEANOR, then VANCE"),
    # The last separator of a run is the one an earlier draft left behind.
    ("a-b-c", "abc"),
    ("a-b-c-d-e-f-g-h", "abcdefgh"),
]

#: The near-miss that must NOT collapse. Two single letters is every hyphenated
#: word in the language; three is somebody spelling something out.
MUST_NOT_COLLAPSE = [
    "A-1",              # a letter and a digit
    "X-Ray",            # second token is a word
    "T-Mobile",
    "e-mail",
    "Coca-Cola",        # both tokens are words
    "DL-83920194-OR",   # two-letter tokens around a number
    "a-b",              # only two single letters
    "A-B",
    "1-2-3",            # digits, not letters
    "a-1-b",            # a digit breaks the run
    "co-op",
    "S-corp",
    "well-known",
    "x-ray-machine",
    "F-16",
    "3-D",
    "U-2",
    "-e",
    "e-",
    "Mendez-Ortiz",
    "follow-up scheduled",
    "e-mail j at example dot com",
]


@pytest.mark.parametrize(("text", "expected"), MUST_COLLAPSE)
def test_a_spelled_run_collapses(text, expected):
    assert _view(text) == expected


@pytest.mark.parametrize("text", MUST_NOT_COLLAPSE)
def test_a_near_miss_is_left_alone(text):
    assert _view(text) == text


def test_a_run_of_two_is_not_a_run():
    """The three-letter minimum, stated as the boundary it is."""
    assert _view("a-b") == "a-b"
    assert _view("a-b-c") == "abc"


def test_a_document_with_no_separator_skips_the_pass():
    """The literal precheck: one `analyze` per cell is the tabular path."""
    norm = normalize("378282246310005")
    assert list(_applicable(norm)) == []
    assert dictate(norm) is norm


def test_a_document_with_no_spelled_run_returns_the_same_view():
    """Identity, not an equal copy — the engine tests `is` to skip a view."""
    norm = normalize("Coca-Cola and a T-Mobile e-mail.")
    assert list(_applicable(norm)) != []      # the precheck does not save us
    assert dictate(norm) is norm              # but the rule matches nothing


# ------------------------------------------------------------- offset mapping


def test_the_view_maps_every_character_back_to_the_original():
    text = "call e-l-e-a-n-o-r now"
    view = dictate(normalize(text))
    assert view.text == "call eleanor now"
    assert len(view.to_orig_start) == len(view.text)
    for i, ch in enumerate(view.text):
        start, end = int(view.to_orig_start[i]), int(view.to_orig_end[i])
        assert 0 <= start < end <= len(text)
        assert ch in text[start:end], f"{ch!r} at {i} not in {text[start:end]!r}"


def test_a_span_over_collapsed_text_covers_the_whole_spelled_run():
    """The safety direction: a collapsed run maps back to all of its source.

    `derive` maps every emitted character to the span of the whole match, so a
    finding covering `eleanor` covers `e-l-e-a-n-o-r` in the original. Redacting
    less than the run is the failure that would leak.
    """
    text = "call e-l-e-a-n-o-r now"
    view = dictate(normalize(text))
    i = view.text.index("eleanor")
    start, end = view.to_original(i, i + len("eleanor"))
    assert text[start:end] == "e-l-e-a-n-o-r"


# ----------------------------------------------------------- engine plumbing


def test_the_dictation_view_is_only_built_when_a_rule_fired():
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert DICTATION_VIEW not in r._build_views("no spelled runs at all here")
        assert DICTATION_VIEW in r._build_views("spelled e-l-e-a-n-o-r here")


def test_deobfuscation_is_derived_from_the_dictation_view():
    """The composition the spelled-out address depends on."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        views = r._build_views("mail e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m")
        assert "eleanor dot vance at example dot com" in views[DICTATION_VIEW].text
        assert "eleanor.vance@example.com" in views[DEOBF_VIEW].text


_DICTATED = "mail e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m now"


def test_disabling_dictation_removes_the_view():
    cfg = replace(RedactorConfig.pattern_only(), dictation=False)
    with Redactor(cfg) as r:
        assert DICTATION_VIEW not in r._build_views("spelled e-l-e-a-n-o-r here")
        assert r.analyze(_DICTATED) == []
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert [f.sde_id for f in r.analyze(_DICTATED)] == ["SDE_45"]


def test_a_recognizer_reading_the_dictation_view_must_also_read_std():
    """The derived view is absent whenever no rule fired, so a recognizer that
    read only it would silently see nothing at all."""
    with pytest.raises(ValueError, match="must also read"):
        PatternRecognizer("SDE_45", [PatternDef("x", 0.9)], views=(DICTATION_VIEW,))


# --------------------------------------------------------------- end to end


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Email me at e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m please",
            "e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m",
        ),
        # A hyphenated local part is already legal email syntax and matches on
        # the standard view too; this case is here for the offsets, which the
        # dictation view must not disturb.
        ("contact e-l-e-a-n-o-r@example.com today", "e-l-e-a-n-o-r@example.com"),
        # Spaces are not, so this one reaches the grammar only through the view.
        ("contact e l e a n o r@example.com today", "e l e a n o r@example.com"),
        ("write to eleanor dot v-a-n-c-e at example dot com", None),
    ],
)
def test_a_dictated_address_is_found_and_spans_the_original(text, expected):
    with Redactor(RedactorConfig.pattern_only()) as r:
        findings = [f for f in r.analyze(text) if f.sde_id == "SDE_45"]
        assert len(findings) == 1, text
        f = findings[0]
        assert text[f.start:f.end] == f.matched_text
        if expected is not None:
            assert f.matched_text == expected


def test_the_redacted_output_keeps_no_fragment_of_the_address():
    text = "Email me at e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m please"
    with Redactor(RedactorConfig.pattern_only()) as r:
        out = r.redact(text).redacted_text
    assert out == "Email me at <EMAIL_ADDRESS> please"
    for fragment in ("eleanor", "e-l-e", "v-a-n-c-e", "example"):
        assert fragment not in out


# --------------------------------------------------------------- differential


def _spans(redactor, text):
    return [(f.sde_id, f.start, f.end, round(f.score, 9)) for f in redactor.analyze(text)]


def test_dictation_changes_nothing_on_text_without_a_spelled_run(
    differential_texts, monkeypatch
):
    """The gate the brief states: a view must not touch text it does not target.

    Old path vs new over all ten corpora plus the adversarial strings, through
    the whole pipeline including view construction.
    """
    def old_build_views(self, text):
        std = normalize(text)
        views = {STD_VIEW: std}
        if self._needs_deobf:
            deobf = deobfuscate(std)
            if deobf is not std:
                views[DEOBF_VIEW] = deobf
        return views

    with Redactor(RedactorConfig.pattern_only()) as r:
        after = [_spans(r, t) for t in differential_texts]
        monkeypatch.setattr(_Engine, "_build_views", old_build_views)
        for text, was in zip(differential_texts, after):
            assert was == _spans(r, text), f"dictation changed {text[:60]!r}"


def test_no_corpus_document_is_rewritten_at_all(differential_texts):
    """Stronger and cheaper than the differential: the view is never even built.

    If a labeled corpus ever grows a document with a spelled-out run this fails
    rather than silently widening what the differential above is asserting over.
    """
    rewritten = []
    for text in differential_texts:
        norm = normalize(text)
        if dictate(norm) is not norm:
            rewritten.append(text)
    assert rewritten == [], rewritten[:3]


# --------------------------------------------------------------------- ReDoS


@pytest.mark.parametrize(
    "blob",
    [
        "a-" * 50_000,                  # a maximal spelled run, 100 KB
        "a-b-c " * 20_000,              # runs separated by runs
        "-" * 100_000,                  # separators with no letters
        " " * 100_000,
        "." * 100_000,
        "ab-" * 33_000,                 # every left letter fails the lone test
        ("Coca-Cola " * 10_000),        # every candidate rejected late
        "a" * 100_000,
    ],
)
def test_the_spelled_rule_cannot_backtrack_catastrophically(blob):
    """No quantifier in the pattern at all — one character class and fixed-width
    lookarounds — so this pins the property rather than hoping for it."""
    t0 = time.perf_counter()
    _SPELLED_SEPARATOR.findall(blob)
    assert time.perf_counter() - t0 < 5.0, len(blob)


@pytest.mark.parametrize(
    "blob",
    ["a-" * 50_000, "Coca-Cola " * 10_000, "e-l-e-a-n-o-r " * 8_000],
)
def test_the_whole_pipeline_stays_bounded_on_dictation_spam(blob):
    with Redactor(RedactorConfig.pattern_only()) as r:
        t0 = time.perf_counter()
        r.analyze(blob)
        assert time.perf_counter() - t0 < 10.0, len(blob)


def test_the_pattern_has_no_quantifier():
    """The ReDoS argument above is structural; this is what makes it checkable."""
    assert not re.search(r"[*+]|\{\d", _SPELLED_SEPARATOR.pattern)
