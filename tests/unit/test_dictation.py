"""The dictation view: spelled-out letter runs and interrupted digit groups.

The adversarial pairs are the point of this file. Every construct that must now
collapse is stated next to the near-miss that must not, because the whole risk
of this feature is a rule that cannot tell `e-l-e-a-n-o-r` from `Coca-Cola`, or
a dictated pause from a column of a fixed-width report.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import replace

import pytest

from amex_pii_redactor import Redactor, RedactorConfig
from amex_pii_redactor.engine import Redactor as _Engine
from amex_pii_redactor.normalize import deobfuscate, dictate, normalize
from amex_pii_redactor.normalize.dictation import (
    _DIGIT_PAUSE,
    _GLUE,
    _LETTER_SEP,
    _SPELLED_SEPARATOR,
    _applicable,
)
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


# ------------------------------------------------- unit: interrupted digits

#: A pause the existing `SEP_RUN` (which caps a run at three) cannot cross.
PAUSE_COLLAPSES = [
    ("3782... 822463... 10005", "3782 822463 10005"),
    ("4111.... 1111", "4111 1111"),
    ("021 ... 000", "021 000"),
    ("555 . . . 1234", "555 1234"),
    ("3782\t...\t822463", "3782 822463"),
]

#: The near-miss. Every one of these is a shape that would become a candidate
#: if the separator class had simply been widened instead.
PAUSE_REFUSED = [
    "3782...822463",          # three chars: SEP_RUN already crosses it
    "3782.. 822463",          # three chars
    "at 14:32... 5551234",    # two-digit group before the pause -> a clock
    "1.2.3... 456",           # two-digit group -> a version string
    "totals 1234    5678",    # four spaces, no dot -> column alignment
    "1234\t\t\t\t5678",       # tabs, no dot -> column alignment
    "4111 1111. logged 1111",  # the historical leak shape: no digit after
    "3782...\n822463",        # a newline says these are different numbers
    "12... 345",              # two digits before
    "123... 45",              # two digits after
    "123" + "." * 40 + "456",  # longer than the bound
]


@pytest.mark.parametrize(("text", "expected"), PAUSE_COLLAPSES)
def test_an_interrupted_digit_group_is_rejoined(text, expected):
    assert _view(text) == expected


@pytest.mark.parametrize("text", PAUSE_REFUSED)
def test_a_pause_near_miss_is_left_alone(text):
    assert _view(text) == text


def test_the_ellipsis_character_works_because_nfkc_expands_it():
    """`…` is `...` by the time this rule runs, so it needs no rule of its own —
    and the expansion is a 1->3 map, so this also exercises the offset chain."""
    text = "The card number is 3782… 822463… 10005"
    assert _view(text) == "The card number is 3782 822463 10005"


def test_the_rejoined_pan_keeps_the_whole_original_span():
    text = "The card number is 3782... 822463... 10005 thanks"
    with Redactor(RedactorConfig.pattern_only()) as r:
        findings = [f for f in r.analyze(text) if f.sde_id == "SDE_01"]
    assert len(findings) == 1
    assert findings[0].matched_text == "3782... 822463... 10005"
    assert text[findings[0].start:findings[0].end] == findings[0].matched_text


@pytest.mark.parametrize(
    ("text", "sde_id"),
    [
        ("The card number is 3782... 822463... 10005", "SDE_01"),
        ("card 4111... 1111... 1111... 1111", "SDE_03"),
        ("routing is 021... 000... 021", "SDE_02"),
    ],
)
def test_a_dictated_number_reaches_its_checksum_gated_recognizer(text, sde_id):
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert sde_id in {f.sde_id for f in r.analyze(text)}, text


def test_a_pause_between_numbers_that_fails_its_checksum_finds_nothing():
    """The view widens the net; the validator is still what closes it."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert r.analyze("card 1234... 567890... 12345") == []


def test_the_valid_pan_inside_an_inflated_candidate_is_still_found():
    """The regression this whole design exists to avoid.

    Widening `SEP_RUN` let a greedy run cross `". logged"`, build an over-long
    candidate that failed Luhn, and delete the valid PAN inside it -- `finditer`
    resumes past a rejected match. A view cannot do that, because the standard
    view is scanned as well. This asserts the property directly.
    """
    text = "card 4111111111111111. Logged 1111 at 14:32"
    with Redactor(RedactorConfig.pattern_only()) as r:
        findings = [f for f in r.analyze(text) if f.sde_id == "SDE_03"]
    assert [f.matched_text for f in findings] == ["4111111111111111"]


def test_a_rewritten_view_can_only_add_findings(differential_texts):
    """The subset relation the two-view design buys, over every corpus.

    Whatever the dictation view does, the standard view is scanned unchanged,
    so no original span found without it may go missing with it.
    """
    dictated = [
        "The card number is 3782... 822463... 10005",
        "card 4111111111111111. Logged 1111 at 14:32",
        "routing is 021... 000... 021",
        "mail e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m",
    ]
    cfg = RedactorConfig.pattern_only()
    with Redactor(replace(cfg, dictation=False)) as off, Redactor(cfg) as on:
        for text in list(differential_texts) + dictated:
            before = {(f.sde_id, f.start, f.end) for f in off.analyze(text)}
            after = {(f.sde_id, f.start, f.end) for f in on.analyze(text)}
            assert before <= after, f"dictation lost a finding on {text[:60]!r}"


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


def test_the_separator_leads_the_pattern():
    """The 3.4x: an opening character class is what the engine can prescan for.

    A pattern that opens with a lookbehind has no first character, so the engine
    walks every position in the document instead of jumping between the few that
    could match. Pinned because the natural way to write this rule -- assertions
    first, separator last -- reads better and is three times slower.
    """
    assert _SPELLED_SEPARATOR.pattern.startswith(_LETTER_SEP)


#: The same rule with the separator last, i.e. the form this one replaced. Every
#: assertion shifts one position left; nothing else differs.
_NATURAL_ORDER = re.compile(
    rf"(?<=[A-Za-z])(?<![{_GLUE}][A-Za-z])"
    rf"(?:(?<=[A-Za-z]{_LETTER_SEP}[A-Za-z])(?<![{_GLUE}][A-Za-z]{_LETTER_SEP}[A-Za-z])"
    rf"|(?={_LETTER_SEP}[A-Za-z]{_LETTER_SEP}[A-Za-z](?![{_GLUE}])))"
    rf"{_LETTER_SEP}"
    rf"(?=[A-Za-z](?![{_GLUE}]))"
)


def test_the_reordering_is_semantics_preserving(differential_texts):
    """Old pattern vs new over fuzzed strings and every corpus document.

    A pure speed change, so the assertion is equality of the rewritten text --
    stronger than equality of findings, because it holds even where no
    recognizer would have looked.
    """
    rng = random.Random(20260726)
    alphabet = [
        "a", "B", "z", "-", ".", " ", "1", "'", "\n", "ab", "x",
        "e-l-e-a-n-o-r", "Coca-Cola", "T-Mobile", "and a T", "That's ",
        "V-A-N-C-E", "e-mail", "A-1", "U S A",
    ]
    fuzzed = [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        for _ in range(20_000)
    ]
    for text in fuzzed + list(differential_texts) + [t for t, _ in MUST_COLLAPSE]:
        assert _SPELLED_SEPARATOR.sub("", text) == _NATURAL_ORDER.sub("", text), (
            repr(text)
        )


@pytest.mark.parametrize(
    "blob",
    [
        "1" * 100_000,                   # every position a lookbehind candidate
        "123" + "." * 100_000 + "456",   # one run far longer than the bound
        "123... " * 15_000,              # every run matches
        "123.. " * 15_000,               # every run just misses the length bound
        "12 " * 30_000,                  # every run just misses the digit bound
        ". " * 50_000,                   # separators with no digits at all
        ("123" + " " * 24) * 4_000,      # at the upper bound, no dot
    ],
)
def test_the_digit_pause_rule_cannot_backtrack_catastrophically(blob):
    """One bounded quantifier, no nesting, and the run's character class excludes
    digits — so the run is maximal and unique and backtracking is linear."""
    t0 = time.perf_counter()
    _DIGIT_PAUSE.findall(blob)
    assert time.perf_counter() - t0 < 5.0, len(blob)


@pytest.mark.parametrize(
    "blob", ["123... " * 15_000, "3782... 822463... 10005 " * 4_000]
)
def test_the_whole_pipeline_stays_bounded_on_pause_spam(blob):
    with Redactor(RedactorConfig.pattern_only()) as r:
        t0 = time.perf_counter()
        r.analyze(blob)
        assert time.perf_counter() - t0 < 10.0, len(blob)


def test_every_quantifier_in_the_digit_rule_is_bounded():
    """An unbounded `+` or `*` on the separator run is the ReDoS shape here."""
    assert not re.search(r"[*+]", _DIGIT_PAUSE.pattern)


# ------------------------------------------------------- the space gap


@pytest.mark.parametrize(
    "text",
    ["E L E A N O R", "a b c d e f", "I a m fine thanks", "we go t o t h e shop"],
)
def test_a_space_separated_run_is_deliberately_not_collapsed(text):
    """Space is how people spell aloud, and it is still refused.

    A space-separated run cannot be told apart from ordinary prose with short
    words: allowing it collapsed `I a m fine` to `Iam fine` and
    `we go t o t h e shop` to `we go tothe shop`. That was harmless only
    because four recognizers read this view and the standard view is scanned as
    well -- so the next recognizer added to `DICTATION_VIEW` would have
    inherited the hazard silently.

    It costs nothing measured: the transcript that motivated this view spells
    with hyphens, and every corpus number is identical without it. A latent
    trap that buys nothing is not a trade.
    """
    assert dictate(normalize(text)).text == text
