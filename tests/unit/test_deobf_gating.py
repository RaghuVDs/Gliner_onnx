"""Gating the de-obfuscation view: skip the rules, then skip the view.

Two independent skips, both provably empty rather than merely usually empty:

- a rule whose required literal appears nowhere cannot match, so its pass is
  skipped (`" at "`, `" dot "`, a bracket);
- when no rule rewrote anything the derived view is the standard one again, so
  the engine omits it and every recognizer that reads both stops scanning the
  same text twice.

The second is only safe because a recognizer that reads the de-obfuscated view
must also read the standard one, which `PatternRecognizer` now enforces.
"""
from __future__ import annotations

import importlib

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import deobfuscate, normalize
from amex_pii_redactor.recognizers import DEOBF_VIEW, STD_VIEW

_deobf = importlib.import_module("amex_pii_redactor.normalize.deobfuscate")


def _rules(text: str):
    return list(_deobf._applicable(normalize(text)))


# ------------------------------------------------------- the rule prechecks


def test_a_document_with_no_trigger_runs_no_rule():
    assert _rules("nothing here worth rewriting") == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("plain text", 0),
        ("call me at noon", 0),          # " at " with nothing corroborating it
        ("a dot b", 1),                  # " dot " only
        ("a at b dot c", 2),             # " dot " corroborates the bare " at "
        ("bob[at]corp", 2),              # both bracketed rules
        ("bob[at]corp at x dot y", 4),   # everything
    ],
)
def test_only_the_rules_whose_literal_is_present_run(text, expected):
    assert len(_rules(text)) == expected


def test_the_precheck_is_case_insensitive_like_the_rules():
    """The rules are IGNORECASE; the probe reads the lowered view."""
    assert _rules("mail me AT example DOT com")


def test_multiple_spaces_still_contain_the_literal():
    """The rules spell the separator ' '+, so ' at ' is always a substring."""
    assert _rules("jane  at  example  dot  com")
    assert deobfuscate(normalize("jane  at  example  dot  com")).text == "jane@example.com"


@pytest.mark.parametrize("bracket", ["(", "[", "{"])
def test_every_bracket_flavour_is_prechecked(bracket):
    closing = {"(": ")", "[": "]", "{": "}"}[bracket]
    text = f"bob{bracket}at{closing}corp{bracket}dot{closing}io"
    assert "bob@corp.io" in deobfuscate(normalize(text)).text


def test_a_skipped_rule_cannot_have_matched():
    """The safety property, stated directly over every rule.

    For each rule the precheck rejects, the pattern must find nothing — which
    is what makes skipping it a shortcut rather than a behaviour change.
    """
    texts = [
        "nothing to rewrite", "call me at noon", "a dot b", "paren (here) only",
        "AT the start", "dot.dot.dot", "", "   ", "x" * 500,
    ]
    for text in texts:
        view = normalize(text)
        applicable = {id(p) for p, _ in _deobf._applicable(view)}
        for pattern, _, literals in _deobf._DEOBF_RULES:
            if id(pattern) not in applicable:
                assert not pattern.search(view.text), (
                    f"rule {pattern.pattern!r} was skipped on {text[:40]!r} but "
                    f"matches it; literals {literals} are not necessary"
                )


# ------------------------------------------------------- dropping the view


def test_the_view_is_omitted_when_nothing_was_rewritten():
    with Redactor(RedactorConfig.pattern_only()) as r:
        views = r._build_views("Case note: no obfuscation here at all today.")
        assert set(views) == {STD_VIEW}


def test_the_view_is_present_when_something_was_rewritten():
    with Redactor(RedactorConfig.pattern_only()) as r:
        views = r._build_views("write to john (at) gmail (dot) com")
        assert set(views) == {STD_VIEW, DEOBF_VIEW}
        assert "john@gmail.com" in views[DEOBF_VIEW].text


def test_omitting_the_view_does_not_lose_the_obfuscated_address():
    with Redactor(RedactorConfig.pattern_only()) as r:
        out = r.redact("write to john (at) gmail (dot) com today").redacted_text
        assert out == "write to <EMAIL_ADDRESS> today"


# ------------------------------------------------------- differential


def _all_rules(view):
    """The pre-gating behaviour: every rule, every document.

    The corroboration check on the bare " at " rule stays applied, because it
    is a semantic rule and not an optimization — a document with no other sign
    of obfuscation is *meant* to come out different. Only the literal precheck,
    which is the pure optimization, is bypassed here.
    """
    return [
        (pattern, repl)
        for pattern, repl, _ in _deobf._DEOBF_RULES
        if pattern is not _deobf._BARE_AT or _deobf.has_dot_obfuscation(view.text)
    ]


PROSE_THAT_LOOKS_LIKE_AN_ADDRESS = [
    "Profile posted at instagram.com/hollis.builds last year",
    "Documents were posted at linkedin.com yesterday",
    "The meeting is at noon.example of a sentence",
    "Order shipped at fedex.com tracking",
    "Escalated at tier2.support.amex.com per the runbook",
]


@pytest.mark.parametrize("text", PROSE_THAT_LOOKS_LIKE_AN_ADDRESS)
def test_uncorroborated_bare_at_is_prose_not_an_address(text):
    """A bare " at " before a dotted host is the shape of an ordinary sentence.

    Every one of these was redacted as an email address. Nothing distinguishes
    `posted at instagram.com` from `john at example.com`, so the rule now asks
    the document for corroborating obfuscation and declines without it.
    """
    assert "@" not in deobfuscate(normalize(text)).text
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert r.redact(text).redacted_text == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("j at example dot com", "j@example.com"),
        ("j at example (dot) com", "j@example.com"),
        ("j at example [.] com", "j@example.com"),
        ("jane  at  example  dot  org", "jane@example.org"),
    ],
)
def test_corroborated_bare_at_still_rewrites(text, expected):
    """A spelled-out or bracketed dot anywhere is enough to corroborate."""
    assert deobfuscate(normalize(text)).text == expected


def test_the_cost_of_the_corroboration_gate():
    """Documented gap: a bare " at " with a literal dot and nothing else.

    Genuinely ambiguous -- it is the same shape as the prose above -- so it is
    declined. The `@` and ` dot ` spellings both still work.
    """
    assert deobfuscate(normalize("john at example.com")).text == "john at example.com"


def test_gating_is_semantics_preserving(differential_texts, monkeypatch):
    """Old vs new through the whole pipeline, view construction included."""
    from amex_pii_redactor.normalize import normalize as _normalize

    def old_build_views(self, text):
        views = {STD_VIEW: _normalize(text)}
        if self._needs_deobf:
            views[DEOBF_VIEW] = deobfuscate(views[STD_VIEW])
        return views

    obfuscated = [
        "reach john (at) gmail (dot) com now", "jane at example dot org",
        "bob[at]corp[dot]io", "e-mail j at example dot com",
        "j (at) example (dot) com", "a{at}b{dot}c",
        "reach me at john dot smith at example dot com",
    ]
    with Redactor(RedactorConfig.pattern_only()) as r:
        def spans(text):
            return [(f.sde_id, f.start, f.end, round(f.score, 9)) for f in r.analyze(text)]

        texts = differential_texts + obfuscated
        gated = [spans(t) for t in texts]
        monkeypatch.setattr(_deobf, "_applicable", _all_rules)
        monkeypatch.setattr(Redactor, "_build_views", old_build_views)
        for text, was in zip(texts, gated):
            assert was == spans(text), f"gating changed the result for {text[:60]!r}"
