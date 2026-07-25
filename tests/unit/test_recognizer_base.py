"""Unit tests for PatternRecognizer, context enhancement, and RawFinding."""
from __future__ import annotations

import re

import pytest

from amex_pii_redactor.normalize import deobfuscate, normalize
from amex_pii_redactor.recognizers.base import (
    DEOBF_VIEW,
    STD_VIEW,
    PatternDef,
    PatternRecognizer,
    ScanInput,
)
from amex_pii_redactor.recognizers.context import compile_context, has_context
from amex_pii_redactor.result import DetectionSource


def _views(text: str):
    n = normalize(text)
    return ScanInput({STD_VIEW: n, DEOBF_VIEW: deobfuscate(n)})


def _rec(**kw):
    defaults = {
        "sde_id": "SDE_11",
        "patterns": [PatternDef(r"\b\d{3}-\d{2}-\d{4}\b", 0.6)],
    }
    defaults.update(kw)
    return PatternRecognizer(**defaults)


def test_basic_match_original_offsets():
    r = _rec()
    t = "ssn is 123-45-6789 ok"
    fs = r.analyze(_views(t))
    assert len(fs) == 1
    f = fs[0]
    assert (f.start, f.end) == (7, 18)
    assert t[f.start:f.end] == "123-45-6789"
    assert f.score == pytest.approx(0.6 + 0.0, abs=1e-9) or f.score > 0.6


def test_context_boost_applied():
    r = _rec(context_words=["ssn", "social security"])
    fs = r.analyze(_views("my ssn: 123-45-6789"))
    assert fs[0].score == pytest.approx(0.95)
    assert fs[0].source is DetectionSource.PATTERN_CONTEXT

    fs2 = r.analyze(_views("number 123-45-6789 appears"))
    assert fs2[0].score == pytest.approx(0.6)
    assert fs2[0].source is DetectionSource.PATTERN


def test_context_required_drops_without_context():
    r = _rec(context_required=True, context_words=["ssn"])
    assert r.analyze(_views("just 123-45-6789 here")) == []
    assert len(r.analyze(_views("ssn 123-45-6789"))) == 1


def test_context_required_without_words_raises():
    with pytest.raises(ValueError):
        _rec(context_required=True)


# ---------- ocr_aggressive gating invariant ----------

def test_ocr_aggressive_without_gate_raises():
    # bare pattern, no context_required, no overridden validate -> illegal
    with pytest.raises(ValueError, match="ocr_aggressive"):
        _rec(ocr_aggressive=True)


def test_ocr_aggressive_allowed_with_context_required():
    r = _rec(ocr_aggressive=True, context_required=True, context_words=["ssn"])
    assert r.ocr_aggressive is True


def test_ocr_aggressive_allowed_with_validator_override():
    class WithValidator(PatternRecognizer):
        def validate(self, m: re.Match[str]) -> bool:
            return True

    r = WithValidator(
        "SDE_11", [PatternDef(r"\d{3}", 0.5)], ocr_aggressive=True
    )
    assert r.ocr_aggressive is True


def test_ocr_aggressive_defaults_false():
    assert _rec().ocr_aggressive is False


def test_validate_hook_rejects_and_rescores():
    class OnlyOdd(PatternRecognizer):
        def validate(self, m: re.Match[str]):
            last = int(m.group()[-1])
            if last % 2 == 0:
                return False
            return 0.9 if last == 9 else True

    r = OnlyOdd("SDE_11", [PatternDef(r"\b\d{3}-\d{2}-\d{4}\b", 0.5)])
    assert r.analyze(_views("123-45-6788")) == []          # rejected
    assert r.analyze(_views("123-45-6789"))[0].score == pytest.approx(0.9)
    assert r.analyze(_views("123-45-6781"))[0].score == pytest.approx(0.5)


def test_homoglyph_input_still_matches_with_original_span():
    r = _rec()
    t = "ssn １２３-45-6789 end"  # fullwidth digits
    fs = r.analyze(_views(t))
    assert len(fs) == 1
    assert t[fs[0].start:fs[0].end] == "１２３-45-6789"


def test_multi_view_dedup_keeps_best():
    r = PatternRecognizer(
        "SDE_45",
        [PatternDef(r"[a-z0-9.]+@[a-z0-9.]+\.[a-z]{2,}", 0.7)],
        views=(STD_VIEW, DEOBF_VIEW),
        context_words=["email"],
    )
    t = "email john@x.com now"  # matches identically in both views
    fs = r.analyze(_views(t))
    assert len(fs) == 1


def test_deobf_view_finding_maps_to_full_original():
    r = PatternRecognizer(
        "SDE_45",
        [PatternDef(r"[a-z0-9.]+@[a-z0-9.]+\.[a-z]{2,}", 0.7)],
        views=(STD_VIEW, DEOBF_VIEW),
    )
    t = "write to john (at) gmail (dot) com today"  # no '@' until the rewrite
    fs = r.analyze(_views(t))
    assert len(fs) == 1
    assert t[fs[0].start:fs[0].end] == "john (at) gmail (dot) com"


def test_a_recognizer_cannot_read_only_the_deobfuscated_view():
    """The engine omits that view when nothing was rewritten, so a recognizer
    that read it alone would silently see nothing on most documents."""
    with pytest.raises(ValueError, match="must also read"):
        PatternRecognizer("SDE_45", [PatternDef(r"x", 0.7)], views=(DEOBF_VIEW,))


def test_zero_length_match_skipped():
    r = PatternRecognizer("SDE_85", [PatternDef(r"x*", 0.5)])
    assert r.analyze(_views("aaa")) == []


def test_match_group_selection():
    r = PatternRecognizer(
        "SDE_09",
        [PatternDef(r"password[:=]\s*(\S+)", 0.8, re.IGNORECASE)],
        match_group=1,
    )
    t = "password: hunter2 rest"
    fs = r.analyze(_views(t))
    assert t[fs[0].start:fs[0].end] == "hunter2"


# ---------- context helpers ----------

def test_compile_context_none_for_empty():
    assert compile_context([]) is None


def test_has_context_window_bounds():
    n = normalize("ssn" + " " * 100 + "123-45-6789")
    pat = compile_context(["ssn"])
    start = 103
    assert not has_context(n, start, start + 11, pat, 48, 24)
    assert has_context(n, start, start + 11, pat, 200, 24)


def test_context_word_boundaries():
    pat = compile_context(["pin"])
    n = normalize("shipping label 1234")   # 'pin' inside 'shipping'
    assert not has_context(n, 15, 19, pat, 48, 24)
    n2 = normalize("pin 1234")
    assert has_context(n2, 4, 8, pat, 48, 24)


# ---------- phrase separator flexibility ----------
# The same field is written a dozen ways across CSV headers, form labels, JSON
# keys and prose. A context miss on a `context_required` recognizer is a silent
# non-detection, so the phrase has to survive all of them.


def _hit(pattern, text: str) -> bool:
    n = normalize(text)
    return has_context(n, len(text), len(text), pattern, len(text) + 8, 8)


@pytest.mark.parametrize(
    "written",
    [
        "account number",       # prose
        "account  number",      # collapsed whitespace
        "account\tnumber",      # TSV header
        "account_number",       # snake_case
        "account-number",       # kebab-case
        "account.number",       # dotted path
        "accountnumber",        # what accountNumber lowercases to
        "Account Number",       # title case
        "ACCOUNT_NUMBER",       # SQL column
    ],
)
def test_two_word_phrase_matches_every_common_spelling(written):
    assert _hit(compile_context(["account number"]), f"{written}: 4111")


def test_hyphenated_catalog_entries_match_the_unhyphenated_form():
    """`e-mail` could not previously match `email` — the common spelling."""
    pat = compile_context(["e-mail"])
    for written in ("e-mail", "email", "e_mail", "e mail"):
        assert _hit(pat, f"{written} jane@example.com"), written


def test_separator_run_is_bounded():
    """Bounded repetition is what keeps the alternation linear-time."""
    pat = compile_context(["account number"])
    assert _hit(pat, "account___number: 4111")          # 3 separators
    assert not _hit(pat, "account_____number: 4111")    # 5 is not a phrase


def test_phrase_still_requires_both_words():
    pat = compile_context(["routing number"])
    assert not _hit(pat, "routing 021000021")
    assert not _hit(pat, "number 021000021")
    assert _hit(pat, "routing_number 021000021")


def test_joining_does_not_swallow_a_longer_word():
    """`card no` must not fire on `card number`; the trailing guard holds."""
    pat = compile_context(["card no"])
    assert not _hit(pat, "card number 4111")
    assert _hit(pat, "card no 4111")
    assert _hit(pat, "card-no 4111")


def test_leading_and_trailing_separators_in_a_catalog_entry():
    pat = compile_context(["acct.", " ssn "])
    assert _hit(pat, "acct 4111")
    assert _hit(pat, "ssn 123-45-6789")


def test_entry_that_is_only_separators_is_dropped():
    """A junk entry must not compile to an empty alternative matching anywhere."""
    assert compile_context(["-", "  ", "."]) is None
    pat = compile_context(["-", "ssn"])
    assert not _hit(pat, "random text 123-45-6789 here")
    assert _hit(pat, "ssn 123-45-6789")


def test_single_word_entries_are_unaffected():
    pat = compile_context(["cvv"])
    assert _hit(pat, "cvv 123")
    assert not _hit(pat, "cvvv 123")
    assert not _hit(pat, "xcvv 123")


# ---------- camelCase ----------
# Phrase joining cannot reach `accountNumber`: once lowercased it is one word,
# so a single-word context term like `routing` hits its trailing guard. The
# window is re-split at camel boundaries instead — safe because has_context
# returns a boolean and no offset is ever derived from the rewritten copy.


@pytest.mark.parametrize(
    ("term", "written"),
    [
        ("routing", "routingNumber"),
        ("routing", "routingNo"),
        ("account", "accountNumber"),
        ("ssn", "customerSsnValue"),
        ("cvv", "cardCvvCode"),
        ("account number", "accountNumberField"),
    ],
)
def test_camel_case_field_names_supply_context(term, written):
    assert _hit(compile_context([term]), f"{written} 4111")


def test_camel_split_does_not_fire_on_unrelated_field_names():
    pat = compile_context(["routing", "account"])
    for written in ("quantityShipped", "lineItemTotal", "shippingLabel"):
        assert not _hit(pat, f"{written} 021000021"), written


def test_camel_split_keeps_the_word_boundary_guards():
    """Splitting adds boundaries; it must not remove the ones already there."""
    pat = compile_context(["pin"])
    assert not _hit(pat, "shippingLabel 1234")     # 'pin' still inside a word
    assert _hit(pat, "customerPin 1234")


def test_no_camel_boundary_means_the_cheap_pattern():
    """All-lowercase and ALL-CAPS text has no hump, so it takes the fast path.

    `routingnumber` genuinely is ambiguous — nothing in the text says where the
    word ends — and inventing a split there would be a precision loss, not a
    recall win.
    """
    pat = compile_context(["routing"])
    assert not normalize("routingnumber 021000021").has_camel_hump
    assert not normalize("ROUTINGNUMBER 021000021").has_camel_hump
    assert not _hit(pat, "routingnumber 021000021")
    assert not _hit(pat, "ROUTINGNUMBER 021000021")


@pytest.mark.parametrize(
    "text",
    [
        "BANKRUPTCY notice for accountHolder 021000021",   # all-caps run
        "rerouting fees on accountHolder 021000021",       # inside a lower word
        "embankment permit for accountHolder 021000021",
        "Disembank tooling accountHolder 021000021",
    ],
)
def test_camel_pattern_does_not_split_all_caps_or_lowercase_runs(text):
    """These documents *do* have a hump, so the camel pattern is in use --
    it still must not find `bank` or `routing` inside these words."""
    assert normalize(text).has_camel_hump
    assert not _hit(compile_context(["bank", "routing"]), text)


def test_camel_pattern_matches_a_superset_of_the_plain_one():
    """Choosing between the two by document flag must never lose a hit."""
    matcher = compile_context(["routing number", "ssn", "cvv", "e-mail"])
    corpus = [
        "routing number 021", "ROUTING_NUMBER 021", "Routing-Number 021",
        "ssn 123", "SSN: 123", "cvv 123", "e-mail a@b.io", "email a@b.io",
        "no context here at all", "cvvv 123", "shipping 123",
    ]
    for text in corpus:
        plain = matcher.plain.search(text.lower()) is not None
        camel = matcher.camel.search(text) is not None
        assert camel or not plain, f"camel pattern lost a plain hit on {text!r}"


def test_camel_match_respects_the_window_bounds():
    """Context outside the candidate's window must not count, either way."""
    pat = compile_context(["routing"])
    text = "routingNumber" + " " * 100 + "021000021"
    n = normalize(text)
    start = len(text) - 9
    assert not has_context(n, start, start + 9, pat, 48, 24)
    assert has_context(n, start, start + 9, pat, 200, 24)
