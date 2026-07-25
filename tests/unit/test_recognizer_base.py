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
)
from amex_pii_redactor.recognizers.context import compile_context, has_context
from amex_pii_redactor.result import DetectionSource


def _views(text: str):
    n = normalize(text)
    return {STD_VIEW: n, DEOBF_VIEW: deobfuscate(n)}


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
        views=(DEOBF_VIEW,),
    )
    t = "write to john (at) gmail (dot) com today"
    fs = r.analyze(_views(t))
    assert len(fs) == 1
    assert t[fs[0].start:fs[0].end] == "john (at) gmail (dot) com"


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
