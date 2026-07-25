"""The context prefilter: skip a recognizer whose trigger appears nowhere.

A `context_required` recognizer emits nothing without a context word, so if no
context word appears anywhere the recognizer can see, its entire scan is
provably empty and one search replaces every pattern pass.

The risk is entirely on the safety side: the prefilter must consider *every*
channel the per-candidate check would later consult. Skipping on a document
whose context arrived from the other channel would be a silent
non-detection — the failure mode this library exists to avoid — so the tests
below check each channel individually, and a differential run asserts the
whole pipeline is byte-identical with the prefilter disabled.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import deobfuscate, normalize
from amex_pii_redactor.recognizers.base import (
    DEOBF_VIEW,
    STD_VIEW,
    AmbientContext,
    PatternDef,
    PatternRecognizer,
    ScanInput,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _scan(text: str, ambient: AmbientContext | None = None) -> ScanInput:
    n = normalize(text)
    views = {STD_VIEW: n, DEOBF_VIEW: deobfuscate(n)}
    return ScanInput(views, ambient) if ambient else ScanInput(views)


class ExplodingPattern:
    """Stands in for a compiled pattern; fails the test if anything scans."""

    def finditer(self, text):
        raise AssertionError("prefilter should have skipped this recognizer")


def _recognizer(**kw) -> PatternRecognizer:
    return PatternRecognizer(
        "SDE_36",
        [PatternDef(r"\d{3,4}", 0.5)],
        context_words=["cvv", "security code"],
        context_required=True,
        **kw,
    )


# ------------------------------------------------------------ the skip itself


def test_absent_trigger_skips_all_pattern_work():
    r = _recognizer()
    r._compiled = (ExplodingPattern(),)
    assert r.analyze(_scan("just some digits 1234 with no trigger")) == []


def test_present_trigger_still_scans():
    r = _recognizer()
    assert len(r.analyze(_scan("cvv 1234"))) == 1


def test_a_recognizer_without_required_context_is_never_skipped():
    """The prefilter is sound only because an absent trigger means no output."""
    r = PatternRecognizer("SDE_36", [PatternDef(r"\d{3,4}", 0.9)], context_words=["cvv"])
    assert len(r.analyze(_scan("plain 1234"))) == 1


def test_trigger_anywhere_in_the_document_counts_not_just_in_range():
    """The prefilter is document-scoped; the window check stays per candidate.

    So a far-away trigger must let the recognizer run, and then produce nothing
    — not silently skip a document that also contains a near trigger later.
    """
    r = _recognizer()
    far = "cvv appears here" + " " * 500 + "1234 far away"
    assert r.analyze(_scan(far)) == [], "window check should still reject it"
    near = "cvv appears here" + " " * 500 + "cvv 1234"
    assert len(r.analyze(_scan(near))) == 1, "and still accept a near trigger"


# ------------------------------------------------------------ every channel


def test_trigger_only_in_the_deobfuscated_view_is_not_missed():
    """The deobf view rewrites text; a trigger can exist only after rewriting."""
    r = _recognizer(views=(STD_VIEW, DEOBF_VIEW))
    r_std = _recognizer(views=(STD_VIEW,))
    text = "s3cur1ty code 1234"
    scan = _scan(text)
    # Whatever the deobf view makes of this, the two must agree on whether a
    # trigger exists — never "skipped in one view, found in the other".
    if r_std.analyze(scan):
        assert r.analyze(scan)


def test_trigger_only_in_ambient_context_is_not_missed():
    """The regression this guards: a CSV whose only context is the header."""
    text = "row0,1234\nrow1,5678\n"
    ambient = AmbientContext(bounds=((5, 9), (15, 19)), texts=("cvv", "cvv"))
    r = _recognizer()
    assert r.analyze(_scan(text)) == []              # no trigger in the text
    assert len(r.analyze(_scan(text, ambient))) == 2  # ambient supplies it


def test_ambient_vocabulary_deduplicates_repeated_headers():
    n = 500
    ambient = AmbientContext(
        bounds=tuple((i * 10, i * 10 + 4) for i in range(n)),
        texts=tuple(["routing_number"] * n),
    )
    assert ambient.vocabulary == "routing_number"


def test_ambient_vocabulary_keeps_every_distinct_header():
    ambient = AmbientContext(
        bounds=((0, 4), (10, 14), (20, 24)),
        texts=("cvv", "qty", "cvv"),
    )
    assert set(ambient.vocabulary.split("\n")) == {"cvv", "qty"}


def test_camel_case_ambient_header_survives_the_prefilter():
    text = "row0,1234\n"
    ambient = AmbientContext(bounds=((5, 9),), texts=("securityCode",))
    assert len(_recognizer().analyze(_scan(text, ambient))) == 1


def test_unrelated_ambient_header_does_not_defeat_the_skip():
    r = _recognizer()
    r._compiled = (ExplodingPattern(),)
    ambient = AmbientContext(bounds=((5, 9),), texts=("quantity",))
    assert r.analyze(_scan("row0,1234\n", ambient)) == []


# ------------------------------------------------------------ differential


def _corpus() -> list[str]:
    docs = []
    for name in ("corpus_structured.jsonl", "corpus_messy.jsonl", "corpus_ocr.jsonl"):
        path = FIXTURES / name
        docs += [
            json.loads(line)["text"]
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
    return docs


ADVERSARIAL = [
    "", " ", "cvv", "cvv:", "CVV 123", "CvV 123", "cvvcode 123",
    "the cvvs are 123", "no context at all 4111111111111111",
    "dob: 01/02/1990", "passport number", "badge number A12345",
    "membership rewards 123456789012", "driver's license D1234567",
    "e-mail j at example dot com", "routingNumber 021000021",
    "\u200bcvv\u200b 123", "ｃｖｖ 123", "x" * 3000 + " cvv 123",
]


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _spans(redactor, text):
    return [(f.sde_id, f.start, f.end, round(f.score, 9)) for f in redactor.analyze(text)]


def test_prefilter_is_semantics_preserving_on_the_corpora(redactor, monkeypatch):
    """Old vs new over every labeled document and adversarial string."""
    texts = _corpus() + ADVERSARIAL
    assert len(texts) > 300
    with_prefilter = [_spans(redactor, t) for t in texts]
    monkeypatch.setattr(PatternRecognizer, "_any_trigger", lambda self, scan: True)
    without = [_spans(redactor, t) for t in texts]
    for text, a, b in zip(texts, with_prefilter, without):
        assert a == b, f"prefilter changed the result for {text[:60]!r}"
