"""The literal-anchor prefilter, and the generated test that keeps it honest.

Several recognizers are not `context_required` but still cannot match without
a literal that is part of every one of their patterns — ``ending in`` for the
partial-PAN pair, ``%B``/``;`` for track data, ``pass``/``pwd``/``pin`` for
credentials. If that literal is absent from a view, the whole pass over that
view is provably empty.

Unlike the context prefilter, the anchor is **hand-written per recognizer**,
so a wrong one is a silent non-detection rather than a crash — the same
failure mode, arrived at by a worse route, because nothing derives it from the
pattern. Hence the two tests that matter here:

- every positive the project knows about must pass its own recognizer's
  prefilter, drawn from all four labeled corpora *and* every string literal in
  the functional recognizer tests;
- every candidate an anchored pattern produces must literally contain one of
  the anchors, which is the property that makes the probe a necessary
  condition rather than a guess.
"""
from __future__ import annotations

import ast
import string
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import deobfuscate, normalize
from amex_pii_redactor.recognizers.base import (
    DEOBF_VIEW,
    STD_VIEW,
    PatternDef,
    PatternRecognizer,
    ScanInput,
    compile_anchor,
)

FUNCTIONAL = Path(__file__).resolve().parents[1] / "functional" / "test_recognizers.py"


def _string_literals(path: Path) -> list[str]:
    """Every string constant in a test module — its inputs and its expectations.

    Harvesting the module rather than curating a list is the point: a positive
    added to the functional tests tomorrow joins this corpus without anyone
    remembering to.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


@pytest.fixture(scope="module")
def texts(differential_texts) -> list[str]:
    """Four labeled corpora, the adversarial set, and the functional inputs."""
    return differential_texts + _string_literals(FUNCTIONAL)


@pytest.fixture(scope="module")
def anchored() -> list[PatternRecognizer]:
    with Redactor(RedactorConfig.pattern_only()) as r:
        recs = [rec for rec in r._recognizers if getattr(rec, "_anchor_re", None)]
    assert recs, "no recognizer declares an anchor — this suite proves nothing"
    return recs


def _scan(text: str) -> ScanInput:
    n = normalize(text)
    return ScanInput({STD_VIEW: n, DEOBF_VIEW: deobfuscate(n)})


# ------------------------------------------------------- the generated test


def test_every_known_positive_passes_its_own_prefilter(anchored, texts, monkeypatch):
    """The failure this exists to catch: an anchor stricter than its pattern.

    For each anchored recognizer, run every document twice — once with the
    prefilter and once without — and require identical findings. A positive
    that the prefilter would skip shows up as a finding present in one run and
    absent from the other.
    """
    positives = dict.fromkeys((rec.sde_id, type(rec).__name__) for rec in anchored)
    for rec in anchored:
        anchor = rec._anchor_re
        for text in texts:
            scan = _scan(text)
            monkeypatch.setattr(rec, "_anchor_re", None)
            without = rec.analyze(scan)
            monkeypatch.setattr(rec, "_anchor_re", anchor)
            assert rec.analyze(scan) == without, (
                f"{type(rec).__name__} anchor {rec.anchors} skipped "
                f"{len(without)} finding(s) in {text[:70]!r}"
            )
            if without:
                positives[(rec.sde_id, type(rec).__name__)] = True

    missing = [name for (sde, name), seen in positives.items() if seen is not True]
    assert not missing, f"no positive exercises the prefilter of: {missing}"


def test_every_anchored_candidate_contains_its_anchor(anchored, texts):
    """The stronger property: the anchor is a substring of what the pattern matches.

    Equality of findings only says the anchor was somewhere in the document.
    This says it is part of the candidate itself, which is what makes the probe
    a necessary condition of the pattern rather than a correlation with the
    documents that happen to be in the corpus.
    """
    checked = 0
    for text in texts:
        view = normalize(text)
        for rec in anchored:
            for pat in rec._compiled:
                for m in pat.finditer(view.text):
                    # The probe's own coordinates: the lowercased view, sliced
                    # to the candidate. `str.lower` on the fragment would not
                    # be the same string for length-changing characters.
                    frag = view.text_lower[m.start():m.end()]
                    matcher = rec._anchor_re
                    probe = matcher.ascii_only if frag.isascii() else matcher.folded
                    assert probe.search(frag), (
                        f"{type(rec).__name__} matched {m.group(0)!r} without any of "
                        f"{rec.anchors} in it — the anchor is not a necessary condition"
                    )
                    checked += 1
    assert checked > 20, f"only {checked} anchored candidates seen; too weak to conclude"


# ------------------------------------------------------- the skip itself


class ExplodingPattern:
    """Stands in for a compiled pattern; fails the test if anything scans."""

    def finditer(self, text):
        raise AssertionError("the anchor prefilter should have skipped this view")


def test_absent_anchor_skips_all_pattern_work():
    rec = PatternRecognizer("SDE_12", [PatternDef(r"\d{13,19}", 0.9)], anchors=("%B",))
    rec._compiled = (ExplodingPattern(),)
    assert rec.analyze(_scan("plain text 4111111111111111 no sentinel")) == []


def test_present_anchor_still_scans():
    rec = PatternRecognizer("SDE_12", [PatternDef(r"\d{13,19}", 0.9)], anchors=("%B",))
    assert len(rec.analyze(_scan("%B4111111111111111"))) == 1


def _probe(matcher, text: str) -> bool:
    """Run a matcher the way `analyze` does: against the normalized view."""
    return matcher.search(normalize(text))


def test_the_anchor_still_reaches_every_case_the_pattern_would():
    """The patterns it gates are IGNORECASE; the probe runs over `text_lower`.

    `%b` is a real track-1 sentinel in lowercased exports, and the recognizer
    would find it — so the prefilter must not be the thing that rejects it.
    """
    matcher = compile_anchor(("%B", "ending in"))
    assert _probe(matcher, "%b4111111111111111")
    assert _probe(matcher, "%B4111111111111111")
    assert _probe(matcher, "card ENDING IN 4242")
    assert _probe(matcher, "Ending In 4242")


def test_the_case_equivalence_table_is_complete():
    """Every character `re.IGNORECASE` folds onto an anchor letter is listed.

    This is the whole soundness argument for searching `text_lower` instead of
    running the probe IGNORECASE, so it is checked exhaustively rather than
    by example: any code point the `re` engine considers equal to an ASCII
    letter, but that `str.lower` leaves alone, must appear in the table.
    """
    import re as _re

    from amex_pii_redactor.recognizers.base import _CASE_EQUIVALENTS

    alphabet = string.ascii_lowercase + string.digits + " %;#'.-_:=+/@,"
    for ch in alphabet:
        equivalent = _re.compile(_re.escape(ch), _re.IGNORECASE)
        for cp in range(0x110000):
            other = chr(cp)
            if equivalent.fullmatch(other) and other.lower() != ch:
                assert other in _CASE_EQUIVALENTS.get(ch, ""), (
                    f"U+{cp:04X} {other!r} matches {ch!r} under IGNORECASE but "
                    f"lowercases to {other.lower()!r}; the anchor probe would miss it"
                )


@pytest.mark.parametrize("spelling", ["pin is 1234", "pın is 1234", "PIN is 1234"])
def test_a_case_equivalent_spelling_is_not_skipped(spelling):
    """The concrete regression the table exists for: Turkish dotless i.

    `re.IGNORECASE` matches `pin` against `pın`, so the recognizer finds it —
    and a naive lowercase substring probe would have skipped the document.
    """
    from amex_pii_redactor.recognizers.global_ import PasswordRecognizer

    rec = PasswordRecognizer()
    assert rec.analyze(_scan(spelling)), spelling
    assert _probe(rec._anchor_re, spelling)


def test_the_anchor_carries_no_word_boundaries():
    """A context word is a word; an anchor is a substring of the candidate.

    `pass` must reach the `pass` inside `passphrase`, which is exactly what a
    `\\b`-bounded context matcher would refuse to do.
    """
    matcher = compile_anchor(("pass",))
    assert _probe(matcher, "passphrase is Hunter2x")
    assert _probe(matcher, "PASSWD: x")


def test_regex_metacharacters_in_an_anchor_are_literal():
    matcher = compile_anchor(("%B", "a.c"))
    assert not _probe(matcher, "abc")
    assert _probe(matcher, "a.c")


def test_an_anchor_that_cannot_be_lowercased_is_rejected():
    """A literal whose lowercase changes length cannot be searched this way."""
    with pytest.raises(ValueError, match="changes length"):
        compile_anchor(("İstanbul",))


def test_no_anchors_means_no_probe():
    rec = PatternRecognizer("SDE_12", [PatternDef(r"\d", 0.9)])
    assert rec._anchor_re is None
    assert compile_anchor(()) is None


def test_ambient_context_cannot_supply_an_anchor():
    """The asymmetry with the context prefilter, stated as a test.

    A column header named `securityAnswer` does not put the characters
    `security` into the cell, so it cannot make the pattern match — ambient
    context only promotes a candidate that already matched. Consulting it here
    would defeat the skip for every tabular document.
    """
    from amex_pii_redactor.recognizers.base import AmbientContext

    rec = PatternRecognizer("SDE_04", [PatternDef(r"secret \w+", 0.9)], anchors=("secret",))
    rec._compiled = (ExplodingPattern(),)
    n = normalize("row0,value\n")
    scan = ScanInput(
        {STD_VIEW: n}, AmbientContext(bounds=((5, 10),), texts=("secretAnswer",))
    )
    assert rec.analyze(scan) == []


# ------------------------------------------------------- whole-pipeline diff


def test_anchors_are_semantics_preserving_end_to_end(differential_texts, monkeypatch):
    """Old vs new through `Redactor.analyze`, not just one recognizer."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        def spans(text):
            return [(f.sde_id, f.start, f.end, round(f.score, 9)) for f in r.analyze(text)]

        texts = differential_texts + _string_literals(FUNCTIONAL)
        with_anchors = [spans(t) for t in texts]
        for rec in r._recognizers:
            monkeypatch.setattr(rec, "_anchor_re", None)
        for text, was in zip(texts, with_anchors):
            assert was == spans(text), f"anchors changed the result for {text[:60]!r}"
