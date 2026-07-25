"""Structural checks on the labeled corpora themselves.

Gold data is the measuring instrument. A corpus with an off-by-one offset, a
span that includes its trailing space, or an SDE id that no longer exists does
not fail loudly — it quietly reports a detector defect that is really a corpus
defect, and a real regression gets tuned away chasing it. Everything here is
about the fixtures, not about detection.
"""
from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pytest

from amex_pii_redactor.catalog import SDE_REGISTRY, detectable_sdes

from .f1_harness import FIXTURES, load

ALL_CORPORA = sorted(p.name for p in FIXTURES.glob("corpus_*.jsonl"))

#: The 25 SDEs with a pattern arm, and the 10 that only the model can find.
ML_ONLY = {"SDE_13", "SDE_25", "SDE_46", "SDE_49", "SDE_55",
           "SDE_64", "SDE_66", "SDE_77", "SDE_83", "SDE_85"}
PATTERN_SDES = {s.sde_id for s in detectable_sdes()} - ML_ONLY


def test_there_are_corpora_to_check():
    """Guards the glob: an empty list would make every test below vacuous."""
    assert len(ALL_CORPORA) >= 10


@pytest.mark.parametrize("name", ALL_CORPORA)
def test_every_line_is_a_well_formed_document(name):
    for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        assert isinstance(doc["text"], str) and doc["text"]
        assert isinstance(doc["entities"], list)


@pytest.mark.parametrize("name", ALL_CORPORA)
def test_gold_spans_are_inside_the_text_and_non_empty(name):
    for doc in load(name):
        for ent in doc["entities"]:
            start, end = ent["start"], ent["end"]
            assert 0 <= start < end <= len(doc["text"]), f"{name}: bad span {ent}"


@pytest.mark.parametrize("name", ALL_CORPORA)
def test_gold_spans_do_not_include_their_surrounding_whitespace(name):
    """The commonest annotation bug, and the one that silently costs exact-mode
    F1 for a detector that was in fact right."""
    for doc in load(name):
        for ent in doc["entities"]:
            value = doc["text"][ent["start"]:ent["end"]]
            assert value == value.strip(), f"{name}: padded span {value!r}"


@pytest.mark.parametrize("name", ALL_CORPORA)
def test_gold_spans_within_a_document_never_overlap(name):
    for doc in load(name):
        spans = sorted((e["start"], e["end"]) for e in doc["entities"])
        for (_, prev_end), (start, _) in pairwise(spans):
            assert start >= prev_end, f"{name}: overlapping gold in {doc['text'][:60]!r}"


@pytest.mark.parametrize("name", ALL_CORPORA)
def test_gold_labels_are_known_detectable_sdes(name):
    detectable = {s.sde_id for s in detectable_sdes()}
    for doc in load(name):
        for ent in doc["entities"]:
            assert ent["sde_id"] in SDE_REGISTRY, f"{name}: unknown {ent['sde_id']}"
            assert ent["sde_id"] in detectable, f"{name}: {ent['sde_id']} is not detectable"


# ------------------------------------------------------------- coverage
#
# The whole-catalogue coverage gate lives with the other CI floors in
# test_f1_floor.py; these two pin which corpus is responsible for which half.


def test_the_pattern_corpus_covers_every_pattern_sde():
    found = {e["sde_id"] for d in load("corpus_coverage.jsonl") for e in d["entities"]}
    assert PATTERN_SDES - found == set()


def test_the_ml_corpus_covers_every_ml_only_sde():
    found = {e["sde_id"] for d in load("corpus_ml_coverage.jsonl") for e in d["entities"]}
    assert ML_ONLY - found == set()


# ------------------------------------------------------------- shape checks


def test_negatives_corpus_is_entirely_negative():
    docs = load("corpus_negatives.jsonl")
    assert len(docs) >= 50
    assert all(d["entities"] == [] for d in docs)


#: The letters gen_fixtures substitutes for digits. A gold value that *starts*
#: or *ends* with one is the case the no-glue rule cannot recover.
OCR_LETTERS = set("OlZSGBq")


def _edge_is_ocr_letter(value: str) -> bool:
    return value[0] in OCR_LETTERS or value[-1] in OCR_LETTERS


def test_ocr_hard_corpus_actually_corrupts_entity_edges():
    """Without this the corpus silently reverts to sampling around the gap.

    The legacy OCR corpus protects the first and last character of every
    entity, which is exactly the recognizers' documented failure mode; this one
    must contain entities whose edge is an OCR letter.
    """
    corrupted = sum(
        _edge_is_ocr_letter(doc["text"][e["start"]:e["end"]])
        for doc in load("corpus_ocr_hard.jsonl") for e in doc["entities"]
    )
    assert corrupted >= 10, f"only {corrupted} entities have a corrupted edge"


def test_legacy_ocr_corpus_still_protects_edges():
    """The counterpart: corpus_ocr.jsonl is a frozen floor and must stay the
    easy case, or the two corpora stop measuring different things."""
    for doc in load("corpus_ocr.jsonl"):
        for ent in doc["entities"]:
            value = doc["text"][ent["start"]:ent["end"]]
            assert not _edge_is_ocr_letter(value), f"unprotected edge: {value!r}"


# ------------------------------------------------------------- multi-window


def test_multiwindow_documents_are_long_enough_to_chunk():
    docs = load("corpus_multiwindow.jsonl")
    assert len(docs) >= 10
    for doc in docs:
        assert len(doc["text"].split()) > 2000, "document is under 2000 words"
        assert len(doc["meta"]["windows"]) >= 2, "document fits in one model window"


def test_multiwindow_entities_straddle_window_seams():
    """Recorded by the generator from the real chunker, not asserted by guess."""
    docs = load("corpus_multiwindow.jsonl")
    assert all(d["meta"]["straddling_entities"] >= 1 for d in docs)
    assert sum(d["meta"]["straddling_entities"] for d in docs) >= 10


def test_multiwindow_documents_place_entities_at_both_edges():
    """First and last few *words*, not merely somewhere near the ends."""
    for doc in load("corpus_multiwindow.jsonl"):
        first, last = doc["entities"][0], doc["entities"][-1]
        assert len(doc["text"][:first["start"]].split()) <= 4
        assert last["end"] == len(doc["text"])


def test_multiwindow_documents_repeat_one_value_many_times():
    """Per-instance recall is only measurable if the same value appears often."""
    for doc in load("corpus_multiwindow.jsonl"):
        values = [doc["text"][e["start"]:e["end"]] for e in doc["entities"]]
        assert max(values.count(v) for v in set(values)) >= 8


def test_multiwindow_windows_cover_every_word_and_overlap():
    """The chunker's contract, restated against recorded output: consecutive
    windows must overlap, or a span on the seam is in neither."""
    for doc in load("corpus_multiwindow.jsonl"):
        windows = doc["meta"]["windows"]
        assert windows[0][0] == 0
        assert windows[-1][1] == doc["meta"]["model_words"]
        for (_, prev_end), (start, _) in pairwise(windows):
            assert start < prev_end, "consecutive windows do not overlap"


# ------------------------------------------------------------- regeneration


@pytest.mark.model
@pytest.mark.slow
def test_generator_reproduces_every_corpus_byte_for_byte():
    """Determinism is the contract, and the frozen four are the sharp end.

    A generator edit that draws one extra random number before them silently
    moves every floor built on them, and the diff looks like a detector
    regression. Needs the model because the multi-window corpus asks the real
    tokenizer where the window seams fall.
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    before = {n: (FIXTURES / n).read_bytes() for n in ALL_CORPORA}
    subprocess.run(
        [sys.executable, str(repo / "scripts" / "gen_fixtures.py")],
        cwd=str(repo), check=True, capture_output=True,
    )
    changed = [n for n in ALL_CORPORA if (FIXTURES / n).read_bytes() != before[n]]
    assert changed == [], f"regeneration is not deterministic: {changed}"
