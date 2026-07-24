"""Unit tests for ml/ components that don't need the ONNX session."""
from __future__ import annotations

import itertools

import numpy as np

from amex_pii_redactor.catalog import SDE_REGISTRY
from amex_pii_redactor.ml.chunking import chunk_words
from amex_pii_redactor.ml.decode import decode_logits
from amex_pii_redactor.ml.labels import ML_LABELS
from amex_pii_redactor.ml.prompt import build_prompt
from amex_pii_redactor.ml.splitter import split_words

# ---------------- splitter ----------------

def test_split_words_basic():
    ws = split_words("My name is John")
    assert [w.text for w in ws] == ["My", "name", "is", "John"]
    assert (ws[3].start, ws[3].end) == (11, 15)


def test_split_words_punctuation_separate():
    ws = split_words("john.smith@x.com,")
    assert [w.text for w in ws] == ["john", ".", "smith", "@", "x", ".", "com", ","]


def test_split_words_hyphen_underscore_joined():
    ws = split_words("mother-in-law snake_case a-b_c")
    assert [w.text for w in ws] == ["mother-in-law", "snake_case", "a-b_c"]


def test_split_words_empty_and_spaces():
    assert split_words("") == []
    assert split_words("   \n\t ") == []


def test_split_words_offsets_roundtrip():
    t = "a  bb\tccc\nd"
    for w in split_words(t):
        assert t[w.start:w.end] == w.text


# ---------------- labels ----------------

def test_ml_labels_map_to_valid_detectable_sdes():
    for lbl, sde_id in ML_LABELS.items():
        assert sde_id in SDE_REGISTRY, lbl
        assert SDE_REGISTRY[sde_id].detectable, lbl


# ---------------- prompt ----------------

def test_build_prompt_shape():
    p = build_prompt(["person name", "email address"])
    assert p == ["<<ENT>>", "person name", "<<ENT>>", "email address", "<<SEP>>"]


# ---------------- chunking ----------------

def test_chunk_single_window():
    counts = [1] * 10
    assert list(chunk_words(counts, budget=100, overlap_words=12)) == [(0, 10)]


def test_chunk_empty():
    assert list(chunk_words([], 100, 12)) == []


def test_chunk_windows_cover_everything_with_overlap():
    counts = [1] * 100
    wins = list(chunk_words(counts, budget=40, overlap_words=12))
    assert wins[0] == (0, 40)
    # full coverage
    covered = set()
    for s, e in wins:
        covered.update(range(s, e))
    assert covered == set(range(100))
    # consecutive windows overlap by >= 12 words
    for (s1, e1), (s2, e2) in itertools.pairwise(wins):
        assert e1 - s2 >= 12


def test_chunk_respects_token_weights():
    counts = [10, 10, 10, 10]
    wins = list(chunk_words(counts, budget=25, overlap_words=1))
    for s, e in wins:
        assert sum(counts[s:e]) <= 25 or e - s == 1


def test_chunk_oversized_single_word_gets_own_window():
    counts = [5, 1000, 5]
    wins = list(chunk_words(counts, budget=100, overlap_words=1))
    assert (1, 2) in wins
    covered = set()
    for s, e in wins:
        covered.update(range(s, e))
    assert covered == {0, 1, 2}


def test_chunk_never_infinite_loops():
    counts = [50] * 5
    wins = list(chunk_words(counts, budget=10, overlap_words=12))
    assert len(wins) == 5  # each word its own window, forward progress


# ---------------- decode ----------------

def _logits(shape, low=-10.0):
    return np.full(shape, low, dtype=np.float32)


def test_decode_empty_below_threshold():
    lg = _logits((5, 12, 2))
    assert decode_logits(lg, 5, np.array([0.3, 0.3])) == []


def test_decode_single_hit():
    lg = _logits((5, 12, 2))
    lg[1, 2, 0] = 5.0  # words 1..3, class 0
    out = decode_logits(lg, 5, np.array([0.3, 0.3]))
    assert len(out) == 1
    s, e, c, p = out[0]
    assert (s, e, c) == (1, 3, 0)
    assert p > 0.99


def test_decode_greedy_prefers_higher_prob_on_overlap():
    lg = _logits((6, 12, 1))
    lg[0, 3, 0] = 3.0   # words 0..3, weaker
    lg[2, 2, 0] = 8.0   # words 2..4, stronger — overlaps
    out = decode_logits(lg, 6, np.array([0.3]))
    assert [(s, e) for s, e, *_ in out] == [(2, 4)]


def test_decode_non_overlapping_all_kept():
    lg = _logits((10, 12, 1))
    lg[0, 1, 0] = 5.0   # 0..1
    lg[5, 2, 0] = 6.0   # 5..7
    out = decode_logits(lg, 10, np.array([0.3]))
    assert sorted((s, e) for s, e, *_ in out) == [(0, 1), (5, 7)]


def test_decode_span_beyond_num_words_filtered():
    lg = _logits((5, 12, 1))
    lg[4, 6, 0] = 9.0   # would end at word 10 > 4
    assert decode_logits(lg, 5, np.array([0.3])) == []


def test_decode_per_class_thresholds():
    lg = _logits((3, 12, 2))
    lg[0, 0, 0] = 0.0   # p = 0.5
    lg[1, 0, 1] = 0.0   # p = 0.5
    out = decode_logits(lg, 3, np.array([0.4, 0.6]))
    assert [(s, c) for s, _, c, _ in out] == [(0, 0)]


def test_decode_adjacent_spans_allowed():
    lg = _logits((6, 12, 1))
    lg[0, 2, 0] = 5.0   # words 0..2
    lg[3, 2, 0] = 5.0   # words 3..5 — touches, doesn't overlap
    out = decode_logits(lg, 6, np.array([0.3]))
    assert len(out) == 2


def test_decode_zero_words():
    assert decode_logits(_logits((0, 12, 1)), 0, np.array([0.3])) == []
