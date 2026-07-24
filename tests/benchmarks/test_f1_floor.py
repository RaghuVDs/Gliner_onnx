"""CI gates: F1 floors on the labeled corpora."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

from .f1_harness import aggregate, load, score_docs


@pytest.fixture(scope="module")
def pattern_redactor():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        yield r


def test_structured_f1_floor(pattern_redactor):
    tallies = score_docs(pattern_redactor, load("corpus_structured.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.f1 >= 0.99, f"structured exact F1 {total.f1:.3f} < 0.99"
    assert total.precision >= 0.99


def test_messy_f1_floor(pattern_redactor):
    tallies = score_docs(pattern_redactor, load("corpus_messy.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.f1 >= 0.97, f"messy exact F1 {total.f1:.3f} < 0.97"


@pytest.mark.model
def test_ml_f1_floor():
    with Redactor(RedactorConfig()) as r:
        tallies = score_docs(r, load("corpus_ml.jsonl"), "overlap")
        total = aggregate(tallies)
        assert total.f1 >= 0.70, f"ML overlap F1 {total.f1:.3f} < 0.70"
