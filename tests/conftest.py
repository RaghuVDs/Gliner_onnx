"""Shared fixtures: model-dir discovery, @pytest.mark.model gating, and the
document set every differential ("old path == new path") test runs over."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("AMEX_PII_MODEL_DIR", REPO_ROOT / "gliner-pii-base"))
FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: Every labeled corpus, not only the four the F1 floors are stated over.
#: A differential test asks "did this change any answer anywhere", which is a
#: broader question than "did the gated numbers move" — the four frozen corpora
#: cover 11 SDEs between them, while these ten reach every recognizer and the
#: multi-window and tabular shapes the frozen four have none of.
CORPORA = (
    "corpus_structured.jsonl",
    "corpus_messy.jsonl",
    "corpus_ocr.jsonl",
    "corpus_ml.jsonl",
    "corpus_coverage.jsonl",
    "corpus_tabular.jsonl",
    "corpus_negatives.jsonl",
    "corpus_ocr_hard.jsonl",
    "corpus_multiwindow.jsonl",
    "corpus_ml_coverage.jsonl",
)

#: Shapes a labeled corpus does not contain: empty and whitespace input,
#: bare triggers with no value, values with no trigger, confusables and
#: zero-width characters inside a trigger, de-obfuscated addresses, camelCase
#: field names, and a document long enough that a trigger falls outside every
#: context window. A latency change that alters any of these is not
#: semantics-preserving however good its numbers are.
ADVERSARIAL: tuple[str, ...] = (
    "", " ", "\n\n", "cvv", "cvv:", "CVV 123", "CvV 123", "cvvcode 123",
    "the cvvs are 123", "no context at all 4111111111111111",
    "card 4111111111111111 and amex 378282246310005 together",
    "3782-822463-10005", "378282246310005 378282246310005",
    "dob: 01/02/1990", "passport number", "badge number A12345",
    "membership rewards 123456789012", "driver's license D1234567",
    "e-mail j at example dot com", "j (at) example (dot) com",
    "reach me at john dot smith at example dot com",
    "No further action required at this time; follow-up scheduled.",
    "routingNumber 021000021", "accountNumber 4111111111111111",
    "security answer: Fluffy", "%B378282246310005^DOE/JOHN^2707101?",
    ";4111111111111111=27071010000000000000?",
    "password is Hunter2x", "pin: 4821", "ssn ending in 6789",
    "Visa ending in 4242", "Amex ending in 10005",
    "\u200bcvv\u200b 123", "ｃｖｖ 123", "café 3782 822463 10005",
    "ﬁancé ssn 123-45-6789", "x" * 3000 + " cvv 123",
)


def corpus_documents() -> list[str]:
    """Every labeled document from all four corpora, in file order."""
    docs: list[str] = []
    for name in CORPORA:
        text = (FIXTURES / name).read_text(encoding="utf-8")
        docs += [json.loads(line)["text"] for line in text.splitlines() if line.strip()]
    return docs


@pytest.fixture(scope="session")
def differential_texts() -> list[str]:
    """The labeled corpora plus the adversarial strings, as one list."""
    return corpus_documents() + list(ADVERSARIAL)

_HAS_MODEL = (MODEL_DIR / "onnx" / "model_quint8.onnx").is_file() and (
    MODEL_DIR / "tokenizer.json"
).is_file()


def pytest_collection_modifyitems(config, items):
    if _HAS_MODEL:
        return
    skip = pytest.mark.skip(reason=f"GLiNER model not found under {MODEL_DIR}")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return MODEL_DIR
