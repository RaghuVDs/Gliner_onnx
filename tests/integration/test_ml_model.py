"""Integration tests against the real GLiNER ONNX model (@pytest.mark.model)."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import normalize

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig()) as r:
        yield r


@pytest.fixture(scope="module")
def ml_model():
    from amex_pii_redactor.ml import GlinerOnnxModel

    return GlinerOnnxModel(RedactorConfig())


def test_person_name_detected(ml_model):
    fs = ml_model.predict(normalize("My name is John Smith and I called support."))
    named = [f for f in fs if f.sde_id == "SDE_55"]
    assert named, fs
    t = "My name is John Smith and I called support."
    assert any(t[f.start:f.end] == "John Smith" for f in named)


def test_street_address_detected(ml_model):
    t = "I live at 221 Baker Street, London and work downtown."
    fs = ml_model.predict(normalize(t))
    assert any(f.sde_id == "SDE_80" for f in fs), fs


def test_tokenizer_word_offsets_map_back(ml_model):
    t = "Contact Jane Doe about the account."
    fs = ml_model.predict(normalize(t))
    for f in fs:
        assert 0 <= f.start < f.end <= len(t)
        assert t[f.start:f.end].strip() == t[f.start:f.end]


def test_long_document_chunking(ml_model):
    filler = "The quarterly report shows steady growth across segments. " * 60
    t = filler + "Please contact Maria Gonzalez for details. " + filler
    fs = ml_model.predict(normalize(t))
    hits = [f for f in fs if "Maria" in t[f.start:f.end]]
    assert hits, "entity in the middle of a chunked doc must be found"


def test_no_labels_no_findings():
    cfg = RedactorConfig(enabled_sdes=frozenset({"SDE_11"}))  # no ML SDEs
    from amex_pii_redactor.ml import GlinerOnnxModel

    m = GlinerOnnxModel(cfg)
    assert m.predict(normalize("John Smith lives at 221 Baker Street")) == []


def test_full_engine_ml_plus_pattern(redactor):
    t = (
        "Customer John Smith (SSN 123-45-6789) lives at 742 Evergreen "
        "Terrace, Springfield. Email john.smith@example.com."
    )
    res = redactor.redact(t)
    out = res.redacted_text
    assert "123-45-6789" not in out
    assert "john.smith@example.com" not in out
    assert "John Smith" not in out
    assert "<PERSON_NAME>" in out
    assert "<SSN>" in out
    assert "<EMAIL_ADDRESS>" in out


def test_engine_offsets_still_original(redactor):
    t = "Ms. Émilie Dubois lives at 10 Main St."  # non-ASCII name
    for f in redactor.analyze(t):
        assert t[f.start:f.end] == f.matched_text


def test_ml_threshold_config_respected():
    strict = RedactorConfig(ml_threshold=0.99)
    from amex_pii_redactor.ml import GlinerOnnxModel

    m = GlinerOnnxModel(strict)
    fs = m.predict(normalize("Maybe John was here."))
    assert all(f.score >= 0.99 for f in fs)


def test_empty_and_whitespace(ml_model):
    assert ml_model.predict(normalize("")) == []
    assert ml_model.predict(normalize("   \n\t  ")) == []
