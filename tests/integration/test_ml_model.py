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


# --------------------------------------------------------------------------
# The export's IO contract.
#
# `ml/prompt.py` builds six named tensors and `ml/decode.py` reads a rank-4
# span matrix [batch, words, max_width, classes]. That is a property of the
# *checkpoint*, not of GLiNER: the same vendor's `gliner-pii-edge-v1.0`,
# `-small-` and `-large-` are `span_mode: token_level` exports that take four
# tensors and return [batch, words, classes, 3] (start/end/inside scores).
#
# They are a realistic mix-up rather than a hypothetical one, because they
# present the *identical* directory layout `resolve_model_files` looks for --
# same vendor, same `onnx/model_quint8.onnx`, same `tokenizer.json`. Pointing
# `AMEX_PII_MODEL_DIR` at one loads without complaint and then fails at the
# first inference with ORT's `Invalid input name: span_mask`, which names a
# tensor rather than the problem.
#
# These two assertions are what makes "the vendor's other checkpoints are not
# drop-in artifacts" a fact the tree checks rather than a sentence in
# docs/performance.md. See that file for the measurements that settled it.


def test_the_export_presents_the_six_inputs_prompt_builds(ml_model):
    from amex_pii_redactor.ml.prompt import build_batch_inputs

    session = ml_model._get_session()
    declared = {i.name for i in session.get_inputs()}
    built = set(build_batch_inputs(ml_model._tokenizer, [["hello"]], ml_model._labels))
    assert declared == built, (
        f"model declares {sorted(declared)} but prompt.py builds {sorted(built)}; "
        "a token_level checkpoint takes four tensors and needs a different decoder"
    )


def test_the_export_returns_a_span_matrix_not_token_level_logits(ml_model):
    """Rank 4, and the third axis is `max_width` -- not a 3-wide start/end/inside."""
    from amex_pii_redactor.ml.prompt import MAX_WIDTH, build_batch_inputs

    words = ["Cardmember", "Priya", "Raghunathan", "called", "today"]
    inputs = build_batch_inputs(ml_model._tokenizer, [words], ml_model._labels)
    (logits,) = ml_model._get_session().run(None, inputs)
    assert logits.ndim == 4, logits.shape
    assert logits.shape[:2] == (1, len(words)), logits.shape
    assert logits.shape[2] == MAX_WIDTH, (
        f"axis 2 is {logits.shape[2]}, expected max_width={MAX_WIDTH}; "
        "a token_level export puts num_classes here and 3 on the last axis"
    )
    assert logits.shape[3] == len(ml_model._labels), logits.shape
