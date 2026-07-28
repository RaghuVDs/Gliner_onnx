"""The chunker's two safety invariants, asserted on real window sets.

`tests/unit/test_chunking.py` proves containment over synthetic token counts,
where every word costs exactly one token. That is the easy case, and it is not
the one that ships: the token budget is what actually binds on GUID-heavy
column data, where one word can be seventeen subtokens. These tests run the
real tokenizer over the real corpora and check the two things a window cut can
break.

* **Containment** — every span the model is capable of emitting (up to
  `MAX_WIDTH` words) lies wholly inside at least one window that is actually
  run. A span that straddles every boundary is never scored whole, and the
  result is a silent non-detection rather than a failure.
* **Offset integrity** — `original[f.start:f.end] == f.matched_text` on
  documents long enough to be cut into dozens of windows. Offset mapping is
  this library's leak surface: a finding whose offsets have drifted redacts the
  wrong characters and leaves the right ones readable.

Both are pinned here because every chunking optimisation `docs/performance.md`
rejects was rejected on evidence of exactly this shape, and because the
sentence- and paragraph-aware strategies measured in that document were built,
run against these assertions, and removed. The next person to try a re-cut
should find the invariants already executable.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.ml import GlinerOnnxModel
from amex_pii_redactor.ml.chunking import chunk_words
from amex_pii_redactor.ml.prompt import MAX_WIDTH
from amex_pii_redactor.ml.splitter import split_words
from amex_pii_redactor.normalize import normalize

pytestmark = pytest.mark.model

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _docs(name: str) -> list[str]:
    return [
        json.loads(line)["text"]
        for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def model():
    m = GlinerOnnxModel(RedactorConfig(cores=2))
    yield m
    m.close()


def _live_windows(model, text):
    """The windows `_score` would actually hand to the encoder, for ``text``.

    Windows whose token total exceeds the budget are dropped before inference
    (an unsplittable base64 blob), so they cannot be counted as covering
    anything -- which is precisely the case a naive containment check gets
    wrong.
    """
    words = split_words(normalize(text).text)
    counts = model._tokenizer.count_tokens_per_word([w.text for w in words])
    return words, [
        (s, e)
        for s, e in chunk_words(
            counts,
            model._budget,
            model.config.chunk_overlap_words,
            model.config.max_chunk_words,
        )
        if sum(counts[s:e]) <= model._budget
    ]


@pytest.mark.slow
@pytest.mark.parametrize(
    "corpus", ["corpus_multiwindow.jsonl", "corpus_tabular.jsonl", "corpus_ml.jsonl"]
)
def test_every_emittable_span_lies_inside_one_real_window(model, corpus):
    for i, text in enumerate(_docs(corpus)):
        words, live = _live_windows(model, text)
        if not words:
            continue
        assert live, f"{corpus} doc {i}: no runnable window at all"
        for start in range(len(words)):
            width = min(MAX_WIDTH, len(words) - start)
            assert any(s <= start and start + width <= e for s, e in live), (
                f"{corpus} doc {i}: the {width}-word span at word {start} "
                f"straddles every window boundary and can never be scored whole"
            )


@pytest.mark.slow
def test_containment_holds_on_a_packed_batch_with_no_sentence_in_it(model):
    """The adapter shape: one GUID per cell, no punctuation, no prose.

    Token-dense enough that the token budget binds many words before the word
    budget would, which is the regime the synthetic unit tests cannot reach.
    """
    from amex_pii_redactor.adapters.base import TextUnit
    from amex_pii_redactor.adapters.driver import pack

    units = [
        TextUnit(uid=i, text=f"f47ac10b58cc4372a5670e02b2c3d{i:03d}", group=0, context="id")
        for i in range(400)
    ]
    packed, _starts, _ambient = pack(units)
    words, live = _live_windows(model, packed)
    assert len(live) > 1, "precondition: this must be a multi-window blob"
    for start in range(len(words)):
        width = min(MAX_WIDTH, len(words) - start)
        assert any(s <= start and start + width <= e for s, e in live), (
            f"the {width}-word span at word {start} fits in no runnable window"
        )


@pytest.mark.slow
@pytest.mark.parametrize("corpus", ["corpus_multiwindow.jsonl"])
def test_offsets_survive_a_document_cut_into_many_windows(corpus):
    """The leak surface, fuzzed over the longest documents in the repository."""
    with Redactor(RedactorConfig(cores=8)) as r:
        for i, text in enumerate(_docs(corpus)):
            findings = r.analyze(text)
            assert findings, f"{corpus} doc {i}: precondition, nothing detected"
            for f in findings:
                assert 0 <= f.start < f.end <= len(text), (
                    f"{corpus} doc {i}: {f.sde_id} span [{f.start}:{f.end}] is "
                    f"outside a {len(text)}-character document"
                )
                assert text[f.start:f.end] == f.matched_text, (
                    f"{corpus} doc {i}: {f.sde_id} offsets drifted — "
                    f"{text[f.start:f.end]!r} != {f.matched_text!r}"
                )
