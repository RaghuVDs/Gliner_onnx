"""Re-scoring near-misses in a tight window, using the model already loaded.

A span's score depends on the window it was cut into, and a long window dilutes
it: the same person name measures 0.246-0.274 inside a 5.5 KB transcript and
0.341-0.510 when re-scored with a few words either side. The information is
there; the surrounding context buries it.

This pass can only *add* findings, which is what makes it safe where re-cutting
the primary pass is not — every rejected optimization in `docs/performance.md`
failed because it changed which spans the primary detector saw.

It is off by default anyway, and the tests below pin both halves of why: what it
recovers, and what it costs.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import ConfigError, RedactorConfig
from amex_pii_redactor.engine import Redactor

pytestmark = [pytest.mark.model, pytest.mark.slow]

TRANSCRIPT = (
    "--- CALL TRANSCRIPT ---\n"
    "CALL ID: CALL-2026-0722-0901\n"
    "[00:00:05] AGENT: Thank you for calling support, how can I help?\n"
    "[00:00:27] CALLER: Sure, it's Eleanor Vance. That's E-L-E-A-N-O-R.\n"
    "[00:00:40] CALLER: My email is eleanor dot vance at example dot com.\n"
    "[00:01:02] CALLER: My birth date is March 12th, 1984.\n"
    "[00:01:27] CALLER: It's 742 Evergreen Terrace, Springfield, Oregon 97477.\n"
    "[00:02:04] AGENT: Two security questions are showing on my system here.\n"
    "[00:02:25] CALLER: Her maiden name was Highsmith. H-I-G-H-S-M-I-T-H.\n"
    "[00:03:16] CALLER: The bank account number is 987201938210 on file.\n"
)


def names_left(config: RedactorConfig, text: str, names) -> list[str]:
    with Redactor(config) as redactor:
        out = redactor.redact(text).redacted_text
    return [n for n in names if n in out]


def test_off_by_default():
    """A default this expensive and this lossy has to be opted into."""
    assert RedactorConfig().rescore_floor == 1.0


def test_it_recovers_values_the_primary_pass_buried():
    """The case it exists for: long documents where the model, reading a wide
    window, scores a real value just under its threshold.

    Stated over the corpus rather than one hand-picked name. An earlier version
    of this test asserted that the default missed `Eleanor Vance`, and correctly
    failed the moment a prompt-label fix made the default catch it — a
    precondition on one example is a test that expires.
    """
    import json
    from pathlib import Path

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    docs = [
        json.loads(line)
        for line in (fixtures / "corpus_multiwindow.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    def survivors(config):
        left = 0
        with Redactor(config) as r:
            for doc in docs:
                text = doc["text"]
                out = r.redact(text).redacted_text
                values = {text[e["start"]:e["end"]] for e in doc["entities"]}
                left += sum(1 for v in values if v in out)
        return left

    baseline = survivors(RedactorConfig(cores=8))
    rescored = survivors(RedactorConfig(cores=8, rescore_floor=0.55))
    assert baseline > 0, "precondition: the default leaves something to recover"
    assert rescored < baseline, f"re-scoring recovered nothing ({rescored} vs {baseline})"


def test_it_never_removes_a_finding():
    """Monotone by construction, and asserted rather than assumed.

    This is the property that separates it from every re-chunking optimization
    that was rejected for leaking: those changed what the primary pass saw.
    """
    with Redactor(RedactorConfig(cores=8)) as plain:
        base = {(f.sde_id, f.start, f.end) for f in plain.analyze(TRANSCRIPT)}
    with Redactor(RedactorConfig(cores=8, rescore_floor=0.55)) as rescored:
        after = {(f.sde_id, f.start, f.end) for f in rescored.analyze(TRANSCRIPT)}
    assert base <= after, f"re-scoring dropped {base - after}"


def test_a_clean_document_gains_nothing():
    """Nothing to reconsider means no second inference and no new findings."""
    text = "The order shipped on 03/14 and arrived four days later, undamaged."
    with Redactor(RedactorConfig(cores=8, rescore_floor=0.55)) as r:
        assert r.redact(text).redacted_text == text


@pytest.mark.parametrize("limit", [0, 1])
def test_the_limit_bounds_the_extra_inferences(limit):
    """One extra inference per near-miss, so a pathological document must not
    turn one pass into thousands."""
    cfg = RedactorConfig(cores=8, rescore_floor=0.55, rescore_limit=limit)
    with Redactor(cfg) as r:
        r.analyze(TRANSCRIPT)  # must not raise or hang


def test_a_limit_of_zero_is_the_same_as_off():
    cfg = RedactorConfig(cores=8, rescore_floor=0.55, rescore_limit=0)
    off = RedactorConfig(cores=8)
    with Redactor(cfg) as a, Redactor(off) as b:
        assert [(f.sde_id, f.start, f.end) for f in a.analyze(TRANSCRIPT)] == [
            (f.sde_id, f.start, f.end) for f in b.analyze(TRANSCRIPT)
        ]


# ------------------------------------------------- token-dense input

#: One GUID per line — exactly what `adapters.driver` packs an id column into,
#: since `UNIT_SEP` is a newline. One word here is many subtokens, which is the
#: case a *word*-sized context pad gets wrong.
GUID_COLUMN = "\n".join(f"f47ac10b58cc4372a5670e02b2c3d{i:03d}" for i in range(400))


def test_rescoring_token_dense_text_does_not_overrun_the_encoder():
    """`rescore_window` counts words; the encoder counts tokens.

    Padding a near-miss by 24 words of GUID-shaped text builds a 1020-token
    window against a 512-token limit, and `build_batch_inputs` raises
    `ValueError: chunking budget miscomputed`. The primary pass is bounded by
    both budgets precisely so this cannot happen; the re-score pad has to be
    too, or `rescore_floor` is a crash on every packed id column.
    """
    with Redactor(RedactorConfig(cores=8, rescore_floor=0.55)) as r:
        r.analyze(GUID_COLUMN)  # must not raise


def test_the_packed_adapter_path_survives_rescoring():
    """The same defect as it is actually reached: through `driver.pack`."""
    from amex_pii_redactor.adapters.base import TextUnit
    from amex_pii_redactor.adapters.driver import pack

    units = [
        TextUnit(uid=i, text=f"f47ac10b58cc4372a5670e02b2c3d{i:03d}", group=0, context="id")
        for i in range(400)
    ]
    packed, _starts, ambient = pack(units)
    with Redactor(RedactorConfig(cores=8, rescore_floor=0.55)) as r:
        r.analyze(packed, ambient=ambient)  # must not raise


def test_rescoring_token_dense_text_still_only_adds():
    """Clipping the pad must not cost a finding the default pass already had."""
    with Redactor(RedactorConfig(cores=8)) as plain:
        base = {(f.sde_id, f.start, f.end) for f in plain.analyze(GUID_COLUMN)}
    with Redactor(RedactorConfig(cores=8, rescore_floor=0.55)) as rescored:
        after = {(f.sde_id, f.start, f.end) for f in rescored.analyze(GUID_COLUMN)}
    assert base <= after, f"re-scoring dropped {base - after}"


@pytest.mark.parametrize("pad", [1, 8, 24, 100, 10_000])
@pytest.mark.parametrize("width", [1, 3, 12])
def test_the_context_window_never_exceeds_the_token_budget(pad, width):
    """Asserted directly on the clipping, at every pad the config can produce.

    Token counts here are deliberately lumpy — a real tokenizer does not spend
    the same number of subtokens on every word, and a clipper that assumed it
    did would pass a uniform test and overrun on the first GUID column.
    """
    from amex_pii_redactor.ml import GlinerOnnxModel

    model = GlinerOnnxModel(RedactorConfig(cores=2))
    try:
        counts = [(i % 7) * 5 + 1 for i in range(500)]
        for start in (0, 1, 137, 400, 500 - width):
            end_incl = min(start + width - 1, 499)
            lo, hi = model._context_window(counts, start, end_incl, pad)
            assert lo <= start and end_incl < hi, "the span itself must stay inside"
            assert 0 <= lo < hi <= len(counts)
            span_only = sum(counts[start:end_incl + 1])
            if span_only <= model._budget:
                assert sum(counts[lo:hi]) <= model._budget
    finally:
        model.close()


def test_a_span_too_large_to_rescore_is_declined_not_raised():
    """The pathological tail: one word worth more tokens than the whole budget."""
    from amex_pii_redactor.ml import GlinerOnnxModel

    model = GlinerOnnxModel(RedactorConfig(cores=2))
    try:
        counts = [1, 1, model._budget * 3, 1, 1]
        words = [type("W", (), {"text": "x", "start": i, "end": i + 1})() for i in range(5)]
        assert model._score_span(words, counts, 2, 2, 0, 8) == 0.0
    finally:
        model.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rescore_floor": 0.0},
        {"rescore_floor": 1.5},
        {"rescore_floor": -0.1},
        {"rescore_window": 0},
        {"rescore_limit": -1},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ConfigError):
        RedactorConfig(**kwargs)
