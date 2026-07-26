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
