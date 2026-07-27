"""Omitting `mask` moves nothing, on every corpus and both seams.

The mask policy became reachable from the call site. The entire safety
argument for that is this file: a call that says nothing about rendering must
render exactly as it did before, and "before" is defined here as *the config
policy, applied by the code that has always applied it*.

Both seams are covered because there are two, and two is how they come to
disagree — `Redactor.redact` reads the policy in `engine.py`, `drive` reads it
in `driver.py`, and a per-call override added to one and not the other would
show up as one input type rendering differently from another.

Pattern-only, so it is deterministic and runs in the fast suite. Detection is
not touched by any of this — the policy is consulted strictly after `analyze`
returns — and the model-backed corpora are covered by the F1 gates.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig, redact_any
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.masking import MaskMode, MaskPolicy, build_redacted

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
CORPORA = sorted(FIXTURES.glob("corpus_*.jsonl"))
QUIET = RedactOptions(warn_on_zero_findings=False)

#: A config policy that is nobody's default, so "the config was consulted" and
#: "a default happened to match" cannot be confused.
CONFIGURED = MaskPolicy(mode=MaskMode.FILL, fill_char="~")


def texts(corpus: Path) -> list[str]:
    return [
        json.loads(line)["text"]
        for line in corpus.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def plain():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.fixture(scope="module")
def configured():
    with Redactor(RedactorConfig.pattern_only(mask=CONFIGURED)) as r:
        yield r


def test_there_are_twelve_corpora():
    """The differential's coverage is a number, so it is asserted."""
    assert len(CORPORA) == 12


@pytest.mark.parametrize("corpus", CORPORA, ids=lambda p: p.name)
def test_the_engine_seam_renders_the_config_policy_when_no_mask_is_given(
    configured, corpus
):
    for text in texts(corpus):
        expected = build_redacted(
            text, configured.analyze(text), configured.config.mask_policy
        )
        assert configured.redact(text).redacted_text == expected


@pytest.mark.parametrize("corpus", CORPORA, ids=lambda p: p.name)
def test_the_driver_seam_renders_the_config_policy_when_no_mask_is_given(
    configured, corpus
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text in texts(corpus):
            if not text:
                continue
            expected = build_redacted(
                text, configured.analyze(text), configured.config.mask_policy
            )
            result = redact_any(configured, text, kind="text", options=QUIET)
            assert result.redacted_text == expected


@pytest.mark.parametrize("corpus", CORPORA, ids=lambda p: p.name)
def test_naming_the_config_policy_explicitly_changes_nothing(configured, corpus):
    """The override is the identity when it names what was already in force.

    This is the sharpest statement of "no existing default changes": the
    per-call path and the config path produce the same bytes on the same
    policy, so the only thing a per-call policy can change is the policy.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text in texts(corpus):
            if not text:
                continue
            implicit = redact_any(configured, text, kind="text", options=QUIET)
            explicit = redact_any(
                configured, text, kind="text", options=QUIET, mask=CONFIGURED
            )
            assert implicit.redacted_text == explicit.redacted_text


@pytest.mark.parametrize("corpus", CORPORA, ids=lambda p: p.name)
def test_the_two_seams_produce_the_same_bytes_with_no_mask(plain, corpus):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text in texts(corpus):
            if not text:
                continue
            door = redact_any(plain, text, kind="text", options=QUIET)
            assert plain.redact(text).redacted_text == door.redacted_text
