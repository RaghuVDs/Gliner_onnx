"""RedactorConfig validation tests."""
from __future__ import annotations

import pickle

import pytest

from amex_pii_redactor import ConfigError, RedactorConfig


def test_defaults_valid():
    cfg = RedactorConfig()
    assert cfg.workers == 2
    assert cfg.ml_threshold == 0.30
    assert cfg.regions == ("us",)
    assert cfg.mask_template == "<{mask}>"


def test_picklable():
    cfg = RedactorConfig(workers=4, enabled_sdes=frozenset({"SDE_11"}))
    clone = pickle.loads(pickle.dumps(cfg))
    assert clone == cfg


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ml_threshold": 0.0},
        {"ml_threshold": 1.5},
        {"pattern_threshold": -0.1},
        {"workers": 0},
        {"intra_op_threads": -1},
        {"max_chunk_tokens": 8},
        {"chunk_overlap_words": 4},
        {"regions": ("uk",)},
        {"mask_template": "REDACTED"},
        {"enabled_sdes": frozenset({"SDE_99"})},
        {"mask_overrides": {"BOGUS": "X"}},
        {"per_label_thresholds": {"SDE_11": 2.0}},
        {"per_label_thresholds": {"SDE_99": 0.5}},
    ],
)
def test_invalid_configs_raise(kwargs):
    with pytest.raises(ConfigError):
        RedactorConfig(**kwargs)


def test_mask_for_override_wins():
    cfg = RedactorConfig(mask_overrides={"SDE_11": "SOCIAL"})
    assert cfg.mask_for("SDE_11") == "SOCIAL"
    assert cfg.mask_for("SDE_45") == "EMAIL_ADDRESS"


def test_is_enabled_default_follows_detectable():
    cfg = RedactorConfig()
    assert cfg.is_enabled("SDE_11")       # detectable
    assert not cfg.is_enabled("SDE_32")   # band level: metadata only


def test_is_enabled_explicit_set():
    cfg = RedactorConfig(enabled_sdes=frozenset({"SDE_45"}))
    assert cfg.is_enabled("SDE_45")
    assert not cfg.is_enabled("SDE_11")
