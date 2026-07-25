"""RedactorConfig validation, the removed-setting sentinels, and derivations."""
from __future__ import annotations

import pickle

import pytest

from amex_pii_redactor import ConfigError, RedactorConfig
from amex_pii_redactor.cores import CoreBudget, detect_cpus
from amex_pii_redactor.masking import DEFAULT_MASK_POLICY, MaskMode, MaskPolicy


def test_defaults_valid():
    cfg = RedactorConfig()
    assert cfg.cores == 2
    assert cfg.latency_mode is False
    assert cfg.ml_threshold == 0.30
    assert cfg.regions == ("us",)
    assert cfg.mask_template == "<{mask}>"


def test_picklable():
    cfg = RedactorConfig(cores=4, enabled_sdes=frozenset({"SDE_11"}))
    clone = pickle.loads(pickle.dumps(cfg))
    assert clone == cfg


def test_pattern_only_config_is_picklable():
    """The pool ships the config to spawned workers; _pattern_only must survive."""
    cfg = RedactorConfig.pattern_only(cores=3)
    clone = pickle.loads(pickle.dumps(cfg))
    assert clone == cfg
    assert clone.ml_enabled is False


def test_mask_policy_config_is_picklable():
    cfg = RedactorConfig(mask=MaskPolicy(mode=MaskMode.FILL, fill_char="#"))
    clone = pickle.loads(pickle.dumps(cfg))
    assert clone.mask_policy == cfg.mask_policy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ml_threshold": 0.0},
        {"ml_threshold": 1.5},
        {"pattern_threshold": -0.1},
        {"cores": 0},
        {"cores": -3},
        {"saturation": 0},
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


# --------------------------------------------------------------- removed knobs
# A silently-ignored `workers=16` is worse than a crash: the caller believes
# they configured parallelism and never learns otherwise.


@pytest.mark.parametrize("value", [0, 1, 4, 16])
def test_workers_is_rejected_with_a_pointer_to_cores(value):
    with pytest.raises(ConfigError, match="cores"):
        RedactorConfig(workers=value)


@pytest.mark.parametrize("value", [-1, 0, 8])
def test_intra_op_threads_is_rejected_with_a_pointer_to_cores(value):
    with pytest.raises(ConfigError, match="cores"):
        RedactorConfig(intra_op_threads=value)


@pytest.mark.parametrize("value", [True, False])
def test_enable_ml_is_rejected_either_way(value):
    """Even `enable_ml=True` is rejected: the name is gone, not just the False."""
    with pytest.raises(ConfigError, match="pattern_only"):
        RedactorConfig(enable_ml=value)


def test_enable_ml_error_explains_the_under_redaction_risk():
    with pytest.raises(ConfigError) as exc:
        RedactorConfig(enable_ml=False)
    message = str(exc.value)
    assert "always on" in message
    assert "under-redact" in message


# ------------------------------------------------------------------- derived


def test_ml_is_on_by_default():
    assert RedactorConfig().ml_enabled is True


def test_pattern_only_factory_disables_ml_and_keeps_other_kwargs():
    cfg = RedactorConfig.pattern_only(cores=3, ml_threshold=0.4)
    assert cfg.ml_enabled is False
    assert cfg.cores == 3
    assert cfg.ml_threshold == 0.4


def test_pattern_only_cannot_be_re_enabled_through_the_sentinel():
    with pytest.raises(ConfigError):
        RedactorConfig.pattern_only(enable_ml=True)


def test_mask_policy_defaults_to_the_shared_placeholder_policy():
    assert RedactorConfig().mask_policy is DEFAULT_MASK_POLICY


def test_mask_policy_follows_a_custom_template():
    cfg = RedactorConfig(mask_template="[[{mask}]]")
    assert cfg.mask_policy.mode is MaskMode.PLACEHOLDER
    assert cfg.mask_policy.template == "[[{mask}]]"


def test_explicit_mask_wins_over_template():
    policy = MaskPolicy(mode=MaskMode.FIXED, literal="XXX")
    cfg = RedactorConfig(mask=policy, mask_template="[[{mask}]]")
    assert cfg.mask_policy is policy


def test_core_budget_reflects_cores_and_latency_mode():
    budget = RedactorConfig(cores=1).core_budget()
    assert isinstance(budget, CoreBudget)
    assert budget.total == 1
    assert budget.ml_threads >= 1 and budget.ml_concurrency >= 1


@pytest.mark.skipif(
    detect_cpus() < 5, reason="needs a ceiling of at least 4 usable cores"
)
def test_pattern_only_budget_spends_cores_on_documents_not_windows():
    """With no inference there is no memory ceiling, so cores go to the pool."""
    ml = RedactorConfig(cores=4).core_budget()
    patterns = RedactorConfig.pattern_only(cores=4).core_budget()
    assert ml.ml_concurrency == 4 and ml.pool_workers == 1
    assert patterns.ml_concurrency == 1 and patterns.pool_workers == 4
    assert patterns.tree_concurrency == 0


def test_core_budget_clamps_rather_than_raising():
    """A config legal on a workstation must still run in a two-core container."""
    with pytest.warns(UserWarning):
        budget = RedactorConfig(cores=10_000).core_budget()
    assert budget.total == budget.ceiling
    assert budget.clamped is True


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
