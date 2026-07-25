"""Mask policy wired through the full Redactor, including the pool path.

`MaskPolicy` has its own unit tests; these check the parts only an end-to-end
run can: that `RedactorConfig.mask` actually reaches `build_redacted`, that the
policy survives the trip to a spawned worker, and that no mode leaves a secret
behind on real detector output.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.masking import MaskMode, MaskPolicy
from amex_pii_redactor.parallel import MIN_TOTAL_CHARS

TEXT = (
    "Case note: SSN 123-45-6789, email jane.doe@example.com, "
    "card 3782 822463 10005."
)
SECRETS = ("123-45-6789", "jane.doe@example.com", "3782 822463 10005")


def redact_with(policy: MaskPolicy | None) -> str:
    cfg = RedactorConfig.pattern_only(mask=policy) if policy else RedactorConfig.pattern_only()
    with Redactor(cfg) as r:
        return r.redact(TEXT).redacted_text


def test_default_is_the_placeholder_style():
    out = redact_with(None)
    assert "<SSN>" in out and "<EMAIL_ADDRESS>" in out


def test_fixed_mode_replaces_every_finding_with_the_literal():
    out = redact_with(MaskPolicy(mode=MaskMode.FIXED, literal="****"))
    assert "****" in out
    assert "<SSN>" not in out
    assert out.count("****") == 3


def test_fill_mode_preserves_the_document_length():
    out = redact_with(MaskPolicy(mode=MaskMode.FILL))
    assert len(out) == len(TEXT)
    assert "***********" in out          # the 11-char SSN
    assert "<SSN>" not in out


def test_per_sde_policy_mixes_styles_in_one_document():
    policy = MaskPolicy(per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FILL)})
    out = redact_with(policy)
    assert "***********" in out          # SSN filled
    assert "<EMAIL_ADDRESS>" in out      # everything else still a placeholder


@pytest.mark.parametrize(
    "policy",
    [
        None,
        MaskPolicy(mode=MaskMode.FIXED, literal="[REDACTED]"),
        MaskPolicy(mode=MaskMode.FILL),
        MaskPolicy(mode=MaskMode.FILL, fill_char="#", fill_max=4),
        MaskPolicy(template="{{{mask}}}"),
        MaskPolicy(per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FIXED, literal="X")}),
    ],
)
def test_no_policy_shape_leaks_a_secret(policy):
    """Including fill_max=4, which makes the mask *shorter* than the match."""
    out = redact_with(policy)
    for secret in SECRETS:
        assert secret not in out


def test_findings_keep_the_semantic_sde_token_whatever_the_style():
    """The audit trail must not degrade when the visible style changes."""
    cfg = RedactorConfig.pattern_only(mask=MaskPolicy(mode=MaskMode.FIXED, literal="X"))
    with Redactor(cfg) as r:
        findings = r.analyze(TEXT)
    assert {f.mask for f in findings} >= {"SSN", "EMAIL_ADDRESS"}


def test_mask_template_still_works_for_pre_0_2_callers():
    cfg = RedactorConfig.pattern_only(mask_template="[{mask}]")
    with Redactor(cfg) as r:
        assert "[SSN]" in r.redact(TEXT).redacted_text


@pytest.mark.slow
def test_policy_survives_the_process_pool():
    """A live callable would pickle-fail here; an import string does not."""
    policy = MaskPolicy(mode=MaskMode.FILL, fill_char="#")
    cfg = RedactorConfig.pattern_only(cores=2, mask=policy)
    texts = [TEXT + " padding text " * 1000 for _ in range(16)]
    assert sum(map(len, texts)) > MIN_TOTAL_CHARS
    with Redactor(cfg) as r:
        pooled = r.redact_batch(texts)
        assert r._pool is not None
        sequential = [r.redact(t) for t in texts]
    assert [p.redacted_text for p in pooled] == [s.redacted_text for s in sequential]
    assert "###########" in pooled[0].redacted_text
