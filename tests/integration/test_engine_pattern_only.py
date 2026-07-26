"""Integration tests: full Redactor pipeline on the pattern path only."""
from __future__ import annotations

import re

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.catalog import all_sdes
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def test_mixed_document(redactor):
    text = (
        "Customer John reached us from 192.168.1.77. SSN 123-45-6789, "
        "card 3782 822463 10005 exp 07/27 cvv: 123, "
        "email john.smith@example.com, phone (555) 867-5309."
    )
    result = redactor.redact(text)
    out = result.redacted_text
    assert "123-45-6789" not in out
    assert "3782 822463 10005" not in out
    assert "123" not in out.split("cvv: ")[-1][:6]
    assert "john.smith@example.com" not in out
    assert "867-5309" not in out
    assert "192.168.1.77" not in out
    assert "<SSN>" in out
    assert "<AMEX_ACCOUNT_NUMBER>" in out
    assert "<EMAIL_ADDRESS>" in out
    assert "<PHONE_NUMBER>" in out
    assert "<IP_ADDRESS>" in out
    assert "<CARD_EXPIRATION_DATE>" in out
    assert "<CARD_SECURITY_CODE>" in out


def test_findings_offsets_match_original(redactor):
    text = "ssn is 123-45-6789 and email a@b.io done"
    for f in redactor.analyze(text):
        assert text[f.start:f.end] == f.matched_text


def test_ssn_wins_overlap_with_phone_shape(redactor):
    # 9 digits with ssn context: SSN (P1) must beat any competing claim
    text = "ssn: 123456789"
    fs = redactor.analyze(text)
    assert [f.sde_id for f in fs] == ["SDE_11"]


def test_empty_and_clean_text(redactor):
    assert redactor.redact("").redacted_text == ""
    clean = "the quick brown fox jumps over the lazy dog"
    res = redactor.redact(clean)
    assert res.redacted_text == clean
    assert res.findings == ()


def test_mask_template_override():
    with Redactor(RedactorConfig.pattern_only(mask_template="[[{mask}]]")) as r:
        out = r.redact("ssn 123-45-6789").redacted_text
        assert "[[SSN]]" in out


def test_mask_override_per_sde():
    cfg = RedactorConfig.pattern_only(mask_overrides={"SDE_11": "SOCIAL"})
    with Redactor(cfg) as r:
        assert "<SOCIAL>" in r.redact("ssn 123-45-6789").redacted_text


def test_enabled_sdes_filter():
    cfg = RedactorConfig.pattern_only(enabled_sdes=frozenset({"SDE_45"}))
    with Redactor(cfg) as r:
        out = r.redact("ssn 123-45-6789 email a@b.io").redacted_text
        assert "123-45-6789" in out          # SSN not enabled
        assert "<EMAIL_ADDRESS>" in out


def test_no_recognizer_names_leak(redactor):
    """Redacted output may only introduce registry mask tokens."""
    text = (
        "ssn 123-45-6789 card 4111111111111111 routing 021000021 for wire "
        "email a@b.io ip 10.1.2.3 password: hunter2 dob: 01/02/1990 born"
    )
    out = redactor.redact(text).redacted_text
    valid_masks = {s.mask for s in all_sdes()}
    for token in re.findall(r"<([A-Z_]+)>", out):
        assert token in valid_masks
    assert "Recognizer" not in out


def test_obfuscated_email_redacts_original_span(redactor):
    text = "contact john (at) gmail (dot) com today"
    res = redactor.redact(text)
    assert res.redacted_text == "contact <EMAIL_ADDRESS> today"


def test_homoglyph_ssn_redacts_cleanly(redactor):
    text = "ssn １２３-45-6789 end"
    res = redactor.redact(text)
    assert res.redacted_text == "ssn <SSN> end"


def test_zero_width_evasion_defeated(redactor):
    text = "ssn 123\u200b-45‍-6789 end"
    res = redactor.redact(text)
    assert "6789" not in res.redacted_text
    assert "<SSN>" in res.redacted_text


def test_pattern_threshold_config():
    # raising pattern_threshold suppresses weak bare-number findings
    strict = RedactorConfig.pattern_only(pattern_threshold=0.9)
    with Redactor(strict) as r:
        fs = r.analyze("num 5558675309")
        assert fs == []


def test_analyze_batch_sequential(redactor):
    texts = ["ssn 123-45-6789", "email a@b.io", "clean text"]
    results = redactor.analyze_batch(texts)
    assert [len(fs) for fs in results] == [1, 1, 0]


def test_redact_batch_small_stays_sequential(redactor):
    texts = ["ssn 123-45-6789"] * 3
    out = redactor.redact_batch(texts)
    assert all("<SSN>" in r.redacted_text for r in out)


def test_repeated_calls_are_deterministic(redactor):
    text = "ssn 123-45-6789 phone 555-867-5309"
    a = redactor.redact(text).redacted_text
    b = redactor.redact(text).redacted_text
    assert a == b


def test_iban_redacts_as_a_bank_account_number(redactor):
    text = "Bank IBAN is GB82WEST12345698765432 for the wire."
    res = redactor.redact(text)
    assert res.redacted_text == "Bank IBAN is <BANK_ACCOUNT_NUMBER> for the wire."


def test_iban_country_prefix_is_not_left_behind(redactor):
    """`BankAccountRecognizer` claims the digit tail; the IBAN must win the
    whole token or the redacted output still names the issuing bank."""
    text = "Bank IBAN is US33CHEM00000012345678 for the wire."
    res = redactor.redact(text)
    assert res.redacted_text == "Bank IBAN is <BANK_ACCOUNT_NUMBER> for the wire."


def test_iban_propagates_to_its_other_occurrences(redactor):
    """SDE_02 is BAN, not PIA, so identity propagation applies: the second
    mention carries no context word of its own."""
    text = (
        "Bank IBAN is GB82WEST12345698765432 on the wire form. "
        "Ops later quoted GB82WEST12345698765432 back to the caller."
    )
    assert "GB82WEST12345698765432" not in redactor.redact(text).redacted_text


def test_mac_address_redacts_as_an_online_identifier(redactor):
    text = "Device MAC address 00:1A:2B:3C:4D:5E on the router."
    res = redactor.redact(text)
    assert res.redacted_text == "Device MAC address <ONLINE_IDENTIFIER> on the router."


def test_an_ip_and_a_mac_on_one_line_keep_their_own_labels(redactor):
    text = "IP address is 10.0.0.45, and device MAC address 00:1A:2B:3C:4D:5E."
    by_sde = {f.sde_id: text[f.start:f.end] for f in redactor.analyze(text)}
    assert by_sde["SDE_57"] == "10.0.0.45"
    assert by_sde["SDE_23"] == "00:1A:2B:3C:4D:5E"


def test_insurance_policy_redacts_with_its_own_mask(redactor):
    text = "Policy number INS-POL-881920-A is active."
    res = redactor.redact(text)
    assert res.redacted_text == "Policy number <INSURANCE_POLICY> is active."


def test_prefixed_drivers_license_redacts_whole(redactor):
    text = "Driver's license DL-83920194-OR was verified."
    res = redactor.redact(text)
    assert res.redacted_text == "Driver's license <DRIVERS_LICENSE> was verified."


def test_prefixed_drivers_license_needs_no_context(redactor):
    text = "He read out DL-56473829-WA and then hung up."
    assert "DL-56473829-WA" not in redactor.redact(text).redacted_text
