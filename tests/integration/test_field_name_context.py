"""Field names as context, end to end through the real recognizers.

The same field is spelled a dozen ways once data leaves prose — CSV headers,
JSON keys, form labels, SQL columns. Every one of them has to supply context,
because a context miss on a `context_required` recognizer is a silent
non-detection rather than a visible error.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def redacted(redactor, text: str) -> str:
    return redactor.redact(text).redacted_text


ABA = "021000021"


@pytest.mark.parametrize(
    "label",
    [
        "routing number",
        "routing_number",
        "routing-number",
        "routing.number",
        "Routing Number",
        "ROUTING_NUMBER",
        "routingNumber",
        "routingNo",
        "customerRoutingId",
        "bank routing",
        "aba",
        "ABA",
    ],
)
def test_every_spelling_of_a_routing_label_supplies_context(redactor, label):
    out = redacted(redactor, f"{label}: {ABA}")
    assert ABA not in out, f"{label!r} failed to supply context"
    assert "<BANK_ACCOUNT_NUMBER>" in out


@pytest.mark.parametrize(
    "label",
    ["quantityShipped", "lineItemCount", "invoiceSequence", "batchId", "qty"],
)
def test_unrelated_field_names_do_not_supply_context(redactor, label):
    """The precision half. These digits are not a routing number."""
    assert ABA in redacted(redactor, f"{label}: {ABA}")


@pytest.mark.parametrize(
    ("label", "value", "mask"),
    [
        ("socialSecurityNumber", "123-45-6789", "<SSN>"),
        ("social_security_number", "123-45-6789", "<SSN>"),
        ("e-mail", "jane@example.com", "<EMAIL_ADDRESS>"),
        ("emailAddress", "jane@example.com", "<EMAIL_ADDRESS>"),
        ("cardSecurityCode", "123", "<CARD_SECURITY_CODE>"),
        ("card_security_code", "123", "<CARD_SECURITY_CODE>"),
    ],
)
def test_labelled_values_across_sdes(redactor, label, value, mask):
    out = redacted(redactor, f"{label}: {value}")
    assert value not in out
    assert mask in out


def test_all_caps_prose_does_not_manufacture_context(redactor):
    """`BANKRUPTCY` must not decompose into the `bank` context word.

    The document contains a camel hump elsewhere, so the camel-aware matcher
    really is in use here — this is not passing by accident.
    """
    text = f"BANKRUPTCY NOTICE filed, caseRef 8812, reference {ABA}"
    assert ABA in redacted(redactor, text)


def test_a_csv_row_with_camel_headers(redactor):
    header = "customerName,accountNumber,routingNumber,quantityShipped"
    row = "John Smith,4111111111111111,021000021,021000021"
    out = redacted(redactor, f"{header}\n{row}")
    assert "4111111111111111" not in out
    # The header line itself carries no values and must come through intact.
    assert header in out
