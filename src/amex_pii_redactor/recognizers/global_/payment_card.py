"""Payment-card recognizers: PAN (Amex / other networks), track data,
expiration date, security code."""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer
from ..validators import (
    expiry_plausible,
    is_amex_pan,
    is_other_network_pan,
    luhn,
    normalize_digits,
)

# 13-19 digits (with lookalikes) separated by at most one space/dash/dot each.
# First and last chars must be true digits so a stray "o"/"l" from an
# adjacent word can never glue onto the number through a space separator.
_PAN_CANDIDATE = (
    r"(?<![0-9OoIl])"
    r"[0-9](?:[ \-.]?[0-9OoIl]){11,17}[ \-.]?[0-9]"
    r"(?![0-9OoIl])"
)

_CARD_CONTEXT = (
    "card", "credit", "debit", "amex", "american express", "visa",
    "mastercard", "discover", "jcb", "pan", "account number", "card number",
    "payment",
)


class AmexPanRecognizer(PatternRecognizer):
    """SDE_01: American Express account number (15 digits, IIN 34/37)."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_01",
            [PatternDef(_PAN_CANDIDATE, 0.90)],
            context_words=_CARD_CONTEXT,
            context_boost=0.10,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = normalize_digits(match.group())
        return digits is not None and is_amex_pan(digits)


class OtherPanRecognizer(PatternRecognizer):
    """SDE_03: Visa / Mastercard / Discover / JCB account number."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_03",
            [PatternDef(_PAN_CANDIDATE, 0.90)],
            context_words=_CARD_CONTEXT,
            context_boost=0.10,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = normalize_digits(match.group())
        return digits is not None and is_other_network_pan(digits)


class TrackDataRecognizer(PatternRecognizer):
    """SDE_12: magstripe track 1 / track 2 data with an embedded valid PAN."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_12",
            [
                # Track 1: %B<PAN>^NAME^YYMM...
                PatternDef(r"%B\d{13,19}\^[^\^?\n]{2,26}\^\d{4}[^?\n]{0,80}\??", 0.95),
                # Track 2: ;<PAN>=YYMM...
                PatternDef(r";\d{13,19}=\d{4}\d{0,32}\??", 0.95),
            ],
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        pan = re.search(r"\d{13,19}", match.group())
        return pan is not None and luhn(pan.group())


class CardExpirationRecognizer(PatternRecognizer):
    """SDE_35: card expiration date (MM/YY, MM/YYYY, MM-YY).

    Base score sits below the default pattern threshold: a bare MM/YY is just
    a date, so a card-ish context word is what promotes it into a finding.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_35",
            [PatternDef(r"(?<![\d/])(0[1-9]|1[0-2])\s*[/\-]\s*(20\d{2}|\d{2})(?![\d/])", 0.40)],
            context_words=(
                "exp", "expiry", "expiration", "expires", "exp date",
                "valid thru", "valid through", "good thru", "good through",
            ) + _CARD_CONTEXT,
            context_boost=0.40,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        return expiry_plausible(int(match.group(1)), int(match.group(2)))


class CardSecurityCodeRecognizer(PatternRecognizer):
    """SDE_36: CVV/CVC (3-4 digits) — meaningless without explicit context."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_36",
            [PatternDef(r"(?<![\d.])\d{3,4}(?!\.?\d)", 0.50)],
            context_words=(
                "cvv", "cvc", "cvv2", "cvc2", "cid", "security code",
                "card verification", "verification code", "card code",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(32, 12),
        )


_PARTIAL_TAIL = (
    r"[^\n\d]{0,24}?"
    r"(?:ending in|ends in|last (?:four|4|5)(?: digits)?)"
    r"\s*[:\-]?\s*"
    r"(\d{4,5})(?!\d)"
)


class AmexPartialPanRecognizer(PatternRecognizer):
    """SDE_01: partial Amex PAN disclosures ("Amex ending in 10005").

    A brandless "card ending in NNNN" also lands here: this is an
    Amex-enterprise library and SDE_01/SDE_03 share risk treatment
    (P1, PCI, PAN), so the default only affects the mask label.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_01",
            [
                PatternDef(
                    r"(?<![a-z])(?:amex|american express)(?![a-z])" + _PARTIAL_TAIL,
                    0.85,
                    re.IGNORECASE,
                ),
                PatternDef(
                    r"(?<![a-z])card(?! type)(?![a-z])" + _PARTIAL_TAIL, 0.75, re.IGNORECASE
                ),
            ],
            match_group=1,
        )


class OtherPartialPanRecognizer(PatternRecognizer):
    """SDE_03: partial other-network PAN disclosures ("Visa ending in 4242")."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_03",
            [
                PatternDef(
                    r"(?<![a-z])(?:visa|master\s?card|discover|jcb)(?![a-z])(?:\s+card)?"
                    + _PARTIAL_TAIL,
                    0.85,
                    re.IGNORECASE,
                ),
            ],
            match_group=1,
        )
