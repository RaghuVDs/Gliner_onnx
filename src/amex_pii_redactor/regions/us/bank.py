"""SDE_02: US bank routing (ABA) and account numbers."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.validators import aba_checksum, normalize_digits


class RoutingNumberRecognizer(PatternRecognizer):
    """ABA routing number: 9 digits, checksum-validated.

    Base score sits below the default pattern threshold — a checksum match on
    a bare 9-digit number is not rare enough alone; banking context promotes.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            [PatternDef(r"(?<![\d\-.])\d{9}(?![\d\-])(?!\.\d)", 0.40)],
            context_words=(
                "routing", "aba", "rtn", "wire", "ach", "swift",
                "bank", "transit number",
            ),
            context_boost=0.50,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        return aba_checksum(match.group())


class BankAccountRecognizer(PatternRecognizer):
    """Bank account number: 6-17 digits, context required."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            [PatternDef(
                r"(?<![\d\-.])[0-9][0-9OoIl \-]{4,18}[0-9](?![\d\-])(?!\.\d)",
                0.45,
            )],
            context_words=(
                "account number", "account #", "acct", "acct no", "acc no",
                "bank account", "checking account", "savings account",
                "checking", "savings", "iban", "deposit account",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = normalize_digits(match.group())
        return digits is not None and 6 <= len(digits) <= 17
