"""SDE_02: US bank routing (ABA) and account numbers."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import (
    DIGIT_CONS,
    SEP_RUN,
    canonicalize_digits,
    digit_class,
    digit_class_body,
)
from ...recognizers.validators import aba_checksum


class RoutingNumberRecognizer(PatternRecognizer):
    """ABA routing number: 9 digits, checksum-validated.

    OCR-aggressive: the ABA mod-10 checksum + valid-prefix gate rejects the
    false positives the B/S/G/Z/q substitutions invite. Base score sits below
    the default pattern threshold — banking context promotes it.

    Fixes a prior wiring bug: the checksum used to run on the raw matched span,
    so any separator or lookalike broke it; it now canonicalizes first.
    """

    def __init__(self) -> None:
        d, b = digit_class(True), digit_class_body(True)
        super().__init__(
            "SDE_02",
            # first AND last chars strict [0-9] — strict last forces the greedy
            # separator run to backtrack to a real digit boundary (see the PAN
            # candidate note); trailing-OCR-letter routing numbers are a
            # documented recall gap.
            [PatternDef(
                rf"(?<![{b}\-.])[0-9](?:{SEP_RUN}{d}){{7}}{SEP_RUN}[0-9](?![{b}\-])(?!\.\d)",
                0.40,
            )],
            context_words=(
                "routing", "aba", "rtn", "wire", "ach", "swift",
                "bank", "transit number",
            ),
            context_boost=0.50,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        return digits is not None and aba_checksum(digits)


class BankAccountRecognizer(PatternRecognizer):
    """Bank account number: 6-17 digits, context required.

    Conservative (O/o/l/I only): no checksum, so aggressive letters would
    over-match. Separators (incl. tab/./!) tolerated inside the run.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            [PatternDef(
                rf"(?<![\d\-.])[0-9][{DIGIT_CONS} \t.\-_/\\!]{{4,18}}[0-9](?![\d\-])(?!\.\d)",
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
        digits = canonicalize_digits(match.group(), aggressive=False)
        return digits is not None and 6 <= len(digits) <= 17
