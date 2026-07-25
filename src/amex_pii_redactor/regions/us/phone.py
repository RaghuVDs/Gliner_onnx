"""SDE_82: US/NANP telephone, cell, and fax numbers."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import (
    SEP_REQ,
    SEP_RUN,
    canonicalize_digits,
    digit_class,
    digit_class_body,
)

# punctuation legal in phone formatting but not in generic digit entities
_PHONE_PUNCT = str.maketrans("", "", "+()")


class NanpPhoneRecognizer(PatternRecognizer):
    """OCR-aggressive on the separated arm (gated by the NANP structural
    check); the bare-10 arm is conservative and only fires with context."""

    def __init__(self) -> None:
        da, ba = digit_class(True), digit_class_body(True)     # aggressive
        dc = digit_class(False)                                 # conservative
        super().__init__(
            "SDE_82",
            [
                PatternDef(
                    rf"(?<![{ba}(])"
                    rf"(?:\+?1{SEP_RUN})?"
                    rf"(?:\({da}{{3}}\){SEP_RUN}|{da}{{3}}{SEP_REQ})"
                    rf"{da}{{3}}{SEP_REQ}{da}{{4}}"
                    rf"(?![{ba}\-])",
                    0.70,
                ),
                # unseparated 10 digits — conservative, weak without context
                PatternDef(rf"(?<![A-Za-z\d\-.])(?:1)?{dc}{{10}}(?![A-Za-z{ba}\-])(?!\.\d)", 0.35),
            ],
            context_words=(
                "phone", "call", "cell", "mobile", "tel", "telephone", "fax",
                "text", "sms", "contact", "reach", "dial", "landline",
            ),
            context_boost=0.30,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        raw = match.group().translate(_PHONE_PUNCT)
        digits = canonicalize_digits(raw, aggressive=self.ocr_aggressive)
        if digits is None:
            return False
        if len(digits) == 11:
            if not digits.startswith("1"):
                return False
            digits = digits[1:]
        if len(digits) != 10:
            return False
        # NANP: area code and exchange both start 2-9; area not x11
        if digits[0] < "2" or digits[3] < "2":
            return False
        # N11 service codes aren't valid area codes
        return not digits[1] == digits[2] == "1"
