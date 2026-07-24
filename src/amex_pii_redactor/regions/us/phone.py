"""SDE_82: US/NANP telephone, cell, and fax numbers."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.validators import normalize_digits

# punctuation legal in phone formatting but not in generic digit entities
_PHONE_PUNCT = str.maketrans("", "", "+()")


class NanpPhoneRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_82",
            [
                PatternDef(
                    r"(?<![\d(])"
                    r"(?:\+?1[ \-.]?)?"
                    r"(?:\(\d{3}\)[ \-.]?|\d{3}[ \-.])"
                    r"\d{3}[ \-.]\d{4}"
                    r"(?![\d\-])",
                    0.70,
                ),
                # unseparated 10 digits — weak without phone context
                PatternDef(r"(?<![A-Za-z\d\-.])(?:1)?\d{10}(?![A-Za-z\d\-])(?!\.\d)", 0.35),
            ],
            context_words=(
                "phone", "call", "cell", "mobile", "tel", "telephone", "fax",
                "text", "sms", "contact", "reach", "dial", "landline",
            ),
            context_boost=0.30,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        raw = match.group().translate(_PHONE_PUNCT)
        digits = normalize_digits(raw)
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
