"""SDE_81: US tax identifiers (EIN, ITIN)."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.validators import ein_valid, itin_valid, normalize_digits


class EinRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_81",
            [PatternDef(r"(?<![\d\-])\d{2}-\d{7}(?![\d\-])", 0.70)],
            context_words=("ein", "fein", "tax id", "employer identification",
                           "tax identification", "tin"),
            context_boost=0.25,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = normalize_digits(match.group())
        return digits is not None and ein_valid(digits)


class ItinRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_81",
            [PatternDef(r"(?<![\d\-])9\d{2}[\-. ]\d{2}[\-. ]\d{4}(?![\d\-])", 0.60)],
            context_words=("itin", "individual taxpayer", "tax id", "tin"),
            context_boost=0.30,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = normalize_digits(match.group())
        return digits is not None and itin_valid(digits)
