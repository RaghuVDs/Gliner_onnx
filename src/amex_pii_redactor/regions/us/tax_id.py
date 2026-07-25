"""SDE_81: US tax identifiers (EIN, ITIN)."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import (
    SEP_REQ,
    canonicalize_digits,
    digit_class,
    digit_class_body,
)
from ...recognizers.validators import ein_valid, itin_valid


class EinRecognizer(PatternRecognizer):
    """OCR-aggressive (gated by ein_valid campus-prefix check).

    Fixes dead code: the old regex was strict ``\\d``, so the validator's
    lookalike tolerance was unreachable.
    """

    def __init__(self) -> None:
        d, b = digit_class(True), digit_class_body(True)
        super().__init__(
            "SDE_81",
            # separator REQUIRED (an EIN is written NN-NNNNNNN; the dash is
            # what lets it fire at 0.70 without context vs a bare 9-digit run)
            [PatternDef(rf"(?<![{b}\-]){d}{{2}}{SEP_REQ}{d}{{7}}(?![{b}\-])", 0.70)],
            context_words=("ein", "fein", "tax id", "employer identification",
                           "tax identification", "tin"),
            context_boost=0.25,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        return digits is not None and ein_valid(digits)


class ItinRecognizer(PatternRecognizer):
    """OCR-aggressive (gated by itin_valid: leading 9 + group ranges).

    The leading digit allows ``q`` (OCR for 9); itin_valid re-checks
    ``digits[0] == '9'`` after canonicalization.
    """

    def __init__(self) -> None:
        d, b = digit_class(True), digit_class_body(True)
        super().__init__(
            "SDE_81",
            [PatternDef(
                rf"(?<![{b}\-])[9q]{d}{{2}}{SEP_REQ}{d}{{2}}{SEP_REQ}{d}{{4}}(?![{b}\-])",
                0.60,
            )],
            context_words=("itin", "individual taxpayer", "tax id", "tin"),
            context_boost=0.30,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        return digits is not None and itin_valid(digits)
