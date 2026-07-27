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
from ...recognizers.validators import ein_valid, itin_shape, itin_valid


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


class ItinShapeRecognizer(PatternRecognizer):
    """A `9xx-NN-NNNN` token whose group number is not an issued one.

    The weak half of the ITIN pair. `900-12-3404` fails the group table — 12 is
    not in 70-88, 90-92 or 94-99 — so the recognizer above declines it and the
    number leaves the document intact.

    The value guard is the leading 9, and it is stronger than it looks: the SSA
    issues no area above 899, so a nine-digit `9xx-NN-NNNN` written under a
    taxpayer-identifier label is a taxpayer number or it is nothing. That is
    also what keeps this arm and :class:`~..ssn.SsnShapeRecognizer` disjoint —
    ``ssn_shape`` refuses 9xx and this one requires it, so one token has one
    owner and one SDE id.

    `tax id` and `tin` are kept in the context list even though `EinRecognizer`
    shares them, because an EIN is written `NN-NNNNNNN` and cannot match a
    3-2-4 pattern; the shapes separate the two elements without the context
    words having to.

    0.45 + 0.30 = 0.75, capped below the strong arm's 0.60 + 0.30 = 0.90.
    """

    def __init__(self) -> None:
        d, b = digit_class(True), digit_class_body(True)
        super().__init__(
            "SDE_81",
            [PatternDef(
                rf"(?<![{b}\-])[9q]{d}{{2}}{SEP_REQ}{d}{{2}}{SEP_REQ}{d}{{4}}(?![{b}\-])",
                0.45,
            )],
            context_words=("itin", "individual taxpayer", "tax id",
                           "tax identification", "taxpayer id", "tin"),
            context_boost=0.30,
            context_required=True,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        # The group-table arm owns anything it can prove.
        return digits is not None and itin_shape(digits) and not itin_valid(digits)
