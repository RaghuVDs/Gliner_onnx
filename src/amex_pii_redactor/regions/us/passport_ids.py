"""SDE_08 (passport), SDE_06 (green card), SDE_07 (national ID) — US region.

All three are generic alphanumeric shapes; explicit document context is
mandatory for a finding.
"""
from __future__ import annotations

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import SEP_RUN, digit_class, digit_class_body
from ...recognizers.validators import contains_digit

_D = digit_class(False)   # conservative O/o/l/I tolerance (context-gated)
_B = digit_class_body(False)


class PassportRecognizer(PatternRecognizer):
    """SDE_08: US passport (9 digits, or next-gen 1 letter + 8 digits)."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_08",
            [
                PatternDef(rf"\b[A-Za-z]{_D}{{8}}\b", 0.50),
                PatternDef(rf"(?<![A-Za-z{_B}\-.]){_D}{{9}}(?![A-Za-z{_B}\-])(?!\.\d)", 0.40),
            ],
            context_words=("passport", "passport number", "passport no", "passport #"),
            context_boost=0.45,
            context_required=True,
            context_window=(56, 16),
        )


class GreenCardRecognizer(PatternRecognizer):
    """SDE_06: permanent resident / alien registration numbers."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_06",
            [
                # USCIS card number: 3 letters + 10 digits
                PatternDef(rf"\b[A-Za-z]{{3}}{_D}{{10}}\b", 0.55),
                # A-Number: A + 8-9 digits
                PatternDef(rf"\b[Aa]{SEP_RUN}{_D}{{8,9}}\b", 0.50),
            ],
            context_words=(
                "green card", "permanent resident", "uscis",
                "alien registration", "alien number", "a-number", "a number",
                "resident card",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(56, 16),
        )


class NationalIdRecognizer(PatternRecognizer):
    """SDE_07: national identification numbers referenced with context."""

    def validate(self, match):
        return contains_digit(match.group(0))

    def __init__(self) -> None:
        super().__init__(
            "SDE_07",
            [PatternDef(r"\b[A-Za-z0-9][A-Za-z0-9\-]{5,19}\b", 0.45)],
            context_words=(
                "national id", "national identification", "identity card",
                "id card number", "government id", "state id number",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )
