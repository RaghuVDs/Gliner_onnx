"""SDE_05: US driver's license numbers (common state formats, context req)."""
from __future__ import annotations

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import SEP_RUN, digit_class, digit_class_body

_D = digit_class(False)   # conservative O/o/l/I tolerance (context-gated)
_B = digit_class_body(False)


class DriversLicenseRecognizer(PatternRecognizer):
    """State DL formats are generic alphanumerics — context is mandatory."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_05",
            [
                # 1 letter + 7 digits (CA, ...); 1 letter + 12 digits (FL/MI);
                # 2 letters + 6 digits; 7-9 bare digits (TX, NY, OH, ...)
                PatternDef(rf"\b[A-Za-z]{_D}{{7}}\b", 0.50),
                PatternDef(rf"\b[A-Za-z]{_D}{{3}}{SEP_RUN}{_D}{{4}}{SEP_RUN}{_D}{{4}}{SEP_RUN}{_D}{{1,2}}\b", 0.50),
                PatternDef(rf"\b[A-Za-z]{{2}}{_D}{{6}}\b", 0.50),
                PatternDef(rf"(?<![A-Za-z{_B}\-.]){_D}{{7,9}}(?![A-Za-z{_B}\-])(?!\.\d)", 0.40),
            ],
            context_words=(
                "driver's license", "drivers license", "driver license",
                "driving license", "dl#", "dl #", "dl no", "dl number",
                "license number", "license no", "lic no", "lic#", "cdl",
                "operator license",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(56, 16),
        )
