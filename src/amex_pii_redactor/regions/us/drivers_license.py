"""SDE_05: US driver's license numbers (common state formats, context req)."""
from __future__ import annotations

from ...recognizers.base import PatternDef, PatternRecognizer


class DriversLicenseRecognizer(PatternRecognizer):
    """State DL formats are generic alphanumerics — context is mandatory."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_05",
            [
                # 1 letter + 7 digits (CA, ...); 1 letter + 12 digits (FL/MI);
                # 2 letters + 6 digits; 7-9 bare digits (TX, NY, OH, ...)
                PatternDef(r"\b[A-Za-z]\d{7}\b", 0.50),
                PatternDef(r"\b[A-Za-z]\d{3}[ \-]?\d{4}[ \-]?\d{4}[ \-]?\d(?:\d)?\b", 0.50),
                PatternDef(r"\b[A-Za-z]{2}\d{6}\b", 0.50),
                PatternDef(r"(?<![A-Za-z\d\-.])\d{7,9}(?![A-Za-z\d\-])(?!\.\d)", 0.40),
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
