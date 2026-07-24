"""SDE_11: US Social Security Number (full / spaced / bare / partial)."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.validators import normalize_digits, ssn_valid

_I = re.IGNORECASE

_SSN_CONTEXT = (
    "ssn", "ss#", "ss #", "social security", "soc sec", "socsec",
    "taxpayer id", "tin",
)


class SsnRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_11",
            [
                # canonical 3-2-4 with -, . or space separators (lookalikes ok)
                PatternDef(
                    r"(?<![0-9OoIl\-])"
                    r"[0-9OoIl]{3}[\-. ][0-9OoIl]{2}[\-. ][0-9OoIl]{4}"
                    r"(?![0-9OoIl\-])",
                    0.75,
                ),
                # fully spaced-out digits: "1 2 3 - 4 5 - 6 7 8 9"
                # (first/last must be true digits — see PAN candidate note)
                PatternDef(
                    r"(?<![0-9OoIl])"
                    r"[0-9](?:[ \-.]{1,3}[0-9OoIl]){7}[ \-.]{1,3}[0-9]"
                    r"(?![ \-.]{0,3}[0-9OoIl])",
                    0.55,
                ),
                # bare 9 digits: too weak alone, context promotes it
                PatternDef(
                    r"(?<![0-9OoIl\-.])[0-9OoIl]{9}(?![0-9OoIl\-])(?!\.\d)",
                    0.35,
                ),
            ],
            context_words=_SSN_CONTEXT,
            context_boost=0.30,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = normalize_digits(match.group())
        return digits is not None and ssn_valid(digits)


class SsnPartialRecognizer(PatternRecognizer):
    """Last-4 disclosures: 'SSN ending in 6789'."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_11",
            [
                PatternDef(
                    r"(?:ssn|social security(?:\s+number)?|ss#)"
                    r"[^\n\d]{0,24}?"
                    r"(?:ending in|ends in|last (?:four|4)(?: digits)?)"
                    r"\s*[:\-]?\s*"
                    r"(\d{4})(?!\d)",
                    0.85,
                    _I,
                ),
            ],
            match_group=1,
        )
