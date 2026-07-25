"""SDE_11: US Social Security Number (full / spaced / bare / partial)."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import (
    SEP_REQ,
    canonicalize_digits,
    digit_class,
    digit_class_body,
)
from ...recognizers.validators import ssn_valid

_I = re.IGNORECASE

_SSN_CONTEXT = (
    "ssn", "ss#", "ss #", "social security", "soc sec", "socsec",
    "taxpayer id", "tin",
)


class SsnRecognizer(PatternRecognizer):
    """OCR-aggressive on the separated arms (gated by ssn_valid structural
    check); the bare-9 arm stays conservative because it has no separator
    signal and fires only when SSN context promotes it."""

    def __init__(self) -> None:
        da, ba = digit_class(True), digit_class_body(True)     # aggressive
        dc, bc = digit_class(False), digit_class_body(False)   # conservative
        super().__init__(
            "SDE_11",
            [
                # canonical 3-2-4; separator REQUIRED so it never collapses
                # into the context-gated bare-9 arm. OCR separators (!/../tab)
                # and lookalikes tolerated.
                PatternDef(
                    rf"(?<![{ba}\-]){da}{{3}}{SEP_REQ}{da}{{2}}{SEP_REQ}{da}{{4}}(?![{ba}\-])",
                    0.75,
                ),
                # fully spaced-out digits: "1 2 3 - 4 5 - 6 7 8 9"
                # (first/last strict digits — no-glue rule from PAN candidate)
                PatternDef(
                    rf"(?<![{ba}])[0-9](?:{SEP_REQ}{da}){{7}}{SEP_REQ}[0-9](?!{SEP_REQ}?[{ba}])",
                    0.55,
                ),
                # bare 9 digits: conservative, too weak alone, context promotes
                PatternDef(
                    rf"(?<![{bc}\-.]){dc}{{9}}(?![{bc}\-])(?!\.\d)",
                    0.35,
                ),
            ],
            context_words=_SSN_CONTEXT,
            context_boost=0.30,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        # Aggressive canonicalization: the separated arms carry OCR letters;
        # the bare-9 arm only ever holds conservative lookalikes, which the
        # aggressive map is a superset of, so this is correct for all arms.
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        return digits is not None and ssn_valid(digits)


class SsnPartialRecognizer(PatternRecognizer):
    """Last-4 disclosures: 'SSN ending in 6789'.

    Anchors on the disclosure wording rather than on `ssn`, which appears in
    any document that also carries a full SSN and so would gate nothing.
    """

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
            anchors=("ending in", "ends in", "last four", "last 4"),
            match_group=1,
        )
