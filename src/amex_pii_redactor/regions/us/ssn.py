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
from ...recognizers.validators import ssn_shape, ssn_valid

_I = re.IGNORECASE

_SSN_CONTEXT = (
    "ssn", "ss#", "ss #", "social security", "soc sec", "socsec",
    "taxpayer id", "tin",
)

#: The shape arm's context list. `taxpayer id` and `tin` come out: they are
#: also `EinRecognizer`'s and `ItinShapeRecognizer`'s wording, and a weak arm
#: that fires on another element's label is how one number ends up reported
#: under two SDE ids. What is left names this element and nothing else.
_SSN_SHAPE_CONTEXT = (
    "ssn", "ss#", "ss #", "social security", "social security number",
    "soc sec", "socsec",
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


class SsnShapeRecognizer(PatternRecognizer):
    """An SSN-shaped token the SSA allocation rules refuse — context required.

    The weak half of the SSN pair, built like
    :class:`~...recognizers.global_.bank_intl.IbanShapeRecognizer`. Gated on a
    validator alone, `SsnRecognizer` leaks `000-12-3403` **whole**: an area of
    `000` is impossible, so the number is certainly not allocated, and it is
    just as certainly somebody's Social Security Number as it was typed,
    transcribed or scanned.

    **Only the canonical 3-2-4 arm.** The strong recognizer also carries a
    fully-spaced arm and a bare-nine-digit arm; neither may appear here. The
    bare arm is nine digits with no structure at all — under a required context
    word it would claim every nine-digit run in a document that says "SSN"
    once, which includes the routing numbers, the passport numbers and the
    account numbers. The spaced arm is the same wide net with separators. The
    required separators of the 3-2-4 form are the shape, and the shape is all
    this arm has.

    ``ssn_shape`` is the value guard: it holds the 9xx range back for the ITIN
    pair and keeps the published fake SSNs out, so what reaches a finding is
    the structurally impossible set — area `000`, area `666`, group `00`,
    serial `0000`.

    0.45 + 0.30: below ``pattern_threshold`` alone, and capped at 0.75, which
    is the strong arm's *un-boosted* score. A valid SSN always outranks one
    that is only shaped like one.
    """

    def __init__(self) -> None:
        da, ba = digit_class(True), digit_class_body(True)
        super().__init__(
            "SDE_11",
            [PatternDef(
                rf"(?<![{ba}\-]){da}{{3}}{SEP_REQ}{da}{{2}}{SEP_REQ}{da}{{4}}(?![{ba}\-])",
                0.45,
            )],
            context_words=_SSN_SHAPE_CONTEXT,
            context_boost=0.30,
            context_required=True,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        # The strong arm owns anything the allocation rules accept.
        return digits is not None and ssn_shape(digits) and not ssn_valid(digits)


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
