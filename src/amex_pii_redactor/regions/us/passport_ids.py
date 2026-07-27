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
    """SDE_07: national identification numbers referenced with context.

    `Non-Driver ID is NID-882019-CO` was reported as "no recognizer at all".
    It is not: this recognizer's pattern matches `NID-882019-CO` and always
    did, and `contains_digit` accepts it. What was missing is the *wording* —
    the context list named `state id number` and `identity card` but not the
    label a state DMV actually prints on the card it issues to someone who
    does not drive. A context miss on a `context_required` recognizer is a
    silent non-detection, which is why the list is the thing to widen and the
    pattern is not.

    `compile_context` joins the words of a phrase with a bounded run of the
    separators real data uses, including none, so one entry covers
    `non-driver id`, `non driver id`, `nondriver id` and `non_driver_id`.
    """

    def validate(self, match):
        return contains_digit(match.group(0))

    def __init__(self) -> None:
        super().__init__(
            "SDE_07",
            [PatternDef(r"\b[A-Za-z0-9][A-Za-z0-9\-]{5,19}\b", 0.45)],
            context_words=(
                "national id", "national identification", "identity card",
                "id card number", "government id", "state id number",
                # The DMV's own wording for a card issued to a non-driver, and
                # the two other names the same document goes by. Every one of
                # them names an identity document specifically; `id number` and
                # `identification number` are deliberately *not* here, because
                # `employee identification number` and `employer identification
                # number` are other elements' labels.
                "non-driver id", "non-driver license", "non-driver identification",
                "state identification card", "state id card",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )
