"""SDE_05: US driver's license numbers (common state formats, context req)."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer
from ...recognizers.charset import SEP_RUN, digit_class, digit_class_body

_D = digit_class(False)   # conservative O/o/l/I tolerance (context-gated)
_B = digit_class_body(False)

#: USPS two-letter codes: the fifty states, DC and the territories. The value
#: guard for the suffix arm below -- `DL-83920194-OR` names Oregon and
#: `DL-83920194-ZZ` names nothing, so only a real jurisdiction may extend the
#: span over those three extra characters.
_USPS_SOURCE = (
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
    "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV "
    "WI WY DC AS GU MP PR VI"
)
_USPS_CODES = frozenset(_USPS_SOURCE.split())

#: `DL-83920194-OR`.
#:
#: **The hyphen after `DL` is required, and that is a precision rule, not
#: punctuation.** `DL66778899` was matched by an earlier draft and the coverage
#: corpus rejected it: `DL` is Delta's IATA code, so two letters glued to six
#: to twelve digits is a frequent-flyer number (SDE_68) at least as readily as
#: a licence. Three SDE_68 gold values were lost to exactly that. The separator
#: is what makes the prefix a prefix rather than the first two characters of an
#: airline's loyalty number, and every licence in the reference transcript
#: carries it.
#:
#: The suffix separator is likewise a hyphen only, never a space: with a space
#: allowed, `DL-83920194 in the file` would take `in` as Indiana and redact two
#: words of the sentence along with the licence.
_DL_WITH_STATE = (
    r"(?<![A-Za-z0-9])[Dd][Ll]-[0-9]{5,12}-(?P<state>[A-Za-z]{2})(?![A-Za-z0-9])"
)

#: `DL-83920194` -- and the fallback that keeps a
#: rejected suffix from costing the number. `finditer` resumes *past* a match
#: whose validator refused it, so a single pattern with an optional suffix
#: would match `DL-83920194-ZZ`, fail the jurisdiction check, and delete the
#: licence inside it. Running the shorter pattern independently is the same fix
#: the PAN pair uses for its edge-tolerant candidate, and it makes the suffix
#: arm provably additive: where the suffix is real, the longer span wins
#: overlap resolution on length and the shorter one is fully covered.
_DL_BARE = r"(?<![A-Za-z0-9])[Dd][Ll]-[0-9]{5,12}(?![A-Za-z0-9])"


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


class PrefixedDriversLicenseRecognizer(PatternRecognizer):
    """SDE_05: the explicit `DL-` form — unambiguous, so no context required.

    The recognizer above cannot take this shape. Its patterns are generic
    alphanumeric runs, which is why the whole thing is context-gated, and in a
    transcript that says only `He read out DL-83920194-OR` there is no context
    word to find. Measured before this arm: the model claimed those tokens and
    labelled them `USERNAME`, or missed them entirely.

    A literal `DL` joined to five or more digits is evidence in itself, so this
    arm is scored above `pattern_threshold` on its own. Two guards keep that
    honest:

    - **The prefix must begin a token.** `MDL-83920194` and `DLX-83920194` are
      part numbers, and without the lookbehind the first would start a match at
      its `D`.
    - **A state suffix must be a real jurisdiction.** It is what allows the
      span to grow past the digits, so an unrecognized pair does not get to.

    `dl` is registered as an anchor: a document containing no `dl` at all
    cannot yield a candidate, so one substring search replaces both passes.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_05",
            [PatternDef(_DL_WITH_STATE, 0.80), PatternDef(_DL_BARE, 0.70)],
            context_words=(
                "driver's license", "drivers license", "driver license",
                "driving license", "dl#", "dl #", "dl no", "dl number",
                "license number", "license no", "lic no", "lic#", "cdl",
                "operator license",
            ),
            context_boost=0.15,
            context_window=(56, 16),
            anchors=("dl",),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        state = match.groupdict().get("state")
        # None means the bare pattern matched, which carries no suffix to check.
        return state is None or state.upper() in _USPS_CODES
