"""SDE_80: US street address (pattern arm; the ML model also covers this)."""
from __future__ import annotations

import re

from ...recognizers.base import PatternDef, PatternRecognizer

_I = re.IGNORECASE

_SUFFIX = (
    r"(?:street|st|avenue|ave|boulevard|blvd|drive|dr|lane|ln|road|rd|"
    r"court|ct|circle|cir|way|place|pl|terrace|ter|parkway|pkwy|"
    r"highway|hwy|square|sq|trail|trl|loop|plaza|crossing|xing)"
)

_UNIT = r"(?:\s*,?\s*(?:apt|apartment|unit|suite|ste|bldg|floor|fl|#)\.?\s*[A-Za-z0-9\-]{1,8})?"


class StreetAddressRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_80",
            [
                # "221 Baker Street", "1600 Pennsylvania Ave NW, Suite 4"
                # The leading lookbehind stops the house number from anchoring
                # on the tail of an adjacent identifier: without it, "SSN
                # 123-45-6789 and mailing 1600 Market St" starts an address at
                # "6789", which then overlaps the SSN and loses the P1 contest.
                PatternDef(
                    r"(?<![-\w])\d{1,6}\s+"
                    r"(?:[A-Za-z0-9'.\-]+\s+){0,4}?"
                    + _SUFFIX + r"\b\.?"
                    r"(?:\s+(?:N|S|E|W|NE|NW|SE|SW))?\b"
                    + _UNIT,
                    0.70,
                    _I,
                ),
                # "Phoenix, AZ 85001" city-state-zip tail
                #
                # The {0,29} bounds are a DoS fix, not style. Unbounded `+`
                # here is quadratic on a long run of letters and hyphens:
                # `\b` matches before every letter, so `A-A-A-...` gives one
                # start position per pair, and at each one the `+` consumes the
                # whole remaining run and backtracks it a character at a time
                # looking for the comma. Measured on `"A-" * n`:
                #
                #   len   4014   0.078s      len   4014   0.0015s
                #   len   8014   0.290s  ->  len   8014   0.0025s
                #   len  16014   1.146s      len  16014   0.0050s
                #   len  32014   5.369s      len  32014   0.0105s
                #
                # i.e. 4x per doubling becomes 2x. A 400 KB document of that
                # shape took over ten minutes and now takes milliseconds.
                # 30 characters is well past the longest US place-name token
                # ("Winchester-on-the-Severn" is 24), and the same bounded-
                # quantifier rule already governs SEP_RUN and the context-term
                # separator runs for exactly this reason.
                PatternDef(
                    r"\b[A-Z][A-Za-z.\-]{0,29}(?:\s[A-Z][A-Za-z.\-]{0,29}){0,2},\s*"
                    r"[A-Z]{2}\s+\d{5}(?:-\d{4})?\b",
                    0.75,
                ),
                # bare ZIP+4 or ZIP with postal context
                PatternDef(r"(?<![\d\-])\d{5}-\d{4}(?![\d\-])", 0.55),
            ],
            context_words=("address", "residence", "lives at", "living at",
                           "located at", "mailing", "ship to", "zip", "zip code"),
            context_boost=0.20,
        )
