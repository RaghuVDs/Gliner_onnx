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
                PatternDef(
                    r"\b[A-Z][A-Za-z.\-]+(?:\s[A-Z][A-Za-z.\-]+){0,2},\s*"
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
