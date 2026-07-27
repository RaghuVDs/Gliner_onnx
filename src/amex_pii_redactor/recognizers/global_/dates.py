"""SDE_40: date of birth — a date only becomes DOB with birth context."""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer
from ..validators import birth_date_plausible

_I = re.IGNORECASE

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)"
)


class DateOfBirthRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_40",
            [
                # US m/d/y and d/m/y numeric
                PatternDef(
                    r"(?<![\d/\-.])"
                    r"(?:0?[1-9]|[12]\d|3[01])[/\-.](?:0?[1-9]|[12]\d|3[01])"
                    r"[/\-.](?:19|20)\d{2}"
                    r"(?![\d/\-])(?!\.\d)",
                    0.50,
                ),
                # ISO yyyy-mm-dd
                PatternDef(
                    r"(?<![\d/\-.])(?:19|20)\d{2}-(?:0?[1-9]|1[0-2])-"
                    r"(?:0?[1-9]|[12]\d|3[01])(?![\d/\-])(?!\.\d)",
                    0.50,
                ),
                # textual: March 4, 1985 / 4 March 1985
                PatternDef(
                    _MONTH + r"\s+\d{1,2},?\s+(?:19|20)\d{2}", 0.50, _I
                ),
                PatternDef(
                    r"\b\d{1,2}\s+" + _MONTH + r"\s+(?:19|20)\d{2}", 0.50, _I
                ),
            ],
            context_words=(
                "dob", "d.o.b", "date of birth", "birth date", "birthdate",
                "born", "birthday", "b-day",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 16),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        """A real calendar day, already lived through, inside a lifespan.

        Reads ``match.group()`` rather than capture groups so the four patterns
        above stay character-for-character what shipped: adding named groups to
        them would change the spans nothing else asked to change, and
        :func:`~..validators.parse_date_readings` can tell the three written
        forms apart on its own. See that function and
        :func:`~..validators.birth_date_plausible` for why the numeric form is
        accepted on *either* day/month reading and why the age cap is loose.
        """
        return birth_date_plausible(match.group())
