"""SDE_10: precise geo-location coordinates."""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer
from ..validators import geo_coords_valid


class GeoCoordinatesRecognizer(PatternRecognizer):
    """Decimal lat/long pairs with at least 3 decimal places (precise)."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_10",
            [
                PatternDef(
                    r"(?<![\d.+\-])"
                    r"([+\-]?\d{1,2}\.\d{3,8})\s*,\s*([+\-]?\d{1,3}\.\d{3,8})"
                    r"(?!\.?\d)",
                    0.80,
                )
            ],
            context_words=("lat", "latitude", "longitude", "lng", "lon",
                           "coordinates", "coords", "gps", "geo", "location"),
            context_boost=0.20,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        return geo_coords_valid(float(match.group(1)), float(match.group(2)))
