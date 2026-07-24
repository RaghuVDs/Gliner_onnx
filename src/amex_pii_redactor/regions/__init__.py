"""Region-specific recognizer packages."""
from __future__ import annotations

from ..recognizers.base import Recognizer


def get_region_recognizers(region: str) -> list[Recognizer]:
    if region == "us":
        from . import us

        return us.build()
    raise ValueError(f"unknown region {region!r}")
