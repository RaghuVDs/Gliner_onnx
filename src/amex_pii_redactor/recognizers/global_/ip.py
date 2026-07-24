"""SDE_57: IP address (v4 and v6)."""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer
from ..validators import ipv4_valid, ipv6_valid


class Ipv4Recognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_57",
            [PatternDef(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)", 0.70)],
            context_words=("ip", "ip address", "ipv4", "host", "server", "gateway",
                           "subnet", "connected from", "logged in from"),
            context_boost=0.30,
            negative_context_words=("version", "release", "build", "v", "ver"),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        return ipv4_valid(match.group())


class Ipv6Recognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_57",
            [
                PatternDef(
                    r"(?<![0-9A-Fa-f:.])"
                    r"(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}"
                    r"(?![0-9A-Fa-f:])(?!\.\d)",
                    0.80,
                )
            ],
            context_words=("ip", "ipv6", "address", "host", "server"),
            context_boost=0.20,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        s = match.group()
        # require at least one hex digit so bare "::"/":::" noise never fires
        return len(s) >= 3 and any(c != ":" for c in s) and ipv6_valid(s)
