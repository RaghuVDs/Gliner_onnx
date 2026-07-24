"""SDE_45: email address. Scans both the standard and de-obfuscated views."""
from __future__ import annotations

from ..base import DEOBF_VIEW, STD_VIEW, PatternDef, PatternRecognizer

_EMAIL = (
    r"(?<![A-Za-z0-9._%+\-])"
    r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9\-])"
)


class EmailRecognizer(PatternRecognizer):
    def __init__(self) -> None:
        super().__init__(
            "SDE_45",
            [PatternDef(_EMAIL, 0.95)],
            context_words=("email", "e-mail", "mail", "contact", "send", "write"),
            context_boost=0.05,
            views=(STD_VIEW, DEOBF_VIEW),
        )
