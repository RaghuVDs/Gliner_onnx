"""SDE_45: email address. Scans the standard, dictation and de-obfuscated views.

The dictation view is read directly as well as through the de-obfuscated one:
``e-l-e-a-n-o-r@example.com`` is spelled out but not obfuscated, so no
de-obfuscation rule fires on it and that view is never built.
"""
from __future__ import annotations

from ..base import DEOBF_VIEW, DICTATION_VIEW, STD_VIEW, PatternDef, PatternRecognizer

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
            views=(STD_VIEW, DICTATION_VIEW, DEOBF_VIEW),
        )
