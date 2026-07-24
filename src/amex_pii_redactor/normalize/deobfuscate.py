"""De-obfuscation view: rewrites like ``john (at) gmail (dot) com``.

Consumed ONLY by recognizers that opt into the ``deobf`` view (email in v1).
A false rewrite is harmless unless it completes a full entity pattern, so the
rules favor recall; the email recognizer's own grammar provides precision.
"""
from __future__ import annotations

import re
from re import Pattern

from .normalizer import NormalizedText

_DEOBF_RULES: tuple[tuple[Pattern[str], str], ...] = (
    # "(at)" / "[at]" / "{at}" / " at " / "(@)" between word chars -> "@"
    (
        re.compile(r"(?<=\w)\s*[(\[{]\s*(?:at|@)\s*[)\]}]\s*(?=\w)", re.IGNORECASE),
        "@",
    ),
    (re.compile(r"(?<=\w) +at +(?=\w)", re.IGNORECASE), "@"),
    # "(dot)" / "[dot]" / " dot " between word chars -> "."
    (
        re.compile(r"(?<=\w)\s*[(\[{]\s*(?:dot|\.)\s*[)\]}]\s*(?=\w)", re.IGNORECASE),
        ".",
    ),
    (re.compile(r"(?<=\w) +dot +(?=\w)", re.IGNORECASE), "."),
)


def deobfuscate(norm: NormalizedText) -> NormalizedText:
    """Derive the de-obfuscated view from the standard normalized view."""
    return norm.derive(_DEOBF_RULES)
