"""Redacted-string construction: single-pass segment join, O(n)."""
from __future__ import annotations

from collections.abc import Sequence

from .result import Finding


def build_redacted(original: str, findings: Sequence[Finding], template: str) -> str:
    """Replace each finding's span with its rendered mask token.

    ``findings`` must be start-sorted and non-overlapping (the resolver's
    output contract). Never uses repeated ``str.replace``.
    """
    if not findings:
        return original
    parts: list[str] = []
    cursor = 0
    for f in findings:
        if f.start < cursor:
            raise ValueError("findings must be non-overlapping and start-sorted")
        parts.append(original[cursor:f.start])
        parts.append(template.format(mask=f.mask))
        cursor = f.end
    parts.append(original[cursor:])
    return "".join(parts)
