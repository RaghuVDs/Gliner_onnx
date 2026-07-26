"""Public result types: Finding and RedactionResult."""
from __future__ import annotations

import enum
from dataclasses import dataclass


class DetectionSource(str, enum.Enum):
    """How a finding was produced."""

    PATTERN = "pattern"
    PATTERN_CONTEXT = "pattern+context"
    ML = "ml"
    PROPAGATED = "propagated"
    """A value another detector identified elsewhere in the same document.

    Carries the score of the finding it came from, so the audit trail shows
    both that the value was recognized and that *this* occurrence was matched
    by identity rather than by shape."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One detected sensitive span.

    ``start``/``end`` are character offsets into the ORIGINAL input text,
    regardless of any normalization applied during detection.
    """

    sde_id: str
    mask: str
    start: int
    end: int
    score: float
    source: DetectionSource
    matched_text: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span [{self.start}, {self.end})")


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Outcome of ``Redactor.redact``."""

    redacted_text: str
    findings: tuple[Finding, ...]
    original_length: int
