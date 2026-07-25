"""Caps that turn a hostile document into an error instead of an outage.

Every one of these guards a construct where a small input produces an
unbounded amount of work: a multi-gigabyte file read into memory, a JSON
document nested ten thousand deep (which recurses a walker into a
``RecursionError`` at an arbitrary point, i.e. after some of the file has
already been written), or an XML entity that expands to gigabytes.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...errors import InputTooLargeError, UnsafeDocumentError


@dataclass(frozen=True, slots=True)
class Limits:
    """Resource caps applied to one document."""

    max_bytes: int = 512 * 1024 * 1024
    """Largest file we will read. Streaming adapters still read it a batch at
    a time; this bounds the *file*, not the resident set."""
    max_depth: int = 100
    """Deepest nesting a structured document may use."""
    max_expansion: int = 10
    """Largest output/input character ratio an entity expansion may reach."""

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_depth", "max_expansion"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")


def check_size(size: int, limits: Limits, *, origin: str) -> None:
    """Raise if a document exceeds the byte cap."""
    if size > limits.max_bytes:
        raise InputTooLargeError(
            f"{origin}: {size} bytes exceeds max_bytes={limits.max_bytes}; "
            f"raise RedactOptions.limits.max_bytes to process it"
        )


def check_depth(depth: int, limits: Limits, *, origin: str) -> None:
    """Raise if a structured document nests deeper than the cap."""
    if depth > limits.max_depth:
        raise UnsafeDocumentError(
            f"{origin}: nesting deeper than max_depth={limits.max_depth}; "
            f"refused before it can exhaust the interpreter stack"
        )
