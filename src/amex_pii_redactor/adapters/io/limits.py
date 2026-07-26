"""Caps that turn a hostile document into an error instead of an outage.

Every one of these guards a construct where a small input produces an
unbounded amount of work: a multi-gigabyte file read into memory, a JSON
document nested ten thousand deep (which recurses a walker into a
``RecursionError`` at an arbitrary point, i.e. after some of the file has
already been written), or an XML entity that expands to gigabytes.
"""
from __future__ import annotations

from collections.abc import Sequence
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
    max_archive_expansion: int = 200
    """Largest uncompressed/compressed ratio a container archive may reach.

    Much higher than ``max_expansion`` because it guards a different thing. An
    xlsx is a zip full of XML, and XML deflates 20-50x as a matter of course,
    so the entity-expansion cap of 10 would refuse ordinary spreadsheets. A
    zip bomb is three orders of magnitude past this, not one.
    """

    def __post_init__(self) -> None:
        for name in (
            "max_bytes", "max_depth", "max_expansion", "max_archive_expansion"
        ):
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


def check_archive(entries: Sequence[tuple[str, int, int]], limits: Limits, *, origin: str) -> None:
    """Raise before a container archive is expanded, not while it is.

    ``entries`` is ``(name, compressed, uncompressed)`` read from the archive's
    *directory*, which is the whole point: the sizes are known without
    decompressing a byte, so a 42 KB zip that claims 4.5 PB is refused for
    free. Both bounds are needed — a bomb with a modest ratio still exhausts
    memory if it is large enough, and a small file with an absurd ratio is
    still a bomb.
    """
    total = sum(size for _name, _packed, size in entries)
    packed = sum(packed for _name, packed, _size in entries)
    if total > limits.max_bytes:
        raise UnsafeDocumentError(
            f"{origin}: archive expands to {total} bytes, over "
            f"max_bytes={limits.max_bytes}; refused without decompressing it"
        )
    ratio = total / packed if packed else 0
    if ratio > limits.max_archive_expansion:
        raise UnsafeDocumentError(
            f"{origin}: archive expands {ratio:.0f}x ({packed} -> {total} bytes), "
            f"over max_archive_expansion={limits.max_archive_expansion}; "
            f"refused without decompressing it"
        )
