"""Plain-text (.txt) adapter — the v1 file-format seam.

Future formats (csv, json, docx, ...) get their own module here exposing the
same shape: read -> Redactor.redact -> optionally write.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..result import RedactionResult

if TYPE_CHECKING:
    from ..engine import Redactor


def redact_text_file(
    redactor: Redactor,
    path: str | Path,
    *,
    output_path: str | Path | None = None,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> RedactionResult:
    """Redact a plain-text file; optionally write the redacted text out.

    The input file is never modified. Finding offsets index the decoded
    text exactly as read (``encoding``/``errors`` are the caller's contract
    for what that text is).
    """
    text = Path(path).read_text(encoding=encoding, errors=errors)
    result = redactor.redact(text)
    if output_path is not None:
        Path(output_path).write_text(
            result.redacted_text, encoding=encoding, errors=errors
        )
    return result
