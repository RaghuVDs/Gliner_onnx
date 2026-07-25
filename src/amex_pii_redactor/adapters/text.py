"""Plain text (.txt, .text, .log, .md) — byte-exact except for the redactions.

The whole document is one unit. That is not laziness: unlike a CSV cell, a
sentence in prose gets its meaning from the sentences around it, and splitting
free text into chunks would cut context windows and ML windows at arbitrary
points. Prose is also the one format where every finding has a real
document-absolute offset, so ``origin=0`` and the result carries them.

Fidelity is byte-exact: every character the engine did not claim is written
back unchanged, including the file's own line endings unless the caller asked
for a newline policy.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..result import RedactionResult
from .base import Fidelity, MaterializedAdapter, TextUnit, UnitOutcome

if TYPE_CHECKING:
    from ..engine import Redactor


@dataclass
class TextAdapter(MaterializedAdapter):
    """One document, one unit, no structure to supply context."""

    name: str = field(init=False, default="text")
    fidelity: Fidelity = field(init=False, default=Fidelity.BYTE_EXACT)

    def __post_init__(self) -> None:
        self.document_length = 0

    def collect(self) -> Sequence[TextUnit]:
        text = self.source.read_text(errors=self.options.errors)
        self.document_length = len(text)
        if not text:
            return ()
        return (TextUnit(uid=0, text=text, address=self.source.origin, origin=0),)

    def emit(self, outcomes: Mapping[int, UnitOutcome]) -> None:
        outcome = outcomes.get(0)
        self.out.write(outcome.text if outcome is not None else "")


def redact_text_file(
    redactor: Redactor,
    path: str | Path,
    *,
    output_path: str | Path | None = None,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> RedactionResult:
    """Redact a plain-text file; optionally write the redacted text out.

    The v1 entry point, kept because its contract is narrower than
    :func:`adapters.redact.redact_path`'s: the caller states the encoding and
    the error policy outright, so nothing is detected and nothing is refused.
    :meth:`Redactor.redact_file` routes here whenever a caller passes those
    arguments explicitly.

    The input file is never modified. Finding offsets index the decoded text
    exactly as read.
    """
    text = Path(path).read_text(encoding=encoding, errors=errors)
    result = redactor.redact(text)
    if output_path is not None:
        Path(output_path).write_text(
            result.redacted_text, encoding=encoding, errors=errors
        )
    return result
