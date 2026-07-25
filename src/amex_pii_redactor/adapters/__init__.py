"""File-format adapters: one traversal per file, two outputs.

Nothing here imports a third-party module at import time — `registry` answers
"is that extra installed?" with `importlib.util.find_spec`, and a format module
is imported only when a file of that format is actually handed over. See
`docs/formats.md` for the dispatch table and the per-format fidelity levels.
"""
from .base import Adapter, Fidelity, Source, TextUnit, UnitBatch, UnitOutcome
from .driver import FileRedactionResult, ZeroFindingsWarning, drive
from .options import RedactOptions, ReportOptions
from .redact import redact_path
from .report import FindingsReport
from .text import redact_text_file

__all__ = [
    "Adapter",
    "Fidelity",
    "FileRedactionResult",
    "FindingsReport",
    "RedactOptions",
    "ReportOptions",
    "Source",
    "TextUnit",
    "UnitBatch",
    "UnitOutcome",
    "ZeroFindingsWarning",
    "drive",
    "redact_path",
    "redact_text_file",
]
