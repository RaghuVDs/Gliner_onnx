"""Legacy Excel (BIFF `.xls`) — read, report, and convert out. Never in place.

**xlrd 2.x cannot write.** It dropped writing years ago and dropped `.xlsx`
support with it, so there is no round trip here to make: whatever this adapter
produces is a *different* file format from what it read. That is stated in the
API rather than papered over, because both ways of papering over it are worse
than an error. Writing an `.xls`-named file that is not an `.xls` gives an
operator a broken pipeline they discover downstream; writing nothing gives them
an empty file where a redacted workbook should be, which is a leak they may not
discover at all.

So:

* ``redact_file("book.xls")`` — analyze and report. Nothing is written,
  ``redacted_text`` and ``redacted_bytes`` are both ``None``.
* ``redact_file("book.xls", output_path=..., options=RedactOptions(
  convert_to="xlsx"))`` — the same scan, written out as a workbook.
* ``convert_to="csv"`` — the same, as a single table. A workbook with more
  than one sheet is refused rather than silently flattened: three tables
  stacked in one CSV is not the same document, and nothing downstream would
  say so.
* ``output_path=`` with no ``convert_to`` — :class:`ReadOnlyFormatError`.

Cell handling matches the xlsx adapter: only text cells become units, numbers,
dates, booleans and errors keep their types, and the header row plus the sheet
name supply `fieldctx`.
"""
from __future__ import annotations

import csv as _csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any

from ..errors import MalformedDocumentError, ReadOnlyFormatError
from .base import Fidelity, Source, TextUnit, UnitBatch, UnitOutcome, UnitStream
from .base import batched as _batched
from .extras import require
from .fieldctx import blob

if TYPE_CHECKING:
    from .options import RedactOptions

#: xlrd cell type codes. Only TEXT is scannable; the rest keep their types.
XL_CELL_EMPTY = 0
XL_CELL_TEXT = 1
XL_CELL_NUMBER = 2
XL_CELL_DATE = 3
XL_CELL_BOOLEAN = 4
XL_CELL_ERROR = 5
XL_CELL_BLANK = 6

#: Formats this adapter knows how to write the scanned data out as.
CONVERSIONS = ("xlsx", "csv")

#: Where a redaction goes back: sheet index, row, column, uid.
Slot = tuple[int, int, int, int]


@dataclass
class XlsAdapter:
    """Read-only BIFF workbooks. One unit per non-empty text cell."""

    source: Source
    out: IO[Any]
    options: RedactOptions
    name: str = field(init=False, default="xls")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        xlrd = require("xlrd", extra="xls", fmt="xls")
        target = self._target()
        book = self._open(xlrd)
        try:
            sheets = [book.sheet_by_index(i) for i in range(book.nsheets)]
            if target == "csv" and len(sheets) > 1:
                raise ReadOnlyFormatError(
                    f"{self.source.origin}: convert_to='csv' cannot represent a "
                    f"{len(sheets)}-sheet workbook — stacking three tables into "
                    f"one CSV is not the same document, and nothing downstream "
                    f"would say so. Use convert_to='xlsx'."
                )
            collected, slots, grid = _collect(sheets)
            results: dict[int, UnitOutcome] = {}
            opts = self.options
            for batch in _batched(
                collected, max_units=opts.batch_units, max_chars=opts.batch_chars
            ):
                for outcome in (yield UnitBatch(tuple(batch))):
                    results[outcome.uid] = outcome
            _apply(grid, slots, results)
            if target == "xlsx":
                _write_xlsx(sheets, grid, self.out, book.datemode)
            elif target == "csv":
                _write_csv(grid[0], self.out, book.datemode, xlrd)
        finally:
            book.release_resources()

    def _target(self) -> str | None:
        target = self.options.convert_to
        if target is None or target in CONVERSIONS:
            return target
        raise ReadOnlyFormatError(
            f"{self.source.origin}: cannot write xls data as {target!r}; "
            f"convert_to must be one of {', '.join(CONVERSIONS)} "
            f"(or None to analyze and report only)"
        )

    def _open(self, xlrd: Any) -> Any:
        with self.source.open_binary() as raw:
            data = raw.read()
        try:
            # on_demand=False: the sheets are walked immediately anyway, and
            # the lazy path keeps a file handle this adapter does not own.
            return xlrd.open_workbook(file_contents=data, formatting_info=False)
        except Exception as exc:  # xlrd raises XLRDError, but also struct/IO
            raise MalformedDocumentError(
                f"{self.source.origin}: xlrd cannot read this workbook: "
                f"{type(exc).__name__}: {exc}"
            ) from exc


# ----------------------------------------------------------------- reading


def _collect(
    sheets: Sequence[Any],
) -> tuple[list[TextUnit], list[Slot], list[list[list[Any]]]]:
    """Units, their write-back slots, and a mutable copy of every cell.

    The grid is `(ctype, value)` pairs rather than bare values: the conversion
    writers need the type to keep a date a date, and reconstructing it from the
    Python value afterwards would turn every date into a float.
    """
    units: list[TextUnit] = []
    slots: list[Slot] = []
    grid: list[list[list[Any]]] = []
    uid = 0
    group = 0
    for index, sheet in enumerate(sheets):
        rows: list[list[Any]] = []
        header: list[str] = []
        for row_number in range(sheet.nrows):
            group += 1
            cells = [
                [sheet.cell_type(row_number, c), sheet.cell_value(row_number, c)]
                for c in range(sheet.ncols)
            ]
            rows.append(cells)
            if row_number == 0:
                header = [
                    value.strip() if ctype == XL_CELL_TEXT else ""
                    for ctype, value in cells
                ]
            for column, (ctype, value) in enumerate(cells):
                if ctype != XL_CELL_TEXT or not value:
                    continue
                name = header[column] if row_number > 0 and column < len(header) else ""
                units.append(
                    TextUnit(
                        uid=uid,
                        text=value,
                        address=(
                            f"sheet {sheet.name}, row {row_number + 1}, column "
                            f"{name or column + 1}"
                        ),
                        context=blob(sheet.name, name),
                        column=f"{sheet.name}!{name or f'column {column + 1}'}",
                        group=group,
                    )
                )
                slots.append((index, row_number, column, uid))
                uid += 1
        grid.append(rows)
    return units, slots, grid


def _apply(
    grid: Sequence[Sequence[Sequence[Any]]],
    slots: Sequence[Slot],
    outcomes: Mapping[int, UnitOutcome],
) -> None:
    """Write each redaction into the cell that produced it, by coordinate."""
    for sheet, row, column, uid in slots:
        outcome = outcomes.get(uid)
        if outcome is None or not outcome.changed:
            continue
        grid[sheet][row][column][1] = outcome.text


# ----------------------------------------------------------------- writing


def _write_xlsx(
    sheets: Sequence[Any],
    grid: Sequence[Sequence[Sequence[Sequence[Any]]]],
    out: IO[bytes],
    datemode: int,
) -> None:
    """Emit the scanned data as a real workbook.

    Needs the `xlsx` extra as well as `xls`: converting means writing a format
    this one cannot, and the writer for it lives there.
    """
    openpyxl = require("openpyxl", extra="xlsx", fmt="xls conversion to xlsx")
    import xlrd

    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for sheet, rows in zip(sheets, grid):
        # Excel caps a sheet title at 31 characters and openpyxl enforces it.
        target = workbook.create_sheet(sheet.name[:31] or "Sheet")
        for cells in rows:
            target.append(
                [_native(ctype, value, datemode, xlrd) for ctype, value in cells]
            )
        for cells, row in zip(rows, target.iter_rows()):
            for (ctype, _value), cell in zip(cells, row):
                if ctype == XL_CELL_DATE:
                    cell.number_format = "yyyy-mm-dd hh:mm:ss"
    workbook.save(out)


def _write_csv(
    rows: Sequence[Sequence[Sequence[Any]]],
    out: IO[str],
    datemode: int,
    xlrd: Any,
) -> None:
    """Emit one sheet as a CSV, rendering each cell type as its own text."""
    writer = _csv.writer(out, lineterminator="\n")
    for cells in rows:
        writer.writerow(_render(ctype, value, datemode, xlrd) for ctype, value in cells)


def _native(ctype: int, value: Any, datemode: int, xlrd: Any) -> Any:
    """One cell as the Python object its BIFF type means.

    BIFF stores every scalar as a double, so a boolean arrives as ``1`` and an
    integer as ``1000.0``. Writing those through unconverted turns a TRUE
    column into a column of ones and a count column into a column of decimals
    — a type change dressed up as a copy.
    """
    if ctype == XL_CELL_DATE:
        return xlrd.xldate_as_datetime(value, datemode)
    if ctype == XL_CELL_BOOLEAN:
        return bool(value)
    if ctype == XL_CELL_ERROR:
        return f"#ERR{value}"
    if ctype in (XL_CELL_EMPTY, XL_CELL_BLANK):
        return None
    if ctype == XL_CELL_NUMBER:
        return int(value) if float(value).is_integer() else value
    return value


def _render(ctype: int, value: Any, datemode: int, xlrd: Any) -> str:
    """The same cell as CSV text."""
    native = _native(ctype, value, datemode, xlrd)
    if native is None:
        return ""
    if ctype == XL_CELL_DATE:
        return native.isoformat(sep=" ")
    if ctype == XL_CELL_BOOLEAN:
        return "TRUE" if native else "FALSE"
    return str(native)
