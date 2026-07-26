"""Excel workbooks — string cells only, header row plus sheet name as context.

A spreadsheet is a CSV with three things a CSV does not have, and each one is a
way to get this wrong:

* **Cells have types.** A cell holding the integer 1000 is not a cell holding
  `"1000"`, and rewriting one into the other changes what every formula, pivot
  and downstream import sees. Only string cells become units; numbers, dates,
  booleans and errors are left exactly as they were found.
* **Cells can hold formulas.** `=CONCATENATE(A1," ",B1)` is a *string* to
  anything that reads `cell.value` naively, and splicing a mask into it
  produces a workbook Excel refuses to open. Formula cells are skipped, and
  they are skipped by data type rather than by "starts with =", which is a
  value a user can legitimately type into a text cell.
* **The file is a zip.** So it gets the archive-expansion cap before openpyxl
  is allowed near it.

Fidelity is **semantic**: same sheets in the same order, same dimensions, same
non-string values, same number formats. openpyxl is what reproduces the
workbook, and what it does not carry over — charts, images, pivot caches — it
does not carry over here either. That is worth stating because the alternative
was worse: openpyxl's streaming (`read_only`) workbook cannot be written back
at all, and its `write_only` workbook cannot carry a cell's number format, so
a date column would come back as five-digit serial numbers.

Not streaming, therefore. The workbook is resident, and `limits.max_bytes`
plus the expansion cap are what bound it.
"""
from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any

from ..errors import MalformedDocumentError
from .base import Fidelity, Source, TextUnit, UnitBatch, UnitOutcome, UnitStream
from .base import batched as _batched
from .extras import require
from .fieldctx import blob
from .io.limits import check_archive

if TYPE_CHECKING:
    from .options import RedactOptions

#: Cell data types openpyxl reports. Only `s` (string) is ours: `n` is numeric,
#: `d` a date, `b` a boolean, `e` an error, and `f` a formula.
STRING_TYPE = "s"
FORMULA_TYPE = "f"

#: Where a redaction goes back: sheet title, row, column, uid.
Slot = tuple[str, int, int, int]


@dataclass
class XlsxAdapter:
    """One unit per non-empty string cell; one group per row."""

    source: Source
    out: IO[bytes]
    options: RedactOptions
    name: str = field(init=False, default="xlsx")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        openpyxl = require("openpyxl", extra="xlsx", fmt="xlsx")
        workbook = self._open(openpyxl)
        try:
            collected, slots = self._collect(workbook)
            results: dict[int, UnitOutcome] = {}
            opts = self.options
            for batch in _batched(
                collected, max_units=opts.batch_units, max_chars=opts.batch_chars
            ):
                for outcome in (yield UnitBatch(tuple(batch))):
                    results[outcome.uid] = outcome
            self._apply(workbook, slots, results)
            workbook.save(self.out)
        finally:
            workbook.close()

    # ----------------------------------------------------------------- read

    def _open(self, openpyxl: Any) -> Any:
        """Cap the archive, then load. In that order, always."""
        with self.source.open_binary() as raw:
            try:
                with zipfile.ZipFile(raw) as archive:
                    check_archive(
                        [
                            (i.filename, i.compress_size, i.file_size)
                            for i in archive.infolist()
                        ],
                        self.options.limits,
                        origin=self.source.origin,
                    )
            except zipfile.BadZipFile as exc:
                raise MalformedDocumentError(
                    f"{self.source.origin}: not a readable xlsx container: {exc}"
                ) from exc
            raw.seek(0)
            try:
                # data_only=False keeps formulas as formulas rather than
                # replacing them with Excel's last cached result, which is
                # what "preserve the workbook" has to mean. keep_vba keeps an
                # .xlsm a macro workbook instead of quietly demoting it.
                return openpyxl.load_workbook(
                    raw,
                    data_only=False,
                    keep_vba=self._is_macro_enabled(),
                    rich_text=False,
                )
            except zipfile.BadZipFile as exc:
                raise MalformedDocumentError(
                    f"{self.source.origin}: not a readable xlsx container: {exc}"
                ) from exc
            except Exception as exc:  # openpyxl raises a wide family here
                raise MalformedDocumentError(
                    f"{self.source.origin}: openpyxl cannot read this workbook: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    def _is_macro_enabled(self) -> bool:
        return str(self.source.origin).lower().endswith(".xlsm")

    def _collect(self, workbook: Any) -> tuple[list[TextUnit], list[Slot]]:
        units: list[TextUnit] = []
        slots: list[Slot] = []
        uid = 0
        group = 0
        for sheet in workbook.worksheets:
            header: list[str] = []
            for row_number, row in enumerate(sheet.iter_rows(), start=1):
                group += 1
                if row_number == 1:
                    header = [_header_name(cell) for cell in row]
                for index, cell in enumerate(row):
                    if not _is_scannable(cell):
                        continue
                    name = header[index] if row_number > 1 and index < len(header) else ""
                    units.append(
                        TextUnit(
                            uid=uid,
                            text=cell.value,
                            address=(
                                f"sheet {sheet.title}, row {row_number}, column "
                                f"{name or cell.column_letter}"
                            ),
                            # The sheet name is a field name too: a tab called
                            # "Routing Numbers" says what its columns hold when
                            # the header row says "value".
                            context=blob(sheet.title, name),
                            column=(
                                f"{sheet.title}!{name or cell.column_letter}"
                            ),
                            group=group,
                        )
                    )
                    slots.append((sheet.title, cell.row, cell.column, uid))
                    uid += 1
        return units, slots

    # ---------------------------------------------------------------- write

    def _apply(
        self,
        workbook: Any,
        slots: Sequence[Slot],
        outcomes: Mapping[int, UnitOutcome],
    ) -> None:
        """Write each redaction back by coordinate, never by searching.

        Addressing the cell that produced the unit is what keeps a redaction
        from landing on a different cell that happens to hold the same text.
        """
        for title, row, column, uid in slots:
            outcome = outcomes.get(uid)
            if outcome is None or not outcome.changed:
                continue
            workbook[title].cell(row=row, column=column).value = outcome.text


def _is_scannable(cell: Any) -> bool:
    """Whether this cell's value is text we may rewrite.

    Two separate refusals. A formula cell's `.value` is its formula source, so
    splicing a mask into it writes `=CONCATENATE(<SSN>,...)` and Excel then
    refuses to open the file. And a non-string cell is not ours to retype:
    turning the number 1000 into the string "1000" changes every formula that
    reads it.
    """
    if cell.data_type == FORMULA_TYPE:
        return False
    if cell.data_type != STRING_TYPE:
        return False
    return isinstance(cell.value, str) and bool(cell.value)


def _header_name(cell: Any) -> str:
    """Row 1's name for a column, or "" when it does not name anything."""
    value = cell.value
    return value.strip() if isinstance(value, str) else ""
