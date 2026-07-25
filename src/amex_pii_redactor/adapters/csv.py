"""CSV and TSV — the format ambient context was built for.

A header row names every value below it, and nothing else in the pipeline can
see that: the header sits one line above row 1 and megabytes above row 500,000,
so a distance-based context window redacts the top of the file and leaves the
bottom in the clear. This adapter attaches each column's name to each of its
cells as ambient context, and the 500-row regression in the tests is exactly
that failure.

Streaming. `csv.reader` is an iterator, rows are batched, and each batch is
written before the next is read, so file size is not a memory question.

Fidelity is **semantic**: same dialect, same row count, same column count, same
values. Quoting is normalized — the `csv` module quotes what it must, so a
field that arrived needlessly quoted comes back bare. Byte-exactness would mean
re-implementing the parser to track raw spans, and a CSV's meaning is its
records, not its quoting.
"""
from __future__ import annotations

import csv as _csv
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

from ..errors import MalformedDocumentError
from .base import Fidelity, Source, TextUnit, UnitBatch, UnitOutcome, UnitStream
from .fieldctx import blob
from .io.newline import dominant_newline

if TYPE_CHECKING:
    from .options import RedactOptions

#: Bytes of the head handed to `csv.Sniffer`. Enough rows to see the delimiter
#: repeat; small enough that sniffing a huge file is not a second parse.
SNIFF_CHARS = 8192

#: Delimiters the sniffer may choose between. Left to itself it will happily
#: pick a letter that happens to recur, and then every row is one column.
SNIFF_DELIMITERS = ",;\t|"


@dataclass
class CsvAdapter:
    """Row-streaming CSV. One group per row, one unit per non-empty cell."""

    source: Source
    out: TextIO
    options: RedactOptions
    name: str = field(init=False, default="csv")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)
    default_delimiter: str = field(init=False, default=",")
    sniff: bool = field(init=False, default=True)

    def units(self) -> UnitStream:
        dialect = self._dialect()
        header: list[str] = []
        uid = 0
        row_number = 0

        with self.source.open_text(errors=self.options.errors) as fh:
            reader = _csv.reader(fh, dialect=dialect)
            writer = _csv.writer(self.out, dialect=dialect)
            pending_rows: list[list[str]] = []
            pending_units: list[TextUnit] = []
            chars = 0
            opts = self.options

            try:
                for row in reader:
                    row_number += 1
                    if row_number == 1 and self._has_header(row):
                        header = list(row)
                    pending_rows.append(row)
                    for column, value in enumerate(row):
                        if not value:
                            continue
                        # The header row is scanned like any other. Header
                        # detection is a guess, and the safe direction of a
                        # wrong one is "redact a header" rather than "write
                        # row 1 through untouched"; a header names nothing
                        # above it, so it gets no ambient context of its own.
                        name = (
                            header[column]
                            if row_number > 1 and column < len(header)
                            else ""
                        )
                        pending_units.append(
                            TextUnit(
                                uid=uid,
                                text=value,
                                address=(
                                    f"row {row_number}, column "
                                    f"{name or column + 1}"
                                ),
                                context=blob(name),
                                column=name or f"column {column + 1}",
                                group=row_number,
                            )
                        )
                        chars += len(value)
                        uid += 1
                    if len(pending_units) >= opts.batch_units or chars >= opts.batch_chars:
                        # Cut on a row boundary, never inside one: a record's
                        # cells must stay together to act as each other's
                        # context. See adapters/driver.py.
                        yield from self._flush(pending_rows, pending_units, writer)
                        pending_rows, pending_units, chars = [], [], 0
            except _csv.Error as exc:
                raise MalformedDocumentError(
                    f"{self.source.origin}: malformed CSV at row {row_number}: {exc}"
                ) from exc

            if pending_rows:
                yield from self._flush(pending_rows, pending_units, writer)

    def _flush(
        self,
        rows: list[list[str]],
        units: list[TextUnit],
        writer: Any,
    ) -> UnitStream:
        """Scan one batch of rows, then write them; never both at once."""
        outcomes: Sequence[UnitOutcome] = yield UnitBatch(tuple(units))
        redacted = {o.uid: o.text for o in outcomes}
        cursor = 0
        for row in rows:
            out_row = list(row)
            for column, value in enumerate(row):
                if not value:
                    continue
                out_row[column] = redacted.get(units[cursor].uid, value)
                cursor += 1
            writer.writerow(out_row)

    # ------------------------------------------------------------- dialect

    def _dialect(self) -> type[_csv.Dialect]:
        """The dialect to read *and* write with.

        Read and write share it deliberately: a semantic-fidelity claim means
        a file that arrived semicolon-delimited leaves semicolon-delimited.
        """
        sample = self._sample()
        sep = self.options.csv_delimiter or self.default_delimiter
        if self.options.csv_delimiter is None and self.sniff and sample:
            try:
                sep = _csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS).delimiter
            except _csv.Error:
                pass  # a one-column file has no delimiter to find; the default is fine
        # The file's own line ending, not the csv module's `\r\n` default: a
        # semantic claim does not extend to rewriting every line of an LF file.
        eol = dominant_newline(sample, default="\r\n")
        quote = self.options.csv_quotechar

        class Detected(_csv.Dialect):
            _name = "amex-detected"
            delimiter = sep
            quotechar = quote
            doublequote = True
            skipinitialspace = False
            lineterminator = eol
            quoting = _csv.QUOTE_MINIMAL

        return Detected

    def _sample(self) -> str:
        """A decoded prefix for sniffing, cut at the last complete line.

        A truncated final line makes the sniffer see a column count that no
        real row has, which is how it decides a file is single-column.
        """
        try:
            text = self.source.head.decode(self.source.encoding, "ignore")
        except LookupError:  # pragma: no cover - probe validated the name
            return ""
        text = text[:SNIFF_CHARS]
        cut = text.rfind("\n")
        return text[: cut + 1] if cut > 0 else text

    def _has_header(self, first_row: Sequence[str]) -> bool:
        """Whether row 1 names the columns below it.

        Getting this wrong costs the header's context for every value in the
        file — a silent under-redaction — so an explicit answer wins, and the
        fallback is `csv.Sniffer` on the head rather than a guess from row 1
        alone.
        """
        if self.options.csv_has_header is not None:
            return self.options.csv_has_header
        sample = self._sample()
        if not sample:
            return False
        try:
            return _csv.Sniffer().has_header(sample)
        except _csv.Error:
            # Sniffer raises on a single-row sample. One row that is all
            # non-empty text is far more likely a header than a lone record.
            return all(v and not v.replace(".", "", 1).isdigit() for v in first_row)


@dataclass
class TsvAdapter(CsvAdapter):
    """Tab-separated. The delimiter is in the format's name — never sniffed."""

    name: str = field(init=False, default="tsv")
    default_delimiter: str = field(init=False, default="\t")
    sniff: bool = field(init=False, default=False)
