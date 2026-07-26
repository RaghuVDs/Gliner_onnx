"""Parquet — streamed by row group, schema and row order untouched.

The column handling lives in :mod:`adapters.arrow` and is shared with ORC. What
is specific to Parquet is the file itself:

* **Streaming is by row group, because that is what Parquet offers.** A row
  group is the smallest unit the format lets anyone read, so it is also the
  smallest resident set available: a 1M-row file written in 100k-row groups
  holds 100k rows, not a million. Asking `iter_batches` for 100 rows does not
  change that — pyarrow still decodes the whole group. Within a group the scan
  is sub-batched from ``batch_units``, so the *materialized Python values* —
  the part this library controls — stay bounded by that knob as everywhere
  else. One input row group becomes one output row group, so a file that
  arrives in sensible groups leaves in the same ones.
* **The compression codec is carried over.** A file written with zstd comes
  back zstd. Snappy-by-default would quietly change a file's size and read
  cost in a run that was only supposed to redact it.
* **The expansion cap runs before any decompression.** Parquet's footer
  declares each row group's compressed and uncompressed size, so the same
  check the xlsx adapter runs against a zip directory runs here against the
  footer — no bytes decoded to find out.

Fidelity is **semantic**: same schema, same field types, same row order, same
values but for the redactions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any

from ..errors import MalformedDocumentError
from . import arrow
from .base import (
    Fidelity,
    Source,
    UnitBatch,
    UnitOutcome,
    UnitStream,
    reading,
)
from .base import batched as _batched
from .extras import require
from .io.limits import check_archive

if TYPE_CHECKING:
    from .options import RedactOptions

@dataclass
class ParquetAdapter:
    """Row-batch-streaming Parquet. One unit per non-empty text value."""

    source: Source
    out: IO[bytes]
    options: RedactOptions
    name: str = field(init=False, default="parquet")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        pa = require("pyarrow", extra="arrow", fmt="parquet")
        pq = require("pyarrow.parquet", extra="arrow", fmt="parquet")
        handle = self.source.open_binary()
        try:
            reader = self._open(pq, handle)
            schema = reader.schema_arrow
            columns = arrow.string_columns(schema, pa)
            rows = arrow.rows_per_batch(self.options.batch_units, len(columns))
            writer = pq.ParquetWriter(
                self.out, schema, compression=_compression(reader)
            )
            try:
                first = 0
                uid = 0
                opts = self.options
                for group in range(reader.metadata.num_row_groups):
                    # A row group is the smallest thing Parquet lets anyone
                    # read, so it is also the smallest resident set available:
                    # a 1M-row file written in 100k-row groups holds 100k rows,
                    # not a million. Within it the scan is sub-batched so the
                    # materialized Python values stay bounded by batch_units.
                    with reading(
                        self.source.origin, f"reading row group {group}"
                    ):
                        table = reader.read_row_group(group)
                    rebuilt = []
                    for part in table.to_batches(max_chunksize=rows):
                        plan = arrow.plan_batch(
                            part, pa=pa, columns=columns, first_row=first, uid=uid
                        )
                        uid = plan.next_uid
                        first += part.num_rows
                        results: dict[int, UnitOutcome] = {}
                        for scan in _batched(
                            plan.units,
                            max_units=opts.batch_units,
                            max_chars=opts.batch_chars,
                        ):
                            for outcome in (yield UnitBatch(tuple(scan))):
                                results[outcome.uid] = outcome
                        arrow.apply_outcomes(plan, results)
                        rebuilt.append(arrow.rebuild(part, plan, pa))
                    if rebuilt:
                        # One input row group, one output row group: a file
                        # that arrives in sensible groups leaves in the same
                        # ones rather than in thousands of tiny ones.
                        written = pa.Table.from_batches(rebuilt, schema=schema)
                        writer.write_table(written, row_group_size=written.num_rows)
            finally:
                writer.close()
        finally:
            handle.close()

    def _open(self, pq: Any, handle: IO[bytes]) -> Any:
        try:
            reader = pq.ParquetFile(handle)
        except Exception as exc:  # pyarrow raises ArrowInvalid, OSError, ...
            raise MalformedDocumentError(
                f"{self.source.origin}: pyarrow cannot read this Parquet file: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        check_archive(
            _row_group_sizes(reader),
            self.options.limits,
            origin=self.source.origin,
        )
        return reader


def _row_group_sizes(reader: Any) -> list[tuple[str, int, int]]:
    """``(name, compressed, uncompressed)`` per row group, from the footer.

    Parquet declares both sizes in its metadata, so a file that expands a
    thousandfold is refused for the price of reading the footer.
    """
    metadata = reader.metadata
    if metadata is None:  # pragma: no cover - a valid file always has one
        return []
    sizes: list[tuple[str, int, int]] = []
    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        packed = sum(
            group.column(c).total_compressed_size for c in range(group.num_columns)
        )
        sizes.append((f"row group {i}", packed, group.total_byte_size))
    return sizes


def _compression(reader: Any) -> str:
    """The codec the input used, so the output does not silently change it."""
    metadata = reader.metadata
    if metadata is None or metadata.num_row_groups == 0:
        return "snappy"
    group = metadata.row_group(0)
    if group.num_columns == 0:
        return "snappy"
    codec = str(group.column(0).compression).lower()
    return "none" if codec in ("uncompressed", "none") else codec
