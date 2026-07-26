"""ORC — the same shape as Parquet, one stripe at a time.

Column handling is shared with Parquet (:mod:`adapters.arrow`): only
string-bearing columns are materialized, the schema path is the field context,
and the schema comes back unchanged. Two things differ, and both are about the
container rather than the data.

* **The streaming unit is the stripe.** `pyarrow.orc` has no `iter_batches`;
  `read_stripe` is the granularity the format offers, and it is the same
  granularity the writer produced, so a file written in reasonable stripes is
  read in reasonable pieces.
* **The expansion cap is applied as it decodes, not before.** An ORC footer
  declares the compressed content length but not the uncompressed total, so
  there is no equivalent of Parquet's footer check. Instead the decoded size
  is accumulated per stripe and checked against ``limits.max_bytes``, which
  still refuses a bomb — one stripe later than Parquet does, and one stripe is
  bounded by whatever wrote the file.

Fidelity is **semantic**: same schema, same field types, same row order, same
values but for the redactions. Stripe boundaries are the writer's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any

from ..errors import MalformedDocumentError, UnsafeDocumentError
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

if TYPE_CHECKING:
    from .options import RedactOptions


@dataclass
class OrcAdapter:
    """Stripe-streaming ORC. One unit per non-empty text value."""

    source: Source
    out: IO[bytes]
    options: RedactOptions
    name: str = field(init=False, default="orc")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        pa = require("pyarrow", extra="arrow", fmt="orc")
        orc = require("pyarrow.orc", extra="arrow", fmt="orc")
        handle = self.source.open_binary()
        try:
            reader = self._open(orc, handle)
            schema = reader.schema
            columns = arrow.string_columns(schema, pa)
            rows = arrow.rows_per_batch(self.options.batch_units, len(columns))
            writer = orc.ORCWriter(self.out, compression=_compression(reader))
            wrote = False
            try:
                first = 0
                uid = 0
                decoded = 0
                for index in range(reader.nstripes):
                    with reading(
                        self.source.origin, f"reading stripe {index}"
                    ):
                        stripe = reader.read_stripe(index)
                    decoded += stripe.nbytes
                    if decoded > self.options.limits.max_bytes:
                        raise UnsafeDocumentError(
                            f"{self.source.origin}: stripes decode to more than "
                            f"max_bytes={self.options.limits.max_bytes} "
                            f"({decoded} bytes after {index + 1} stripes); "
                            f"an ORC footer does not declare its uncompressed "
                            f"size, so the bound is applied as it decodes"
                        )
                    # pyarrow has returned a Table here and now returns a
                    # RecordBatch; accept either rather than pinning a version.
                    parts = (
                        stripe.to_batches(max_chunksize=rows)
                        if hasattr(stripe, "to_batches")
                        else [stripe]
                    )
                    rebuilt = []
                    opts = self.options
                    for part in parts:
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
                        writer.write(pa.Table.from_batches(rebuilt, schema=schema))
                        wrote = True
                if not wrote:
                    # An ORCWriter that is never written to closes into a stub
                    # too short to reopen. A file with no rows still has a
                    # schema, and losing it would turn "empty" into "corrupt".
                    writer.write(schema.empty_table())
            finally:
                writer.close()
        finally:
            handle.close()

    def _open(self, orc: Any, handle: IO[bytes]) -> Any:
        try:
            return orc.ORCFile(handle)
        except Exception as exc:  # pyarrow raises ArrowInvalid, OSError, ...
            raise MalformedDocumentError(
                f"{self.source.origin}: pyarrow cannot read this ORC file: "
                f"{type(exc).__name__}: {exc}"
            ) from exc


def _compression(reader: Any) -> str:
    """The codec the input used, so the output does not silently change it."""
    codec = str(getattr(reader, "compression", "") or "").lower()
    if codec in ("", "uncompressed", "none"):
        return "uncompressed"
    return codec
