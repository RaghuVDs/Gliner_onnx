"""Shared Arrow column handling for Parquet and ORC.

Both formats are columnar, both are read through `pyarrow`, and both present
the same three problems, so they get one implementation and two thin adapters.

**Only string-bearing columns are touched at all.** A column of timestamps or
decimals is passed through as the Arrow array it arrived as — no copy, no
conversion, no chance of a rounding difference appearing in a file that was
supposed to have been redacted and nothing else. A column whose type *contains*
a string anywhere (including inside a struct, list or map) is converted to
Python objects, walked, and rebuilt **at its original type**, so the schema
comes back byte-identical.

**The schema path is the field context.** `customer.billing.routing_number` is
what makes nine digits recognisable in a 40M-row export where nothing near the
value says what it is — the columnar equivalent of a CSV header, and the reason
these adapters exist rather than scanning the file as bytes.

**Binary columns are scanned when they hold UTF-8.** A `binary` column is very
often text that someone declined to declare as text. One that does not decode
is left alone: it is not text, and re-encoding a guess would corrupt it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .base import TextUnit, UnitOutcome
from .fieldctx import blob
from .fieldctx import path as join_path

#: Rows to read at once when a file has no scannable columns at all. Any value
#: works; this one keeps the pass-through copy cheap.
DEFAULT_ROWS = 8_192

#: Where a redaction goes back: column index, row index, the path inside that
#: row's value (empty for a plain column), whether it arrived as bytes.
Slot = tuple[int, int, tuple[Any, ...], bool]


@dataclass
class ColumnPlan:
    """One string-bearing column, materialized so its values can be rewritten."""

    index: int
    name: str
    values: list[Any]
    binary: bool
    """The column's leaves are `bytes`, so a redaction is re-encoded UTF-8."""


@dataclass
class BatchPlan:
    """Everything needed to rebuild one record batch after it is scanned."""

    units: list[TextUnit] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    columns: dict[int, ColumnPlan] = field(default_factory=dict)
    next_uid: int = 0


def has_string(arrow_type: Any, pa: Any) -> bool:
    """Whether a value of this type can contain text, at any depth.

    Checked structurally rather than against a list of type names: a column of
    `struct<billing: struct<iban: string>>` holds text as surely as a `string`
    column does, and a list of type names is a list that goes stale.
    """
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return True
    if pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type):
        return True
    if pa.types.is_dictionary(arrow_type):
        return has_string(arrow_type.value_type, pa)
    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
        return has_string(arrow_type.value_type, pa)
    if pa.types.is_fixed_size_list(arrow_type):
        return has_string(arrow_type.value_type, pa)
    if pa.types.is_map(arrow_type):
        return has_string(arrow_type.item_type, pa)
    if pa.types.is_struct(arrow_type):
        return any(has_string(arrow_type.field(i).type, pa) for i in range(
            arrow_type.num_fields
        ))
    return False


def string_columns(schema: Any, pa: Any) -> list[int]:
    """Indices of the columns worth materializing. Everything else is copied."""
    return [i for i, f in enumerate(schema) if has_string(f.type, pa)]


def is_binary_column(arrow_type: Any, pa: Any) -> bool:
    """Whether this column's leaves arrive as `bytes` rather than `str`."""
    if pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type):
        return True
    if pa.types.is_dictionary(arrow_type):
        return is_binary_column(arrow_type.value_type, pa)
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        return is_binary_column(arrow_type.value_type, pa)
    if pa.types.is_map(arrow_type):
        return is_binary_column(arrow_type.item_type, pa)
    return False


def plan_batch(
    batch: Any,
    *,
    pa: Any,
    columns: Sequence[int],
    first_row: int,
    uid: int,
) -> BatchPlan:
    """Collect every scannable value in one record batch, and where it goes.

    ``first_row`` is the row's index in the whole file, so an address in a
    report points at a row the operator can find rather than at an offset into
    whichever batch it happened to land in.
    """
    plan = BatchPlan(next_uid=uid)
    schema = batch.schema
    for index in columns:
        field_ = schema.field(index)
        binary = is_binary_column(field_.type, pa)
        values = batch.column(index).to_pylist()
        plan.columns[index] = ColumnPlan(
            index=index, name=field_.name, values=values, binary=binary
        )
        for row, value in enumerate(values):
            _walk(
                value,
                plan=plan,
                column=index,
                row=row,
                absolute_row=first_row + row,
                names=(field_.name,),
                path=(),
                binary=binary,
            )
    return plan


def _walk(
    value: Any,
    *,
    plan: BatchPlan,
    column: int,
    row: int,
    absolute_row: int,
    names: tuple[str, ...],
    path: tuple[Any, ...],
    binary: bool,
) -> None:
    """Find the text leaves of one cell, however deeply it is nested."""
    if isinstance(value, dict):
        for key, child in value.items():
            _walk(
                child, plan=plan, column=column, row=row,
                absolute_row=absolute_row, names=(*names, str(key)),
                path=(*path, key), binary=binary,
            )
        return
    if isinstance(value, list):
        for i, child in enumerate(value):
            _walk(
                child, plan=plan, column=column, row=row,
                absolute_row=absolute_row, names=names, path=(*path, i),
                binary=binary,
            )
        return
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            # Not text. Re-encoding a guess at it would corrupt a blob that
            # was never in the clear to begin with.
            return
    elif isinstance(value, str):
        text = value
    else:
        return  # numbers, timestamps, booleans, null: not ours to retype
    if not text:
        return
    label = join_path(*names)
    plan.units.append(
        TextUnit(
            uid=plan.next_uid,
            text=text,
            address=f"row {absolute_row + 1}, column {label}",
            context=blob(*names),
            column=label,
            # One group per row of the file, so a row's cells are each other's
            # context and the row below is never labelled by the row above.
            group=absolute_row,
        )
    )
    plan.slots.append((column, row, path, binary))
    plan.next_uid += 1


def apply_outcomes(plan: BatchPlan, outcomes: Mapping[int, UnitOutcome]) -> None:
    """Write each redaction into the value that produced it."""
    for slot, unit in zip(plan.slots, plan.units):
        outcome = outcomes.get(unit.uid)
        if outcome is None or not outcome.changed:
            continue
        column, row, path, binary = slot
        text: Any = outcome.text
        if binary:
            text = text.encode("utf-8")
        values = plan.columns[column].values
        if not path:
            values[row] = text
            continue
        container = values[row]
        for step in path[:-1]:
            container = container[step]
        container[path[-1]] = text


def rebuild(batch: Any, plan: BatchPlan, pa: Any) -> Any:
    """The batch with the rewritten columns put back, at their original types.

    Columns nothing touched keep their original Arrow array — not a copy, not
    a conversion. A schema that survives a redaction unchanged is the whole
    fidelity claim for a columnar format.
    """
    if not plan.columns:
        return batch
    arrays = list(batch.columns)
    for index, column in plan.columns.items():
        arrays[index] = pa.array(column.values, type=batch.schema.field(index).type)
    return pa.RecordBatch.from_arrays(arrays, schema=batch.schema)


def rows_per_batch(batch_units: int, columns: int) -> int:
    """Rows to materialize at once so one pass yields about ``batch_units``.

    Without this the read size would be a constant and `batch_units` would
    stop being the memory knob it is for every other format: a 400-column file
    would hold 400x the Python values a two-column one does.
    """
    if columns <= 0:
        return DEFAULT_ROWS
    return max(1, batch_units // columns)
