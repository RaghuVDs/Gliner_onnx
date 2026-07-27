"""In-memory dataframes — every cell scanned by its rendered value.

A dataframe is a spreadsheet that never touched a disk, and it inherits the
spreadsheet's central problem: **a dtype is not a hiding place.** An account
number held as ``int64`` is still an account number. `read_csv` turns a column
of nine-digit strings into ``int64`` without being asked, so the commonest way
an account number reaches a dataframe is as a number — and an adapter that
scans ``object`` columns only misses that case silently and systematically,
which is the worst shape a redaction miss can take.

So every column is scanned by the text a reader would see, exactly as the
`xlsx` adapter scans every cell by its displayed value.

## The write-back decision

`tests/integration/test_columnar_numeric_gap.py` states the tension the
columnar formats left open: a mask is not an ``int64``, so a finding in a
typed column forces a choice between **retyping** the column, **nulling** the
value, and **refusing** to write. All three are defensible; none should be
picked by accident. This adapter picks one, exposes the other two as
``RedactOptions.frame_typed_writeback``, and the reasoning is:

* **retype (default).** The column becomes ``object`` and holds the mask;
  every value in it that was *not* redacted comes back as the Python scalar it
  already was, so ``df["acct"][3]`` is still the ``int`` it was before. The
  cost is one column's dtype, and it is paid **only where there is a finding**
  — a column nothing was found in keeps its dtype exactly. That is the same
  trade the `xlsx` adapter makes, and it is the only one of the three that
  preserves both the fact of the redaction and the value's SDE.
* **null.** Preserves the dtype in Arrow, where the columnar formats live.
  It does **not** preserve it in pandas, and that is measured rather than
  assumed: nulling one cell of a numpy-backed ``int64`` Series upcasts the
  whole column to ``float64``, because ``NaN`` is a float. So the option that
  exists to avoid a retype performs a retype anyway — to a dtype that has
  silently rounded every integer past 2^53 on the way. It preserves the dtype
  only for a nullable extension dtype (``Int64``) or a ``datetime64``, and it
  loses the distinction between "redacted" and "was always missing" from the
  frame (the report still has it).
* **refuse.** Raises :class:`TypedColumnError` naming the column. Correct when
  a schema is a contract with something downstream, and the only policy that
  guarantees no dtype anywhere changes. It is not the default because the
  common case — one account-number column in an otherwise clean frame — would
  then fail rather than redact.

Whichever is chosen, the hard constraint holds: **a finding in a typed column
is never silently dropped.** Two of the policies remove the value, the third
raises. None of them completes quietly leaving it in place.

## What is scanned

Every column, by rendered value. Booleans render as ``""`` and so produce no
unit: ``TRUE`` carries nothing, and scanning it only invites a false positive
under a column called ``name``. Missing values (``NaN``, ``None``, ``NA``,
``NaT``) produce no unit and come back exactly as they were — a redaction run
must not turn a null into an empty string or the reverse.

**The index is scanned unless it is a ``RangeIndex``.** ``df.set_index("ssn")``
moves a column of data into the index; skipping the index would leak exactly
the values a caller took the trouble to key on. A ``RangeIndex`` is generated
rather than supplied — it is ``0..n-1`` and can hold nothing — so it is
skipped, which also keeps the default case from paying for a second pass over
every row. ``RedactOptions.frame_scan_index`` forces either answer.

## Column names are the accuracy lever

The column name is the value's ambient context, via :mod:`adapters.fieldctx`,
for the same reason a CSV header is: a bare ``113496287779`` is unrecognisable
and the same digits under ``ACCOUNT-NUMBER`` are not. This is worth more than
every other choice in this file put together — see the measurement in
`docs/formats.md`.

## Fidelity

Semantic, and specific: same shape, same column order, same column labels,
same index, same values. Columns nothing was found in are handed back as the
*same object* — not a copy, not a conversion — so their dtype is preserved by
construction rather than by care. The input frame is never mutated.
"""
from __future__ import annotations

import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from ..errors import TypedColumnError
from .base import Fidelity, Source, TextUnit, UnitBatch, UnitOutcome, UnitStream
from .base import batched as _batched
from .extras import require
from .fieldctx import blob

if TYPE_CHECKING:
    from .options import RedactOptions

#: The ``encoding`` an in-memory frame reports. A dataframe holds decoded
#: Python and Arrow values; there is no byte stream and therefore nothing to
#: detect. Named rather than left as ``"utf-8"``, for the same reason
#: :data:`base.BINARY_ENCODING` is: a report must not be readable as claiming
#: a detection that never happened.
FRAME_ENCODING = "objects"

#: What a report calls the index when the index has no name of its own.
UNNAMED_INDEX = "index"


class TypedWriteBack(str, enum.Enum):
    """What to do when a finding lands in a column that cannot hold a mask."""

    RETYPE = "retype"
    """Convert the column to ``object`` and write the mask. Untouched values
    keep their Python type; the column's dtype does not."""
    NULL = "null"
    """Write the column's missing value instead of the mask. Keeps the dtype
    only where the dtype has a missing value — a numpy ``int64`` does not, and
    becomes ``float64``."""
    REFUSE = "refuse"
    """Raise :class:`TypedColumnError` naming the column. Nothing is written."""


@dataclass
class FrameCarrier:
    """Carries the input frame in and the redacted frame out.

    The adapter protocol hands an adapter a :class:`Source` and an ``out``
    sink. A frame is neither bytes nor text, so it travels as the sink: this
    is the exact analogue of :class:`io.sink.CollectingSink`, and keeping the
    shape means ``AdapterSpec.build`` — and with it the missing-extra gate and
    the registry's every-format-loads test — works unchanged for a source type
    that never touches a file.
    """

    source_frame: Any
    frame: Any = None


@dataclass
class DataFrameAdapter:
    """One unit per non-missing cell; one group per row."""

    source: Source
    out: FrameCarrier
    options: RedactOptions
    name: str = field(init=False, default="dataframe")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        pd = require("pandas", extra="dataframe", fmt="dataframe")
        frame = self.out.source_frame
        plan = _ColumnPlan.build(pd, frame)
        index_levels = _index_levels(pd, frame, self.options.frame_scan_index)

        # column position -> row position -> replacement text. Bounded by the
        # number of findings, not by the number of rows: a clean frame
        # accumulates nothing at all.
        cells: dict[int, dict[int, str]] = {}
        levels: dict[int, dict[int, str]] = {}

        rows = len(frame.index)
        width = max(1, len(plan.names) + len(index_levels))
        # Rows per chunk, so one chunk materializes about `batch_units` Python
        # values whatever the frame's width. Without this a 400-column frame
        # would hold 400x the values a two-column one does and `batch_units`
        # would stop being the memory knob it is for every other format.
        chunk = max(1, self.options.batch_units // width)
        uid = 0

        for lo in range(0, rows, chunk):
            hi = min(lo + chunk, rows)
            block, slots = self._collect(pd, frame, plan, index_levels, lo, hi, uid)
            uid += len(block)
            results: dict[int, UnitOutcome] = {}
            for batch in _batched(
                block,
                max_units=self.options.batch_units,
                max_chars=self.options.batch_chars,
            ):
                for outcome in (yield UnitBatch(tuple(batch))):
                    results[outcome.uid] = outcome
            for (is_index, position, row), unit in zip(slots, block):
                found = results.get(unit.uid)
                if found is None or not found.changed:
                    continue
                target = levels if is_index else cells
                target.setdefault(position, {})[row] = found.text

        self.out.frame = _rebuild(
            pd, frame, plan, index_levels, cells, levels, self.options
        )

    # ----------------------------------------------------------------- read

    def _collect(
        self,
        pd: Any,
        frame: Any,
        plan: _ColumnPlan,
        index_levels: Sequence[_IndexLevel],
        lo: int,
        hi: int,
        uid: int,
    ) -> tuple[list[TextUnit], list[tuple[bool, int, int]]]:
        """One chunk of rows as units, emitted **row-major**.

        Row-major is not a preference. A batch is packed into one string with
        the units of a group adjacent, and `batched` refuses to split a group;
        emitting column-major would interleave rows and make every row its own
        group of one, which is precisely the arrangement that stops a row's
        cells from acting as each other's context.
        """
        columns = [frame.iloc[lo:hi, i].tolist() for i in range(len(plan.names))]
        index_values = [level.values(frame.index, lo, hi) for level in index_levels]

        units: list[TextUnit] = []
        slots: list[tuple[bool, int, int]] = []
        for offset in range(hi - lo):
            row = lo + offset
            for level, values in zip(index_levels, index_values):
                text = cell_text(pd, values[offset])
                if not text:
                    continue
                units.append(
                    TextUnit(
                        uid=uid + len(units),
                        text=text,
                        address=f"row {row + 1}, index {level.label}",
                        context=level.context,
                        column=level.label,
                        group=row,
                    )
                )
                slots.append((True, level.position, row))
            for position, values in enumerate(columns):
                text = cell_text(pd, values[offset])
                if not text:
                    continue
                units.append(
                    TextUnit(
                        uid=uid + len(units),
                        text=text,
                        address=f"row {row + 1}, column {plan.labels[position]}",
                        context=plan.contexts[position],
                        column=plan.labels[position],
                        group=row,
                    )
                )
                slots.append((False, position, row))
        return units, slots


# --------------------------------------------------------------- rendering


def cell_text(pd: Any, value: Any) -> str:
    """A cell's value as the text a reader would see, or ``""`` to skip it.

    ``""`` means "no unit": a missing value, a boolean, or a genuinely empty
    string. All three are returned unchanged, and the empty string is the
    reason the check downstream is on the *rendered text* rather than on
    missingness — an empty string and a ``NaN`` are different values, and a
    redaction run that swapped one for the other would be corrupting data in
    the name of cleaning it.

    A midnight datetime renders as a bare date, for the reason the `xlsx`
    adapter gives: ``str()`` would append ``00:00:00``, which no date pattern
    matches, so a date of birth would be invisible for the sake of a time
    nobody entered.
    """
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            # Not text. Re-encoding a guess at it would corrupt a blob that
            # was never in the clear to begin with.
            return ""
    if isinstance(value, datetime):
        return (
            value.date().isoformat()
            if (value.hour, value.minute, value.second, value.microsecond)
            == (0, 0, 0, 0)
            else value.isoformat(sep=" ")
        )
    if isinstance(value, date):
        return value.isoformat()
    if _is_missing(pd, value):
        return ""
    return str(value)


def _is_missing(pd: Any, value: Any) -> bool:
    """``pd.isna`` for scalars only.

    An object column may hold a list or an ndarray, and ``pd.isna`` on one of
    those answers element-wise — a truth-value error rather than an answer. A
    container is not missing, so it falls through to be rendered and scanned
    like any other value.
    """
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ layout


@dataclass(frozen=True)
class _ColumnPlan:
    """Column names, report labels and ambient-context blobs, resolved once."""

    names: tuple[str, ...]
    labels: tuple[str, ...]
    contexts: tuple[str, ...]

    @classmethod
    def build(cls, pd: Any, frame: Any) -> _ColumnPlan:
        names = tuple(str(name) for name in frame.columns)
        seen: dict[str, int] = {}
        for name in names:
            seen[name] = seen.get(name, 0) + 1
        # A duplicate label is disambiguated by position in the *report* only.
        # Two columns both called `ssn` mean the same thing to a recognizer,
        # so they share a context blob; they are different columns to an
        # auditor, so they must not share a per-column total.
        labels = tuple(
            f"{name}[{i}]" if seen[name] > 1 else name for i, name in enumerate(names)
        )
        return cls(names=names, labels=labels, contexts=tuple(blob(n) for n in names))


@dataclass(frozen=True)
class _IndexLevel:
    """One scannable level of the frame's index."""

    position: int
    label: str
    context: str
    multi: bool

    def values(self, index: Any, lo: int, hi: int) -> list[Any]:
        if self.multi:
            return list(index.get_level_values(self.position)[lo:hi])
        return list(index[lo:hi])


def _index_levels(pd: Any, frame: Any, scan: bool | None) -> tuple[_IndexLevel, ...]:
    """Which index levels to scan.

    ``None`` means auto: scan any index the caller supplied, skip the one
    pandas generates. A ``RangeIndex`` is ``0..n-1`` and cannot hold a value
    that was not manufactured by pandas itself, so scanning it can only cost
    a second pass over every row and manufacture false positives; every other
    index is where ``set_index`` put a column of real data.
    """
    index = frame.index
    if scan is False:
        return ()
    if scan is None and isinstance(index, pd.RangeIndex):
        return ()
    if isinstance(index, pd.MultiIndex):
        return tuple(
            _IndexLevel(
                position=i,
                label=str(name) if name is not None else f"{UNNAMED_INDEX}[{i}]",
                context=blob(str(name)) if name is not None else "",
                multi=True,
            )
            for i, name in enumerate(index.names)
        )
    name = index.name
    return (
        _IndexLevel(
            position=0,
            label=str(name) if name is not None else UNNAMED_INDEX,
            context=blob(str(name)) if name is not None else "",
            multi=False,
        ),
    )


# ----------------------------------------------------------------- rebuild


def _rebuild(
    pd: Any,
    frame: Any,
    plan: _ColumnPlan,
    index_levels: Sequence[_IndexLevel],
    cells: Mapping[int, Mapping[int, str]],
    levels: Mapping[int, Mapping[int, str]],
    options: RedactOptions,
) -> Any:
    """The redacted frame: same shape, same order, changed columns replaced.

    ``copy(deep=False)`` and then per-column replacement, so a column nothing
    was found in is the *same array* the input holds rather than a copy of it.
    That is what makes "unrelated dtypes untouched" true by construction
    instead of by care — there is no code path that could convert one. Under
    copy-on-write the input frame is not modified by the replacements either,
    and a test asserts it byte for byte.
    """
    out = frame.copy(deep=False)
    for position, replacements in cells.items():
        column = frame.iloc[:, position]
        out.isetitem(
            position,
            _write_back(
                pd,
                column,
                replacements,
                plan.labels[position],
                options.frame_typed_writeback,
            ),
        )
    if levels:
        out.index = _write_index(pd, frame.index, index_levels, levels, options)
    return out


def _write_back(
    pd: Any,
    column: Any,
    replacements: Mapping[int, str],
    label: str,
    policy: TypedWriteBack,
) -> Any:
    """One column with its findings written back, under the typed policy."""
    positions = sorted(replacements)
    if _holds_text(pd, column.dtype):
        new = column.copy()
        new.iloc[positions] = [replacements[i] for i in positions]
        return new
    if policy is TypedWriteBack.REFUSE:
        raise TypedColumnError(
            f"column {label!r} has dtype {column.dtype} and {len(positions)} "
            f"cell(s) were found to hold sensitive data, but a mask is not a "
            f"{column.dtype}. frame_typed_writeback='refuse' declines to change "
            f"the column, so nothing was written. Use 'retype' to convert the "
            f"column to object and write the mask, or 'null' to keep the value "
            f"out of the frame without writing one."
        )
    if policy is TypedWriteBack.NULL:
        new = column.copy()
        new.iloc[positions] = pd.NA if _holds_na(pd, column.dtype) else float("nan")
        return new
    new = column.astype(object)
    new.iloc[positions] = [replacements[i] for i in positions]
    return new


def _write_index(
    pd: Any,
    index: Any,
    index_levels: Sequence[_IndexLevel],
    levels: Mapping[int, Mapping[int, str]],
    options: RedactOptions,
) -> Any:
    """The index with its findings written back.

    An index is rebuilt whole rather than assigned into: pandas indexes are
    immutable, which is a property worth having and not one worth working
    around. The dtype follows from the values, so a redacted index is an
    ``object`` index — the same retype the column path performs, and stated
    here rather than discovered. A redacted index may also hold **duplicates**
    where two rows held the same secret; that is a real cost of redacting a
    key, and the alternative is leaving the key in the clear.
    """
    if isinstance(index, pd.MultiIndex):
        tuples = [list(t) for t in index]
        for position, replacements in levels.items():
            for row, text in replacements.items():
                tuples[row][position] = text
        return pd.MultiIndex.from_tuples(
            [tuple(t) for t in tuples], names=index.names
        )
    values = list(index)
    for replacements in levels.values():
        for row, text in replacements.items():
            values[row] = text
    return pd.Index(values, name=index.name, dtype=object)


def _holds_text(pd: Any, dtype: Any) -> bool:
    """Whether this column can hold a mask without changing its dtype.

    ``object`` holds anything; pandas' ``str`` dtype holds every string a mask
    can be. Everything else — integers, floats, datetimes, categories,
    booleans — cannot, and that is the whole reason the write-back has a
    policy at all.
    """
    return bool(
        pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
    )


def _holds_na(pd: Any, dtype: Any) -> bool:
    """Whether ``pd.NA`` can be stored in this dtype without an upcast."""
    return bool(getattr(dtype, "na_value", None) is pd.NA)


# ------------------------------------------------------------- recognition


def frame_source(frame: Any) -> Source:
    """A :class:`Source` describing an in-memory frame.

    ``size`` is the cell count. It is not a byte count and does not pretend to
    be one: it feeds ``original_length`` and the zero-findings warning, and
    both want "was there anything here at all", which for a frame is cells.
    """
    return Source(
        origin="<dataframe>",
        head=b"",
        size=len(frame.index) * len(frame.columns),
        encoding=FRAME_ENCODING,
        size_unit="cells",
    )


def is_frame(obj: Any) -> bool:
    """Whether ``obj`` presents as a dataframe, without importing pandas.

    Duck-typed on purpose and cheaply: polars, pyarrow and every dataframe
    library that has shipped since 2023 expose ``columns`` and ``shape``, and
    the interchange protocol is the one thing they have agreed on. Answering
    "this is a frame" is free; answering "this is a frame I can redact" is
    not, and :func:`require_pandas_frame` is where that second question is
    refused rather than guessed at.
    """
    if isinstance(obj, (str, bytes, bytearray)):
        return False
    if hasattr(obj, "__dataframe__"):
        return True
    return hasattr(obj, "columns") and hasattr(obj, "shape") and hasattr(obj, "index")


def is_pandas_frame(obj: Any) -> bool:
    """Whether ``obj`` is a pandas ``DataFrame``, without importing pandas.

    Checked by walking the MRO rather than by ``isinstance``, so asking the
    question on a machine with no pandas installed costs nothing and cannot
    be the thing that pulls an optional dependency into a bare install.

    Matched on the *top-level* package rather than on the full module path:
    ``DataFrame.__module__`` is ``pandas.core.frame`` up to pandas 2 and plain
    ``pandas`` from 3.0, and a check written against either spelling silently
    stops recognising real frames on the other — which routes them to the
    "convert it yourself" refusal and makes the adapter unreachable.
    """
    return any(
        cls.__qualname__ == "DataFrame" and cls.__module__.split(".")[0] == "pandas"
        for cls in type(obj).__mro__
    )


def describe_frame(obj: Any) -> str:
    """``polars.DataFrame`` — for an error message that names what it got."""
    cls = type(obj)
    module = cls.__module__.split(".")[0]
    return f"{module}.{cls.__qualname__}" if module else cls.__qualname__
