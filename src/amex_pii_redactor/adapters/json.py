"""JSON and JSON Lines — string values only, key paths as context.

**Keys are never scanned.** A key names the data; it is not the data. Redacting
`{"ssn": "..."}` into `{"<SSN>": "..."}` would destroy the document's schema
while leaving the value in the clear, which is the exact inverse of the job.
Keys do something better: `customer.billing.routingNumber` becomes the
field-name blob for the value beneath it, so a routing number in a 40,000-record
export is recognised as one even though nothing near it in the text says so.

Numbers, booleans and nulls are left alone as well. Rewriting a number into a
string would change the document's type schema, and a JSON number cannot carry
a leading zero, so an ABA or an SSN stored as one is already lossy. Values that
matter arrive quoted — the tests pin the numbers-as-strings case.

JSON is **materialized**: `json` has no streaming parser, and a half-parsed
document cannot be re-serialized. JSON Lines *is* streamed, one line at a time,
and a line with no findings is written back **byte for byte** rather than
re-serialized: most lines of most files are untouched, and re-dumping them all
would turn a handful of redactions into a whole-file diff.
"""
from __future__ import annotations

import json as _json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

from ..errors import MalformedDocumentError
from .base import (
    Fidelity,
    MaterializedAdapter,
    Source,
    TextUnit,
    UnitBatch,
    UnitOutcome,
    UnitStream,
)
from .fieldctx import blob
from .fieldctx import path as join_path
from .io.limits import check_depth

if TYPE_CHECKING:
    from .options import RedactOptions

#: Where one unit's redaction is written back: the container holding it, the
#: key or index inside it, and the unit's uid. A root-level bare string has no
#: container, and is handled by the adapter rather than through a slot.
Slot = tuple[Any, Any, int]


@dataclass
class JsonAdapter(MaterializedAdapter):
    """One document, one unit per non-empty string value."""

    name: str = field(init=False, default="json")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def __post_init__(self) -> None:
        self.document_length = 0
        self._doc: Any = None
        self._slots: list[Slot] = []
        self._empty = True

    def collect(self) -> Sequence[TextUnit]:
        text = self.source.read_text(errors=self.options.errors)
        self.document_length = len(text)
        if not text.strip():
            return ()
        self._empty = False
        self._doc = parse(text, origin=self.source.origin)
        units: list[TextUnit] = []
        walk(
            self._doc,
            units=units,
            slots=self._slots,
            options=self.options,
            origin=self.source.origin,
        )
        return units

    def emit(self, outcomes: Mapping[int, UnitOutcome]) -> None:
        if self._empty:
            return
        self._doc = apply_outcomes(self._doc, self._slots, outcomes)
        _json.dump(self._doc, self.out, ensure_ascii=False, indent=indent_of(self.source))


@dataclass
class JsonLinesAdapter:
    """One JSON document per line, streamed; untouched lines pass through raw."""

    source: Source
    out: TextIO
    options: RedactOptions
    name: str = field(init=False, default="jsonl")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        opts = self.options
        uid = 0
        with self.source.open_text(errors=opts.errors) as fh:
            pending: list[_Line] = []
            units: list[TextUnit] = []
            chars = 0
            for number, raw in enumerate(fh, start=1):
                line = _Line(number=number, raw=raw)
                pending.append(line)
                body = raw.strip()
                if body:
                    line.doc = parse(body, origin=f"{self.source.origin} line {number}")
                    before = len(units)
                    uid = walk(
                        line.doc,
                        units=units,
                        slots=line.slots,
                        options=opts,
                        origin=self.source.origin,
                        address_prefix=f"line {number}",
                        group=number,
                        uid=uid,
                    )
                    chars += sum(len(u.text) for u in units[before:])
                if len(units) >= opts.batch_units or chars >= opts.batch_chars:
                    # Always on a line boundary: a record's values must stay
                    # together to act as each other's context.
                    yield from self._flush(pending, units)
                    pending, units, chars = [], [], 0
            if pending:
                yield from self._flush(pending, units)

    def _flush(self, lines: list[_Line], units: list[TextUnit]) -> UnitStream:
        outcomes: Sequence[UnitOutcome] = yield UnitBatch(tuple(units))
        by_uid = {o.uid: o for o in outcomes}
        for line in lines:
            if not any(by_uid[uid].changed for _c, _k, uid in line.slots):
                self.out.write(line.raw)  # byte-exact: nothing here changed
                continue
            line.doc = apply_outcomes(line.doc, line.slots, by_uid)
            self.out.write(_json.dumps(line.doc, ensure_ascii=False))
            self.out.write(eol_of(line.raw))


@dataclass
class _Line:
    """One JSONL record: its raw text, its parse, and where to write back."""

    number: int
    raw: str
    doc: Any = None
    slots: list[Slot] = field(default_factory=list)


# --------------------------------------------------------------------- walk


def walk(
    node: Any,
    *,
    units: list[TextUnit],
    slots: list[Slot],
    options: RedactOptions,
    origin: str,
    prefix: tuple[str, ...] = (),
    address_prefix: str = "",
    group: int = -1,
    uid: int = 0,
    depth: int = 0,
) -> int:
    """Collect every string value and record where its redaction goes back.

    Returns the next free uid. ``slots`` runs parallel to the units appended,
    so the write-back never searches the document again and cannot deliver a
    redaction to a key path that merely resembles the right one.
    """
    check_depth(depth, options.limits, origin=origin)
    if isinstance(node, dict):
        for key, value in node.items():
            uid = _visit(
                value, node, key, str(key),
                units=units, slots=slots, options=options, origin=origin,
                prefix=prefix, address_prefix=address_prefix, group=group,
                uid=uid, depth=depth,
            )
    elif isinstance(node, list):
        for index, value in enumerate(node):
            uid = _visit(
                value, node, index, str(index),
                units=units, slots=slots, options=options, origin=origin,
                prefix=prefix, address_prefix=address_prefix, group=group,
                uid=uid, depth=depth,
            )
    elif isinstance(node, str) and node:
        # A bare string document. No key names it, so it gets no context, and
        # its slot has no container — the adapter replaces the root itself.
        _append(node, None, None, units, slots, prefix, address_prefix, group, uid)
        uid += 1
    return uid


def _visit(
    value: Any,
    container: Any,
    key: Any,
    name: str,
    *,
    units: list[TextUnit],
    slots: list[Slot],
    options: RedactOptions,
    origin: str,
    prefix: tuple[str, ...],
    address_prefix: str,
    group: int,
    uid: int,
    depth: int,
) -> int:
    here = (*prefix, name)
    if isinstance(value, str):
        if not value:
            return uid
        _append(value, container, key, units, slots, here, address_prefix, group, uid)
        return uid + 1
    if isinstance(value, (dict, list)):
        return walk(
            value,
            units=units, slots=slots, options=options, origin=origin,
            prefix=here, address_prefix=address_prefix, group=group,
            uid=uid, depth=depth + 1,
        )
    return uid  # numbers, booleans, null: not text, and not ours to retype


def _append(
    value: str,
    container: Any,
    key: Any,
    units: list[TextUnit],
    slots: list[Slot],
    prefix: tuple[str, ...],
    address_prefix: str,
    group: int,
    uid: int,
) -> None:
    label = join_path(*prefix) or "(root)"
    units.append(
        TextUnit(
            uid=uid,
            text=value,
            address=f"{address_prefix}, {label}" if address_prefix else label,
            context=blob(*prefix),
            column=label,
            group=group,
        )
    )
    slots.append((container, key, uid))


def apply_outcomes(
    document: Any, slots: Sequence[Slot], outcomes: Mapping[int, UnitOutcome]
) -> Any:
    """Write each redacted value back; returns the document (a root may change)."""
    for container, key, uid in slots:
        outcome = outcomes.get(uid)
        if outcome is None:
            continue
        if container is None:
            document = outcome.text
        else:
            container[key] = outcome.text
    return document


# ------------------------------------------------------------------ helpers


def parse(text: str, *, origin: str) -> Any:
    """`json.loads`, with a failure that names the file and the position."""
    try:
        return _json.loads(text)
    except _json.JSONDecodeError as exc:
        raise MalformedDocumentError(
            f"{origin}: not valid JSON at line {exc.lineno} column {exc.colno}: "
            f"{exc.msg}"
        ) from exc
    except RecursionError as exc:
        # The C scanner's own depth limit. Reported as a malformed document
        # rather than left as a RecursionError, which says nothing about the
        # file and everything about the interpreter.
        raise MalformedDocumentError(
            f"{origin}: JSON nested too deeply for the parser to read"
        ) from exc


def indent_of(source: Source) -> int | None:
    """Indent width guessed from the input, so a pretty file stays pretty."""
    for line in source.head[:4096].split(b"\n")[1:]:
        stripped = line.lstrip(b" ")
        if stripped and stripped is not line and len(stripped) != len(line):
            return len(line) - len(stripped)
        if line.startswith(b"\t"):
            return 1
    return None


def eol_of(raw: str) -> str:
    """The line ending this raw line arrived with (possibly none, at EOF)."""
    if raw.endswith("\r\n"):
        return "\r\n"
    if raw.endswith(("\n", "\r")):
        return raw[-1]
    return ""
