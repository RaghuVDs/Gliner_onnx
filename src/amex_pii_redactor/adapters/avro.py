"""Avro — streamed block by block, schema and codec written back unchanged.

An Avro record arrives as a dict whose keys *are* the schema's field names, so
the key path is the `fieldctx` for the same reason it is in JSON — and unlike
JSON, the names are declared rather than incidental.

The schema is walked **alongside** the data rather than inferred from it,
because two Avro types both arrive as Python `bytes` and only one of them can
be redacted:

* `bytes` is variable length. A mask can replace it.
* `fixed` is not. Writing a 5-character mask into a `fixed(16)` field makes the
  file unwritable, so those fields are skipped and the skip is documented
  rather than discovered at `writer()`.

Values under a union are resolved to the branch that actually holds them, and
named type references (`"type": "Address"` after `Address` was defined once)
are resolved against the definitions collected from the schema up front —
otherwise the second and every later use of a named record would be walked
without a schema and its `bytes` fields skipped for the wrong reason.

**Streaming is by block**, which is Avro's own unit: `block_reader` decompresses
one block at a time and `fastavro.write.Writer` appends records incrementally,
so a 1M-record file holds one block. Each block also declares its compressed
size and yields its decompressed buffer, so the expansion ratio is checked as
the file is read.

Fidelity is **semantic**: same schema, same field order, same record order, same
codec, same user metadata.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any

from ..errors import MalformedDocumentError
from .base import (
    Fidelity,
    Source,
    TextUnit,
    UnitBatch,
    UnitOutcome,
    UnitStream,
    reading,
)
from .base import batched as _batched
from .extras import require
from .fieldctx import blob
from .fieldctx import path as join_path
from .io.limits import check_archive

if TYPE_CHECKING:
    from .options import RedactOptions

#: Metadata keys Avro reserves for itself. Copying them over would fight the
#: writer for control of the codec and the schema it is writing right now.
RESERVED_METADATA = ("avro.codec", "avro.schema")

#: Where a redaction goes back: record index within the block, the path inside
#: it, and whether the value arrived as bytes.
Slot = tuple[int, tuple[Any, ...], bool]


@dataclass
class AvroAdapter:
    """Block-streaming Avro. One unit per non-empty text value."""

    source: Source
    out: IO[bytes]
    options: RedactOptions
    name: str = field(init=False, default="avro")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        fastavro = require("fastavro", extra="avro", fmt="avro")
        handle = self.source.open_binary()
        try:
            reader = self._open(fastavro, handle)
            schema = reader.writer_schema
            named = collect_named(schema)
            writer = fastavro.write.Writer(
                self.out,
                schema,
                codec=reader.codec,
                metadata=_metadata(reader),
            )
            uid = 0
            first = 0
            packed = 0
            decoded = 0
            index = 0
            opts = self.options
            blocks = iter(reader)
            while True:
                # `next` and `list(block)` are wrapped and the scan is not: a
                # truncated file raises EOFError here, several blocks in, and
                # an engine error raised through the yield below must not be
                # relabelled as a malformed document.
                with reading(self.source.origin, f"reading block {index}"):
                    try:
                        block = next(blocks)
                    except StopIteration:
                        break
                packed += int(getattr(block, "size", 0) or 0)
                decoded += _decoded_size(block)
                check_archive(
                    [(f"blocks 0..{index}", packed, decoded)],
                    opts.limits,
                    origin=self.source.origin,
                )
                with reading(self.source.origin, f"decoding block {index}"):
                    records = list(block)
                index += 1
                units: list[TextUnit] = []
                slots: list[Slot] = []
                for offset, record in enumerate(records):
                    uid = walk(
                        record,
                        schema,
                        units=units,
                        slots=slots,
                        named=named,
                        record=offset,
                        number=first + offset,
                        uid=uid,
                    )
                first += len(records)
                results: dict[int, UnitOutcome] = {}
                for scan in _batched(
                    units, max_units=opts.batch_units, max_chars=opts.batch_chars
                ):
                    for outcome in (yield UnitBatch(tuple(scan))):
                        results[outcome.uid] = outcome
                apply_outcomes(records, units, slots, results)
                with reading(self.source.origin, f"writing block {index - 1}"):
                    for record in records:
                        writer.write(record)
            writer.flush()
        finally:
            handle.close()

    def _open(self, fastavro: Any, handle: IO[bytes]) -> Any:
        try:
            return fastavro.block_reader(handle)
        except Exception as exc:  # fastavro raises ValueError, EOFError, ...
            raise MalformedDocumentError(
                f"{self.source.origin}: fastavro cannot read this Avro file: "
                f"{type(exc).__name__}: {exc}"
            ) from exc


# ------------------------------------------------------------------ schema


def collect_named(schema: Any, into: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every named type the schema defines, so a later reference resolves.

    Avro spells a record out once and refers to it by name afterwards. Without
    this map the second use of a named record would be walked with no schema —
    and a walk with no schema cannot tell `bytes` from `fixed`, so it skips
    both and the field silently stops being scanned.
    """
    named = {} if into is None else into
    if isinstance(schema, list):
        for option in schema:
            collect_named(option, named)
        return named
    if not isinstance(schema, dict):
        return named
    name = schema.get("name")
    if name and schema.get("type") in ("record", "error", "enum", "fixed"):
        named[name] = schema
        namespace = schema.get("namespace")
        if namespace:
            named[f"{namespace}.{name}"] = schema
    for key in ("fields", "items", "values", "type"):
        value = schema.get(key)
        if key == "fields" and isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    collect_named(item.get("type"), named)
        elif value is not None:
            collect_named(value, named)
    return named


def kind(node: Any) -> str | None:
    """The Avro type name a schema node denotes, if it denotes one plainly."""
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        got = node.get("type")
        return got if isinstance(got, str) else None
    return None


def resolve(node: Any, value: Any, named: Mapping[str, Any]) -> Any:
    """The schema node that actually describes ``value``.

    Two resolutions in one place because they compose: a union of a name and
    null (`["null", "Address"]`) needs both, and doing them in the wrong order
    resolves the name of a branch that was never taken.
    """
    if isinstance(node, str) and node in named:
        node = named[node]
    if isinstance(node, list):
        for option in node:
            candidate = named.get(option, option) if isinstance(option, str) else option
            if _fits(kind(candidate), value):
                return candidate
        return None
    return node


def _fits(name: str | None, value: Any) -> bool:
    if value is None:
        return name == "null"
    if isinstance(value, str):
        return name in ("string", "enum")
    if isinstance(value, bytes):
        return name in ("bytes", "fixed")
    if isinstance(value, dict):
        return name in ("record", "error", "map")
    if isinstance(value, list):
        return name == "array"
    return name not in (None, "null")


# -------------------------------------------------------------------- walk


def walk(
    value: Any,
    node: Any,
    *,
    units: list[TextUnit],
    slots: list[Slot],
    named: Mapping[str, Any],
    record: int,
    number: int,
    uid: int,
    names: tuple[str, ...] = (),
    path: tuple[Any, ...] = (),
) -> int:
    """Collect every scannable value in one record. Returns the next free uid."""
    node = resolve(node, value, named)
    name = kind(node)

    if isinstance(value, dict):
        children = _children(node, name)
        for key, child in value.items():
            uid = walk(
                child, children(key),
                units=units, slots=slots, named=named, record=record,
                number=number, uid=uid, names=(*names, str(key)),
                path=(*path, key),
            )
        return uid
    if isinstance(value, list):
        items = node.get("items") if isinstance(node, dict) else None
        for index, child in enumerate(value):
            uid = walk(
                child, items,
                units=units, slots=slots, named=named, record=record,
                number=number, uid=uid, names=names, path=(*path, index),
            )
        return uid

    binary = False
    if isinstance(value, bytes):
        if name != "bytes":
            # `fixed` is a fixed width. A mask of another length cannot be
            # written back, and an unknown schema cannot tell the two apart.
            return uid
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            return uid  # not text; re-encoding a guess would corrupt it
        binary = True
    elif isinstance(value, str):
        text = value
    else:
        return uid  # numbers, booleans, null: not ours to retype
    if not text or not path:
        return uid

    label = join_path(*names)
    units.append(
        TextUnit(
            uid=uid,
            text=text,
            address=f"record {number + 1}, field {label}",
            context=blob(*names),
            column=label,
            # One group per record, so a record's fields are each other's
            # context and the record after is never labelled by the one before.
            group=number,
        )
    )
    slots.append((record, path, binary))
    return uid + 1


def _children(node: Any, name: str | None):
    """A lookup from key to the schema node describing that key's value."""
    if name in ("record", "error") and isinstance(node, dict):
        fields = {
            f["name"]: f.get("type")
            for f in node.get("fields", [])
            if isinstance(f, dict) and "name" in f
        }
        return fields.get
    if name == "map" and isinstance(node, dict):
        values = node.get("values")
        return lambda _key: values
    return lambda _key: None


def apply_outcomes(
    records: Sequence[Any],
    units: Sequence[TextUnit],
    slots: Sequence[Slot],
    outcomes: Mapping[int, UnitOutcome],
) -> None:
    """Write each redaction into the field that produced it, by path."""
    for unit, (index, path, binary) in zip(units, slots):
        outcome = outcomes.get(unit.uid)
        if outcome is None or not outcome.changed:
            continue
        text: Any = outcome.text.encode("utf-8") if binary else outcome.text
        container = records[index]
        for step in path[:-1]:
            container = container[step]
        container[path[-1]] = text


# ----------------------------------------------------------------- helpers


def _metadata(reader: Any) -> dict[str, str]:
    """The file's user metadata, minus what the writer owns itself."""
    raw = getattr(reader, "metadata", None) or {}
    return {
        key: value
        for key, value in raw.items()
        if key not in RESERVED_METADATA and isinstance(value, str)
    }


def _decoded_size(block: Any) -> int:
    """How many bytes this block decompressed to, if fastavro will say."""
    buffer = getattr(block, "bytes_", None)
    if buffer is None:
        return 0
    try:
        return len(buffer.getbuffer())
    except (AttributeError, BufferError):  # pragma: no cover - version drift
        return 0
