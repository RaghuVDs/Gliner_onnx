"""The unit model: one traversal produces the redacted file *and* the report.

A format adapter is a **send-generator**. It yields a :class:`UnitBatch` of the
next few thousand scannable values, receives the :class:`UnitOutcome` for each
one back, writes that batch out, and only then reads more input. Two properties
fall out of that shape and both are load-bearing:

* **Bounded memory.** A 1M-row CSV never has more than one batch resident, so
  file size stops being a memory question. A `tracemalloc` bound in the tests
  holds this honest.
* **One traversal, two outputs.** The redacted document and the findings report
  are produced from the same pass, so they cannot disagree about what was
  found or where.

Formats whose parsers have no streaming form (JSON, XML, HTML) subclass
:class:`MaterializedAdapter`, which implements the same protocol over a
fully-loaded document. The driver cannot tell the difference.
"""
from __future__ import annotations

import enum
import io
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Protocol, TextIO

from ..errors import DecodeError, FormatError, MalformedDocumentError
from .io.encoding import decode_bytes, probe_encoding
from .io.limits import check_size

if TYPE_CHECKING:
    from ..result import Finding
    from .options import RedactOptions

#: Bytes read up front for magic-byte dispatch and encoding probing. Large
#: enough for a CSV dialect sniff and an HTML `<head>`, small enough that a
#: 40 GB file costs nothing to reject.
HEAD_BYTES = 65_536

#: The ``encoding`` a binary container reports. A spreadsheet or a Parquet file
#: has no document encoding to detect — the text inside it is decoded by the
#: format's own reader, to its own rules — so probing one answers
#: "undecodable" to a question that was never asked. Named rather than left as
#: ``"utf-8"`` so a report cannot be read as claiming a detection happened.
BINARY_ENCODING = "binary"


class Fidelity(str, enum.Enum):
    """How faithfully an adapter reproduces the input it did not redact."""

    BYTE_EXACT = "byte-exact"
    """Output is the input with redacted spans replaced and nothing else
    touched (the declared newline policy aside)."""
    SEMANTIC = "semantic"
    """Output re-serializes the same data: same records, same fields, same
    values — but quoting, whitespace and key order are the writer's."""


@dataclass(frozen=True, slots=True)
class TextUnit:
    """One scannable value, with everything the engine needs to judge it."""

    uid: int
    """Stable and ascending across the whole document; the outcome comes back
    keyed by it."""
    text: str
    """The value to scan. Never a key, tag or header — those name the data,
    they are not the data."""
    address: str = ""
    """Human-readable location for the report: ``row 42, column ssn``."""
    context: str = ""
    """The field name(s) this value sits under, cased as the schema wrote them.

    Passed straight through to :class:`AmbientContext`; the context matcher
    already tolerates every separator style and camelCase, so it needs no
    pre-splitting here."""
    column: str = ""
    """Aggregation key for the report's per-column totals."""
    group: int = -1
    """Units sharing a group are records of one row/object and are packed
    adjacently, so they can act as each other's context. ``-1`` means the unit
    stands alone. See :mod:`adapters.driver` for why the boundary matters."""
    origin: int | None = None
    """Where this unit starts in the original document text, when that is a
    meaningful number. ``None`` for re-serializing adapters — and then the
    result reports no document-absolute offsets rather than plausible-looking
    wrong ones."""
    escaper: Callable[[str], str] | None = None
    """Applied to the rendered mask before it is spliced in. A raw ``<SSN>``
    written into HTML is a tag, not a redaction."""


@dataclass(frozen=True, slots=True)
class UnitBatch:
    """The units an adapter wants scanned before it writes anything more."""

    units: tuple[TextUnit, ...]

    def __len__(self) -> int:
        return len(self.units)

    @property
    def chars(self) -> int:
        return sum(len(u.text) for u in self.units)


@dataclass(frozen=True, slots=True)
class UnitOutcome:
    """What came back for one unit: its redacted text and its findings."""

    uid: int
    text: str
    findings: tuple[Finding, ...] = ()
    """Offsets are relative to the unit's own text, not the document."""

    @property
    def changed(self) -> bool:
        return bool(self.findings)


#: What an adapter's ``units()`` returns: yields batches, receives outcomes.
UnitStream = Generator[UnitBatch, Sequence[UnitOutcome], None]


@dataclass(frozen=True, slots=True)
class Source:
    """The bytes to redact, and how to read them without loading them twice.

    Holds only the head in memory. ``open_text`` streams the rest, so a
    streaming adapter's memory is its batch and nothing else.
    """

    origin: str
    head: bytes
    size: int
    encoding: str
    path: Path | None = None
    data: bytes | None = None
    """Set only for in-memory sources; a path-backed source leaves it None so
    the whole file is never resident by accident."""
    size_unit: str = "bytes"
    """What ``size`` counts. Every document format counts bytes; a dataframe
    has none and counts cells instead. Carried on the source rather than
    hardcoded in the message, because a warning that says "300000 bytes" about
    an object that has no bytes is a warning an operator stops reading."""

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        encoding: str | None = None,
        limits=None,
        binary: bool = False,
    ) -> Source:
        p = Path(path)
        size = p.stat().st_size
        if limits is not None:
            check_size(size, limits, origin=str(p))
        with open(p, "rb") as fh:
            head = fh.read(HEAD_BYTES)
        return cls(
            origin=str(p),
            head=head,
            size=size,
            encoding=(
                BINARY_ENCODING
                if binary
                else probe_encoding(head, origin=str(p), encoding=encoding)
            ),
            path=p,
        )

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        origin: str = "<bytes>",
        encoding: str | None = None,
        errors: str = "strict",
        limits=None,
        binary: bool = False,
    ) -> Source:
        if limits is not None:
            check_size(len(data), limits, origin=origin)
        if binary:
            return cls(
                origin=origin,
                head=data[:HEAD_BYTES],
                size=len(data),
                encoding=BINARY_ENCODING,
                data=data,
            )
        decoded = decode_bytes(data, origin=origin, encoding=encoding, errors=errors)
        return cls(
            origin=origin,
            head=data[:HEAD_BYTES],
            size=len(data),
            encoding=decoded.encoding,
            data=data,
        )

    def open_binary(self) -> IO[bytes]:
        """The document's raw bytes as a seekable stream.

        Binary formats read their own containers — a zip directory, a Parquet
        footer — and every one of those readers seeks. An in-memory source is
        wrapped rather than written to disk so the two cases behave alike.
        """
        if self.path is None:
            assert self.data is not None
            return io.BytesIO(self.data)
        return open(self.path, "rb")

    def open_text(self, *, errors: str = "strict") -> TextIO:
        """A decoded, newline-untranslated stream over the whole document.

        ``newline=""`` so the adapter sees the file's real line endings — the
        newline policy is applied on the way out, and translating on input as
        well would make a byte-exact claim impossible to honour.
        """
        if self.path is None:
            assert self.data is not None
            return io.StringIO(self.read_text(errors=errors))
        try:
            return open(self.path, encoding=self.encoding, errors=errors, newline="")
        except LookupError as exc:  # pragma: no cover - probe validates the name
            raise DecodeError(f"{self.origin}: unknown encoding {self.encoding!r}") from exc

    def read_text(self, *, errors: str = "strict") -> str:
        """The whole document as one string (materialized adapters only)."""
        if self.data is not None:
            return decode_bytes(
                self.data, origin=self.origin, encoding=self.encoding, errors=errors
            ).text
        assert self.path is not None
        raw = self.path.read_bytes()
        return decode_bytes(
            raw, origin=self.origin, encoding=self.encoding, errors=errors
        ).text


@contextmanager
def reading(origin: str, what: str) -> Iterator[None]:
    """Turn a third-party parser's own failure into a :class:`FormatError`.

    Opening a file is not the only place a container parser fails. A truncated
    Avro file opens fine and raises ``EOFError`` on the third block; a Parquet
    file with a damaged page raises ``ArrowInvalid`` from the middle of a read.
    Left alone those reach the operator as a stack trace through a vendored
    Cython module, which says nothing about which file was bad or what to do.

    Wrapped narrowly, around the parser call and nothing else, so that an
    engine error raised *through* an adapter's ``yield`` is never relabelled as
    a malformed document. ``StopIteration`` and this library's own errors pass
    through untouched — the first because swallowing it inside a generator is a
    ``RuntimeError`` waiting to happen, the second because a size cap that
    already said exactly what was wrong must not be overwritten by a vaguer
    message.
    """
    try:
        yield
    except (StopIteration, FormatError):
        raise
    except Exception as exc:
        raise MalformedDocumentError(
            f"{origin}: {what}: {type(exc).__name__}: {exc}"
        ) from exc


class Adapter(Protocol):
    """Anything the driver can drive."""

    name: str
    fidelity: Fidelity

    def units(self) -> UnitStream:
        """Yield batches, receive their outcomes, write the output."""
        ...  # pragma: no cover - protocol


def batched(units: Iterable[TextUnit], *, max_units: int, max_chars: int) -> Iterator[
    list[TextUnit]
]:
    """Split a unit stream into batches bounded by both count and characters.

    Both bounds are needed: a million one-character cells blow the count
    bound, one 200 MB blob blows the character bound, and either alone lets
    the other through. A group is never split — see :mod:`adapters.driver`.
    """
    batch: list[TextUnit] = []
    chars = 0
    for unit in units:
        starts_group = not batch or unit.group < 0 or unit.group != batch[-1].group
        if batch and starts_group and (len(batch) >= max_units or chars >= max_chars):
            yield batch
            batch, chars = [], 0
        batch.append(unit)
        chars += len(unit.text)
    if batch:
        yield batch


@dataclass
class MaterializedAdapter:
    """Base for formats whose parser has no streaming form.

    Same protocol, whole document in memory. Subclasses implement
    :meth:`collect` and :meth:`emit`; the batching, the send-generator dance
    and the outcome bookkeeping are inherited so a non-streaming format cannot
    accidentally acquire a different contract from a streaming one.
    """

    source: Source
    out: TextIO
    options: RedactOptions
    name: str = field(init=False, default="materialized")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def collect(self) -> Sequence[TextUnit]:
        raise NotImplementedError

    def emit(self, outcomes: Mapping[int, UnitOutcome]) -> None:
        raise NotImplementedError

    def units(self) -> UnitStream:
        collected = self.collect()
        results: dict[int, UnitOutcome] = {}
        opts = self.options
        for batch in batched(
            collected, max_units=opts.batch_units, max_chars=opts.batch_chars
        ):
            for outcome in (yield UnitBatch(tuple(batch))):
                results[outcome.uid] = outcome
        self.emit(results)
