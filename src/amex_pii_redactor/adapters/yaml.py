"""YAML — string values only, key paths as context, scalars kept verbatim.

Shares the JSON adapter's walk, slots and write-back wholesale: a YAML document
loads into the same dicts, lists and scalars, so **keys are never scanned** and
the key path becomes the value's `fieldctx` for exactly the same reasons
(`docs/formats.md`, the `json` section). What YAML adds is its own typing, and
that is where the two formats stop being the same problem.

**YAML 1.1 implicit typing rewrites the digits this library exists to find.**
`aba: 021000021` loads as *octal* `4456465`. Two things go wrong at once: the
value is no longer text, so nothing scans it, and re-serializing writes
`4456465` back into the file. Leading-zero digit runs are exactly how people
write routing numbers, account numbers and zero-padded identifiers. So int,
float and timestamp scalars are constructed as :class:`_RawScalar` — the source
text, tagged with the type YAML resolved it to. They are scanned as strings,
and if nothing is found they are emitted **verbatim in their original style**,
so the document round-trips character for character and re-reads as the same
int, float or date. This is a deliberate divergence from the JSON adapter,
where a number really is a number and there is no source text to preserve.

**Multi-document streams are streamed.** `safe_load_all` is lazy, so a stream
of 10,000 documents holds one document and one batch, not the file. A single
document is still materialized — no YAML parser can do better, and a
half-parsed document cannot be re-serialized.

Fidelity is **semantic**, and two things it does not preserve are worth saying
out loud because they are silent otherwise:

* **Merge keys are expanded.** `<<: *defaults` is flattened by the parser
  before this adapter sees anything; the merged keys come back written out.
* **Aliases survive only where the redaction leaves them shared.** Two sites of
  one anchored scalar sit under different key paths and can get different
  answers from ambient context, so a redacted site gets its own value and the
  anchor expands. Forcing one site's answer onto the other could leak.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

from ..errors import MalformedDocumentError, UnsafeDocumentError
from .base import Fidelity, Source, TextUnit, UnitBatch, UnitOutcome, UnitStream
from .extras import require
from .io.newline import dominant_newline
from .json import apply_outcomes, walk

if TYPE_CHECKING:
    from .json import Slot
    from .options import RedactOptions

#: Emitter line width. PyYAML folds plain scalars at 80 columns by default;
#: folding is lossless (the break re-reads as the space it replaced) but it
#: turns a redaction of one value into a reflow of the whole file.
EMIT_WIDTH = 1 << 20

#: Scalar tags whose *source text* is kept rather than the constructed value.
#: Each one is a type YAML infers from digits, and inferring it both hides the
#: digits from every recognizer and rewrites them on the way out.
PRESERVED_TAGS = (
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
)

#: Tags this adapter refuses. A `!!set` is a Python `set` and a `!!omap` is a
#: list of tuples: the walk cannot address a value inside either, so it would
#: skip them in silence and report a clean run over an unredacted file.
#: Refusing names the construct; skipping names nothing.
REFUSED_TAGS = {
    "tag:yaml.org,2002:set": "!!set",
    "tag:yaml.org,2002:omap": "!!omap",
    "tag:yaml.org,2002:pairs": "!!pairs",
}

_MERGE_TAG = "tag:yaml.org,2002:merge"


class _RawScalar(str):
    """A scalar carried as the characters the author typed, plus its YAML tag.

    A `str` subclass so the existing walk scans it with no special case, and so
    a redaction simply replaces it with an ordinary `str`. ``tag`` is what lets
    the emitter write it back in its original style: plain `021000021` under
    the int tag, not the quoted `'021000021'` that a bare string would become.
    """

    __slots__ = ("tag",)

    tag: str

    # PYI034 wants `Self`; that is 3.11+ and the floor here is 3.10.
    def __new__(cls, text: str, tag: str) -> _RawScalar:  # noqa: PYI034
        self = super().__new__(cls, text)
        self.tag = tag
        return self


@dataclass
class YamlAdapter:
    """Document-streaming YAML. One unit per non-empty scalar value."""

    source: Source
    out: TextIO
    options: RedactOptions
    name: str = field(init=False, default="yaml")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def units(self) -> UnitStream:
        yaml = require("yaml", extra="yaml", fmt="yaml")
        loader, dumper = _loader(yaml), _dumper(yaml)
        opts = self.options
        emit = {
            "Dumper": dumper,
            "default_flow_style": False,
            "allow_unicode": True,
            "sort_keys": False,
            "width": EMIT_WIDTH,
            "line_break": self._line_break(),
        }
        # An input that opened with `---` keeps it; a stream's second and
        # further documents need one whether the first had it or not.
        marker = _opens_with_marker(self.source.head)
        uid = 0
        index = 0

        with self.source.open_text(errors=opts.errors) as fh:
            pending: list[_Doc] = []
            units: list[TextUnit] = []
            chars = 0
            try:
                documents = yaml.load_all(fh, Loader=loader)
                for index, document in enumerate(documents):
                    entry = _Doc(index=index, document=document)
                    pending.append(entry)
                    before = len(units)
                    uid = walk(
                        document,
                        units=units,
                        slots=entry.slots,
                        options=opts,
                        origin=self.source.origin,
                        address_prefix=f"document {index + 1}" if index else "",
                        uid=uid,
                    )
                    chars += sum(len(u.text) for u in units[before:])
                    if len(units) >= opts.batch_units or chars >= opts.batch_chars:
                        # Always on a document boundary: a document is written
                        # whole or not at all, and PyYAML has no way to emit
                        # half of one.
                        yield from self._flush(pending, units, yaml, emit, marker)
                        pending, units, chars = [], [], 0
            except yaml.YAMLError as exc:
                raise MalformedDocumentError(
                    f"{self.source.origin}: not valid YAML "
                    f"(document {index + 1}): {exc}"
                ) from exc
            if pending:
                yield from self._flush(pending, units, yaml, emit, marker)

    def _flush(
        self,
        documents: list[_Doc],
        units: list[TextUnit],
        yaml: Any,
        emit: dict[str, Any],
        marker: bool,
    ) -> UnitStream:
        """Scan one batch of documents, then write them; never both at once."""
        outcomes: Sequence[UnitOutcome] = yield UnitBatch(tuple(units))
        # Only *changed* values are written back. An untouched `_RawScalar`
        # must keep its identity, or `021000021` returns as the quoted string
        # `'021000021'` and the document no longer round-trips.
        changed = {o.uid: o for o in outcomes if o.changed}
        for entry in documents:
            entry.document = apply_outcomes(entry.document, entry.slots, changed)
            yaml.dump(
                entry.document,
                self.out,
                explicit_start=marker or entry.index > 0,
                **emit,
            )

    def _line_break(self) -> str:
        """The file's own line ending, not PyYAML's unconditional ``\\n``.

        A semantic claim does not extend to rewriting every line of a CRLF
        file because one value in it was redacted.
        """
        try:
            sample = self.source.head.decode(self.source.encoding, "ignore")
        except LookupError:  # pragma: no cover - probe validated the name
            return "\n"
        return dominant_newline(sample, default="\n")


@dataclass
class _Doc:
    """One document of a stream: its tree, and where its redactions go back."""

    index: int
    document: Any
    slots: list[Slot] = field(default_factory=list)


# ------------------------------------------------------------ loader/dumper


def _loader(yaml: Any) -> type:
    """A `SafeLoader` subclass — never `yaml.Loader`, at any call site.

    `yaml.load` with the default loader constructs arbitrary Python objects
    from a tag in the document, which is remote code execution on an untrusted
    file. Everything here derives from :class:`yaml.SafeLoader`, so
    `!!python/object/apply` is refused exactly as `safe_load` refuses it; the
    subclass exists only to add constructors, never to remove one.
    """

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node: Any, deep: bool = False) -> Any:
            _reject_duplicate_keys(node)
            return super().construct_mapping(node, deep=deep)

    def preserve(loader: Any, node: Any) -> _RawScalar:
        return _RawScalar(node.value, node.tag)

    for tag in PRESERVED_TAGS:
        Loader.add_constructor(tag, preserve)

    def refuse(loader: Any, node: Any) -> Any:
        raise UnsafeDocumentError(
            f"line {node.start_mark.line + 1}: {REFUSED_TAGS[node.tag]} holds "
            f"its values somewhere a redaction cannot be written back "
            f"(a Python set or tuple). Refused rather than walked past: "
            f"skipping it would report a clean run over values nothing scanned."
        )

    for tag in REFUSED_TAGS:
        Loader.add_constructor(tag, refuse)
    return Loader


def _dumper(yaml: Any) -> type:
    """A `SafeDumper` that writes a preserved scalar back as it arrived."""

    class Dumper(yaml.SafeDumper):
        pass

    def represent(dumper: Any, data: _RawScalar) -> Any:
        # style="" is plain. The emitter falls back to a quoted style if plain
        # would not re-read as this text, so "verbatim" can never become
        # "invalid".
        return dumper.represent_scalar(data.tag, str(data), style="")

    Dumper.add_representer(_RawScalar, represent)
    return Dumper


def _reject_duplicate_keys(node: Any) -> None:
    """Refuse a mapping that names the same key twice.

    PyYAML keeps the last and drops the rest without a word, so a document
    with two `ssn:` keys silently loses one on the way out — a redaction run
    that deletes data is worse than one that refuses. Merge keys are skipped:
    a `<<` legitimately supplies a key that an explicit one then overrides,
    and that is the merge working, not a duplicate.
    """
    seen: set[tuple[str, str]] = set()
    for key_node, _value in node.value:
        tag = getattr(key_node, "tag", "")
        if tag == _MERGE_TAG or not hasattr(key_node, "value"):
            continue
        value = key_node.value
        if not isinstance(value, str):
            continue
        marker = (tag, value)
        if marker in seen:
            raise MalformedDocumentError(
                f"line {key_node.start_mark.line + 1}: duplicate key {value!r}. "
                f"PyYAML keeps the last one and drops the others silently, so "
                f"redacting this file would delete data as well as secrets."
            )
        seen.add(marker)


def _opens_with_marker(head: bytes) -> bool:
    """Whether the stream's first document declared itself with ``---``."""
    for raw in head.split(b"\n"):
        line = raw.strip()
        if not line or line.startswith((b"#", b"%")):
            continue
        return line == b"---" or line.startswith(b"--- ")
    return False
