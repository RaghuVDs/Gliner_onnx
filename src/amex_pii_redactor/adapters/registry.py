"""Which adapter reads this file — and the refusal to guess when unsure.

Dispatch order is explicit ``format=`` -> extension -> magic bytes -> textual
sniff -> entry points. The interesting rule is what happens when two of those
disagree.

**Extension vs magic bytes is an error, not a preference.** An `.xlsx` renamed
to `.csv` parses perfectly as CSV: every zip byte becomes a "row", no row looks
like PII, the run finishes green with zero findings, and the operator ships an
unredacted spreadsheet. Nothing downstream can detect that. So a disagreement
raises :class:`FormatMismatchError` and ``trust_extension=True`` is the only
way past it.

This module imports nothing outside the standard library and nothing from a
format module: it answers "is the `xlsx` extra installed?" with
:func:`importlib.util.find_spec`, so listing twenty formats costs no imports.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import (
    AdapterUnavailableError,
    FormatMismatchError,
    MissingExtraError,
    UnknownFormatError,
)
from .base import Fidelity
from .extras import EXTRAS, have

if TYPE_CHECKING:
    from .base import Adapter, Source
    from .options import RedactOptions


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """Everything dispatch needs to know about one format."""

    name: str
    extensions: tuple[str, ...]
    media_types: tuple[str, ...] = ()
    magic: tuple[bytes, ...] = ()
    """Leading byte signatures that positively identify this format."""
    extra: str | None = None
    """The optional-dependency group this format needs, if any."""
    modules: tuple[str, ...] = ()
    """Modules that must be importable for ``extra`` to count as installed."""
    factory: str = ""
    """``"package.module:ClassName"``, imported on use and never before."""
    fidelity: Fidelity = Fidelity.SEMANTIC
    streaming: bool = False
    binary: bool = False
    """The document is a binary container, so it gets a bytes sink and no
    encoding probe. Probing a zip archive for a text encoding answers
    "undecodable" to a question nobody asked."""
    read_only: bool = False
    """This format can be analyzed and reported on but not written back —
    there is no writer for it. Output needs ``RedactOptions.convert_to``."""

    @property
    def installed(self) -> bool:
        return self.extra is None or have(self.modules)

    def build(self, source: Source, out: Any, options: RedactOptions) -> Adapter:
        if not self.installed:
            assert self.extra is not None
            raise MissingExtraError(
                f"{self.name} support needs the optional '{self.extra}' extra "
                f"(module{'s' if len(self.modules) > 1 else ''} "
                f"{', '.join(repr(m) for m in self.modules)}): {EXTRAS[self.extra]}"
            )
        cls = self.load()
        adapter: Adapter = cls(source=source, out=out, options=options)
        return adapter

    def load(self) -> type:
        """Import the factory class, or say which half of the promise broke.

        The extras gate above answers "can the operator fix this?"; this one
        answers "did this build ship the adapter at all?". They are different
        failures and were not always distinguishable: a spec whose extra *is*
        installed used to fall straight through to ``import_module`` and
        surface ``ModuleNotFoundError: amex_pii_redactor.adapters.yaml`` — an
        internal path, no suggested action, and nothing saying the file was
        never written. Every declared format now fails as a
        :class:`FormatError` whatever is missing.
        """
        module_name, _, attr = self.factory.partition(":")
        if not module_name or not attr:
            raise AdapterUnavailableError(
                f"format {self.name!r} declares no adapter factory "
                f"(factory={self.factory!r}). This is a defect in this build of "
                f"amex-pii-redactor, not something an install can fix."
            )
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                # The adapter module exists and its *own* import failed. That
                # is a different bug and must not be relabelled as "format not
                # implemented", which would send the reader to the wrong file.
                raise
            raise AdapterUnavailableError(
                f"format {self.name!r} is declared in the adapter registry but "
                f"module {module_name!r} does not exist, so nothing can read it. "
                f"This is a defect in this build of amex-pii-redactor, not "
                f"something an install can fix; use format= to pick a format "
                f"that is implemented, or report it."
            ) from exc
        try:
            cls = getattr(module, attr)
        except AttributeError as exc:
            raise AdapterUnavailableError(
                f"format {self.name!r} names factory {self.factory!r} but "
                f"{module_name!r} has no {attr!r}. This is a defect in this "
                f"build of amex-pii-redactor, not something an install can fix."
            ) from exc
        if not isinstance(cls, type):
            raise AdapterUnavailableError(
                f"format {self.name!r} names factory {self.factory!r}, which is "
                f"{type(cls).__name__} and not a class"
            )
        return cls


_PKG = "amex_pii_redactor.adapters"

#: Every format the library knows about, installed or not.
#:
#: The not-installed entries are here on purpose: without them a `.parquet`
#: file falls through to "unknown format", which tells an operator nothing,
#: instead of "install the arrow extra", which tells them everything.
SPECS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        name="text",
        extensions=(".txt", ".text", ".log", ".md"),
        media_types=("text/plain",),
        factory=f"{_PKG}.text:TextAdapter",
        fidelity=Fidelity.BYTE_EXACT,
    ),
    AdapterSpec(
        # No extensions: a fixed-width table wears `.txt` like any other text
        # file, so it is never dispatched by name. The `text` adapter sniffs
        # for it and hands over only when the alignment is unambiguous;
        # `format="fixedwidth"` is how a caller says "I know, do it anyway".
        name="fixedwidth",
        extensions=(),
        factory=f"{_PKG}.fixedwidth:FixedWidthAdapter",
        fidelity=Fidelity.SEMANTIC,
    ),
    AdapterSpec(
        name="csv",
        extensions=(".csv",),
        media_types=("text/csv",),
        factory=f"{_PKG}.csv:CsvAdapter",
        fidelity=Fidelity.SEMANTIC,
        streaming=True,
    ),
    AdapterSpec(
        name="tsv",
        extensions=(".tsv", ".tab"),
        media_types=("text/tab-separated-values",),
        factory=f"{_PKG}.csv:TsvAdapter",
        fidelity=Fidelity.SEMANTIC,
        streaming=True,
    ),
    AdapterSpec(
        name="json",
        extensions=(".json",),
        media_types=("application/json",),
        factory=f"{_PKG}.json:JsonAdapter",
        fidelity=Fidelity.SEMANTIC,
    ),
    AdapterSpec(
        name="jsonl",
        extensions=(".jsonl", ".ndjson"),
        media_types=("application/x-ndjson",),
        factory=f"{_PKG}.json:JsonLinesAdapter",
        fidelity=Fidelity.SEMANTIC,
        streaming=True,
    ),
    AdapterSpec(
        name="xml",
        extensions=(".xml",),
        media_types=("application/xml", "text/xml"),
        factory=f"{_PKG}.xml:XmlAdapter",
        fidelity=Fidelity.SEMANTIC,
    ),
    AdapterSpec(
        name="html",
        extensions=(".html", ".htm", ".xhtml"),
        media_types=("text/html",),
        factory=f"{_PKG}.html:HtmlAdapter",
        fidelity=Fidelity.BYTE_EXACT,
    ),
    # --- declared, not implemented here: a separate task owns these. The
    # entries exist so dispatch names the right extra instead of shrugging.
    AdapterSpec(
        name="yaml",
        extensions=(".yaml", ".yml"),
        media_types=("application/yaml",),
        extra="yaml",
        modules=("yaml",),
        factory=f"{_PKG}.yaml:YamlAdapter",
    ),
    AdapterSpec(
        name="xlsx",
        extensions=(".xlsx", ".xlsm"),
        media_types=(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        magic=(b"PK\x03\x04",),
        extra="xlsx",
        modules=("openpyxl",),
        factory=f"{_PKG}.xlsx:XlsxAdapter",
        binary=True,
    ),
    AdapterSpec(
        name="xls",
        extensions=(".xls",),
        media_types=("application/vnd.ms-excel",),
        magic=(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",),
        extra="xls",
        modules=("xlrd",),
        factory=f"{_PKG}.xls:XlsAdapter",
        binary=True,
        read_only=True,
    ),
    AdapterSpec(
        name="parquet",
        extensions=(".parquet",),
        magic=(b"PAR1",),
        extra="arrow",
        modules=("pyarrow",),
        factory=f"{_PKG}.parquet:ParquetAdapter",
        binary=True,
        streaming=True,
    ),
    AdapterSpec(
        name="orc",
        extensions=(".orc",),
        magic=(b"ORC",),
        extra="arrow",
        modules=("pyarrow",),
        factory=f"{_PKG}.orc:OrcAdapter",
        binary=True,
        streaming=True,
    ),
    AdapterSpec(
        name="avro",
        extensions=(".avro",),
        magic=(b"Obj\x01",),
        extra="avro",
        modules=("fastavro",),
        factory=f"{_PKG}.avro:AvroAdapter",
        binary=True,
        streaming=True,
    ),
    AdapterSpec(
        # No extensions, no magic, no media type: a dataframe is never on
        # disk, so nothing here can ever be reached by dispatching over a
        # file. It is registered so that `format="dataframe"` resolves, so
        # `describe()` lists it beside the formats that *are* files, and above
        # all so the missing-extra gate answers "install the dataframe extra"
        # in the one voice every other format uses. `redact_frame` is the
        # entry point; `redact_any` routes a frame to it.
        name="dataframe",
        extensions=(),
        extra="dataframe",
        modules=("pandas",),
        factory=f"{_PKG}.dataframe:DataFrameAdapter",
        fidelity=Fidelity.SEMANTIC,
    ),
)

#: Signatures that identify a *binary container* whatever the extension says.
#: Only formats whose magic is unambiguous belong here — this table is what
#: turns "a .csv that is really a zip" into an error.
_MAGIC: tuple[tuple[bytes, str], ...] = tuple(
    (sig, spec.name) for spec in SPECS for sig in spec.magic
)

#: Binary signatures we have no adapter for at all, recognised only so the
#: mismatch error can name what the file actually is.
_FOREIGN_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "pdf"),
    (b"\x1f\x8b", "gzip"),
    (b"BZh", "bzip2"),
    (b"\xfd7zXZ\x00", "xz"),
    (b"SQLite format 3\x00", "sqlite"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
)

_BY_NAME = {spec.name: spec for spec in SPECS}
_BY_EXTENSION = {ext: spec for spec in SPECS for ext in spec.extensions}
_BY_MEDIA = {mt: spec for spec in SPECS for mt in spec.media_types}

#: Third-party adapters register here.
ENTRY_POINT_GROUP = "amex_pii_redactor.adapters"


def get(name: str) -> AdapterSpec:
    """The spec registered under ``name``."""
    spec = _BY_NAME.get(name) or _entry_point_spec(name)
    if spec is None:
        known = ", ".join(sorted(_BY_NAME))
        raise UnknownFormatError(f"unknown format {name!r}; known formats: {known}")
    return spec


def claims_extension(suffix: str) -> bool:
    """Whether some declared format claims this file extension.

    Read by :func:`route.looks_like_path` to tell a filename from a sentence.
    It has to come from the registry rather than from a list in that module,
    because the two would drift and the direction of the drift is one-sided: a
    new format whose extension nobody added here makes `"export.orc"` read as
    prose, which is the leak this whole path exists to prevent.
    """
    return bool(suffix) and suffix.lower() in _BY_EXTENSION


def identify_magic(head: bytes) -> str | None:
    """The format the leading bytes declare, if any."""
    for sig, name in _MAGIC:
        if head.startswith(sig):
            return name
    for sig, name in _FOREIGN_MAGIC:
        if head.startswith(sig):
            return name
    return None


def sniff_text(head: bytes) -> str | None:
    """A best-effort format for content with no extension and no magic.

    Only shapes that are unambiguous in the first non-blank characters. CSV is
    deliberately absent: "has commas" is true of far too much prose, and
    guessing CSV for a text file silently changes what gets scanned.
    """
    sample = head[:4096].lstrip(b"\xef\xbb\xbf \t\r\n")
    if not sample:
        return None
    lowered = sample[:512].lower()
    if lowered.startswith(b"<?xml"):
        return "xml"
    if lowered.startswith((b"<!doctype html", b"<html")):
        return "html"
    if sample[:1] in (b"{", b"["):
        return "json"
    if sample[:1] == b"<":
        return "xml"
    return None


def resolve(
    *,
    path: str | Path | None = None,
    head: bytes = b"",
    fmt: str | None = None,
    media_type: str | None = None,
    trust_extension: bool = False,
) -> AdapterSpec:
    """Pick the adapter for this input, or refuse.

    The refusal cases are the point of the function: an unknown format, and a
    file whose extension and content disagree.
    """
    if fmt is not None:
        return get(fmt)

    by_extension: AdapterSpec | None = None
    suffix = Path(path).suffix.lower() if path is not None else ""
    if suffix:
        by_extension = _BY_EXTENSION.get(suffix)

    actual = identify_magic(head)
    if by_extension is not None:
        if actual is not None and actual != by_extension.name and not trust_extension:
            raise FormatMismatchError(
                f"{path}: extension says {by_extension.name!r} but the content's "
                f"magic bytes say {actual!r}. Refusing to parse it as "
                f"{by_extension.name!r}: doing so yields garbage units, zero "
                f"findings and a green run — an undetectable whole-file leak. "
                f"Pass trust_extension=True to override, or format= to be explicit."
            )
        return by_extension

    if media_type is not None:
        spec = _BY_MEDIA.get(media_type.split(";")[0].strip().lower())
        if spec is not None:
            return spec

    if actual is not None:
        spec = _BY_NAME.get(actual)
        if spec is not None:
            return spec
        raise UnknownFormatError(
            f"{path or '<bytes>'}: content is {actual!r}, which this library "
            f"has no adapter for"
        )

    sniffed = sniff_text(head)
    if sniffed is not None:
        return _BY_NAME[sniffed]

    entry = _entry_point_spec(suffix.lstrip(".")) if suffix else None
    if entry is not None:
        return entry

    if suffix:
        raise UnknownFormatError(
            f"{path}: no adapter for extension {suffix!r}; known extensions: "
            f"{', '.join(sorted(_BY_EXTENSION))}"
        )
    return _BY_NAME["text"]


def _entry_point_spec(name: str) -> AdapterSpec | None:
    """A third-party adapter registered under the entry-point group."""
    from importlib.metadata import entry_points

    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name == name:
            spec = ep.load()
            if isinstance(spec, AdapterSpec):
                return spec
            raise UnknownFormatError(
                f"entry point {ep.name!r} in group {ENTRY_POINT_GROUP!r} loaded "
                f"{type(spec).__name__}, expected AdapterSpec"
            )
    return None


def describe() -> Sequence[tuple[str, str, str, bool]]:
    """``(name, extensions, fidelity, installed)`` for every known format."""
    return [
        (s.name, " ".join(s.extensions), s.fidelity.value, s.installed) for s in SPECS
    ]


#: Kept so `from .registry import *` cannot pull in the format modules.
__all__ = [
    "ENTRY_POINT_GROUP",
    "SPECS",
    "AdapterSpec",
    "claims_extension",
    "describe",
    "get",
    "identify_magic",
    "resolve",
    "sniff_text",
]
