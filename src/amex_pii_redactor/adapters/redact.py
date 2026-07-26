"""The one entry point that turns a path into a redacted file plus a report.

The order of operations is the security-relevant part: cap the size, identify
the format, *then* decide the encoding, *then* let an adapter see the bytes.
Each step refuses rather than guesses, because every one of these guesses has
the same failure signature — a run that completes, reports nothing, and leaves
the file unredacted.

Format before encoding specifically: probing a zip archive for a text encoding
answers "undecodable" when the useful answer is "this is not a CSV".
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from ..errors import ReadOnlyFormatError
from . import registry
from .base import BINARY_ENCODING, HEAD_BYTES, Source
from .driver import FileRedactionResult, drive
from .io.limits import check_size
from .io.newline import NewlinePolicy, NewlineWriter
from .io.sink import (
    AtomicBinarySink,
    AtomicTextSink,
    CollectingBytesSink,
    CollectingSink,
    Sink,
)
from .options import DEFAULT_OPTIONS, RedactOptions

if TYPE_CHECKING:
    from ..engine import Redactor


def redact_path(
    redactor: Redactor,
    path: str | Path,
    *,
    output_path: str | Path | None = None,
    options: RedactOptions = DEFAULT_OPTIONS,
    media_type: str | None = None,
) -> FileRedactionResult:
    """Redact one file of any supported format. The input is never modified."""
    src = Path(path)
    check_size(src.stat().st_size, options.limits, origin=str(src))
    with open(src, "rb") as fh:
        head = fh.read(HEAD_BYTES)

    spec = registry.resolve(
        path=src,
        head=head,
        fmt=options.format,
        media_type=media_type,
        trust_extension=options.trust_extension,
    )
    source = Source.from_path(
        src, encoding=options.encoding, limits=options.limits, binary=spec.binary
    )

    # A read-only format writes nothing unless the caller says what to write
    # it as. `binary` then follows the *target*, not the input: converting an
    # .xls to csv needs a text sink even though the input is a binary blob.
    binary = spec.binary
    analyze_only = spec.read_only and options.convert_to is None
    if analyze_only and output_path is not None:
        raise ReadOnlyFormatError(
            f"{src}: the {spec.name!r} format can be read but not written — "
            f"there is no writer for it. Pass convert_to='xlsx' or "
            f"convert_to='csv' to write the redacted data in a format that "
            f"can be written, or drop output_path to analyze and report only."
        )
    if spec.read_only and options.convert_to is not None:
        binary = registry.get(options.convert_to).binary

    collect = options.collect_output
    if collect is None:
        collect = output_path is None
    if analyze_only:
        # Nothing is written anywhere, so nothing is collected either. An
        # empty string in `redacted_text` would read as "the document was
        # empty", which is the one answer that must not be guessable.
        collect = False
    make = CollectingBytesSink if binary else CollectingSink
    collector = make() if collect and output_path is None else None
    sink: Sink
    if output_path is not None:
        sink = (
            AtomicBinarySink(output_path)
            if binary
            else AtomicTextSink(output_path, encoding=_out_encoding(source, binary))
        )
    else:
        sink = collector if collector is not None else make()

    with sink as raw_out:
        # A newline policy is a statement about text. Applying one to a zip
        # would rewrite 0x0d bytes inside compressed data.
        out = raw_out if binary else _wrap_newlines(raw_out, options.newline)
        adapter = spec.build(source, out, options)
        result = drive(
            redactor,
            adapter,
            source,
            options,
            output_path=str(output_path) if output_path is not None else None,
        )
        if isinstance(out, NewlineWriter):
            out.close()
        document_length = getattr(adapter, "document_length", None)

    return dataclasses.replace(
        result,
        redacted_text=getattr(collector, "text", None),
        redacted_bytes=getattr(collector, "data", None),
        original_length=(
            document_length if document_length is not None else source.size
        ),
    )


def _out_encoding(source: Source, binary: bool) -> str:
    """The encoding a text sink writes in.

    A binary *input* converted to a text output has no input encoding to carry
    over — ``"binary"`` is not a codec — so the conversion writes UTF-8, which
    is the only choice that cannot lose a character the workbook held.
    """
    if binary or source.encoding == BINARY_ENCODING:
        return "utf-8"
    return source.encoding


def _wrap_newlines(stream: Any, policy: NewlinePolicy) -> TextIO:
    """Apply the output newline policy as bytes are written, not afterwards.

    PRESERVE returns the stream untouched — a byte-exact adapter must not have
    its output rewritten by a layer that thinks it is being helpful.
    """
    if policy is NewlinePolicy.PRESERVE:
        return stream
    return NewlineWriter(stream, policy)  # type: ignore[return-value]
