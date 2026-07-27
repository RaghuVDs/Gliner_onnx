"""The entry points that turn an input into a redacted output plus a report.

The order of operations is the security-relevant part: cap the size, identify
the format, *then* decide the encoding, *then* let an adapter see the bytes.
Each step refuses rather than guesses, because every one of these guesses has
the same failure signature — a run that completes, reports nothing, and leaves
the file unredacted.

Format before encoding specifically: probing a zip archive for a text encoding
answers "undecodable" when the useful answer is "this is not a CSV".

Three sources, one machine. :func:`redact_path` reads a file, :func:`redact_bytes`
reads a document already in memory, and :func:`redact_frame` reads a dataframe.
They differ only in how the :class:`Source` and the :class:`AdapterSpec` are
obtained; from there they share :func:`_run`, so a sink guarantee or a newline
policy cannot come to mean one thing for a path and another for bytes.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from ..errors import EmptyInputError, ReadOnlyFormatError, UnsupportedInputError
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
    spec = _maybe_fixedwidth(spec, source, options)
    return _run(redactor, source, spec, options, output_path=output_path)


def redact_bytes(
    redactor: Redactor,
    data: bytes,
    *,
    filename: str | Path | None = None,
    output_path: str | Path | None = None,
    options: RedactOptions = DEFAULT_OPTIONS,
    media_type: str | None = None,
) -> FileRedactionResult:
    """Redact a document already in memory.

    ``filename`` is a *hint*, not a path: nothing is opened, and the file need
    not exist. It exists because bytes carry no extension, and an extension is
    the only thing that separates a `.csv` from a `.tsv` — two formats with
    identical magic bytes and different delimiters. It is still checked against
    the content: bytes that declare themselves a zip under the name `x.csv`
    raise :class:`FormatMismatchError` exactly as the file would, because the
    reason for that refusal (a zip parses as CSV, finds nothing, and ships) has
    nothing to do with where the bytes came from.
    """
    origin = str(filename) if filename is not None else "<bytes>"
    check_size(len(data), options.limits, origin=origin)
    spec = registry.resolve(
        path=filename,
        head=data[:HEAD_BYTES],
        fmt=options.format,
        media_type=media_type,
        trust_extension=options.trust_extension,
    )
    source = Source.from_bytes(
        data,
        origin=origin,
        encoding=options.encoding,
        errors=options.errors,
        limits=options.limits,
        binary=spec.binary,
    )
    spec = _maybe_fixedwidth(spec, source, options)
    return _run(redactor, source, spec, options, output_path=output_path)


def redact_frame(
    redactor: Redactor,
    frame: Any,
    *,
    options: RedactOptions = DEFAULT_OPTIONS,
) -> FileRedactionResult:
    """Redact an in-memory dataframe; the redacted frame is ``redacted_frame``.

    The input frame is never modified, and a column nothing was found in comes
    back as the same array it went in as. See :mod:`adapters.dataframe` for
    what happens to a column whose dtype cannot hold a mask.
    """
    from .dataframe import FrameCarrier, describe_frame, frame_source, is_pandas_frame

    if not is_pandas_frame(frame):
        raise UnsupportedInputError(
            f"redact_frame needs a pandas DataFrame; got {describe_frame(frame)}. "
            f"Other dataframe libraries expose a compatible protocol and would "
            f"very likely work, but this library does not test them and will not "
            f"claim support it has not measured — a conversion is where a "
            f"column's type, and therefore whether it is scanned at all, "
            f"changes. Convert explicitly (polars and pyarrow both offer "
            f".to_pandas()) so that conversion is yours."
        )
    if not options.allow_empty_input and not (len(frame.index) and len(frame.columns)):
        raise EmptyInputError(
            f"the dataframe has no cells ({len(frame.index)} rows x "
            f"{len(frame.columns)} columns). Redacting it would report zero "
            f"findings and return successfully, which is indistinguishable "
            f"from a clean pass over real data. Pass "
            f"RedactOptions(allow_empty_input=True) if an empty frame is "
            f"expected here."
        )

    # No sink: a frame is neither a byte stream nor a character stream, so
    # there is no temp-file-then-replace guarantee to make and nothing to
    # collect. The carrier holds the input on the way in and the redacted
    # frame on the way out, and it is only published once `units()` returns —
    # the same "publish on clean exit" rule the collecting sinks follow, so a
    # failure part-way through hands back `None` rather than half a frame.
    carrier = FrameCarrier(source_frame=frame)
    source = frame_source(frame)
    adapter = registry.get("dataframe").build(source, carrier, options)
    result = drive(redactor, adapter, source, options)
    return dataclasses.replace(result, redacted_frame=carrier.frame)


# ------------------------------------------------------------------ shared


def _maybe_fixedwidth(
    spec: registry.AdapterSpec, source: Source, options: RedactOptions
) -> registry.AdapterSpec:
    """Hand a `text` document over to `fixedwidth` when its alignment says so.

    A fixed-width table wears `.txt` like any other text file, so the
    extension cannot tell them apart and nothing before this point has seen
    the bytes. The sniff is deliberately hard to satisfy: guessing wrong
    attributes one column's name to another column's values, and re-cutting a
    document changes which borderline entities the model finds. Prose that
    merely happens to line up stays prose.
    """
    if spec.name == "text" and options.format is None and _is_table(source, options):
        return registry.get("fixedwidth")
    return spec


def _run(
    redactor: Redactor,
    source: Source,
    spec: registry.AdapterSpec,
    options: RedactOptions,
    *,
    output_path: str | Path | None,
) -> FileRedactionResult:
    """Build the sink, build the adapter, drive it, publish the output."""
    # A read-only format writes nothing unless the caller says what to write
    # it as. `binary` then follows the *target*, not the input: converting an
    # .xls to csv needs a text sink even though the input is a binary blob.
    binary = spec.binary
    analyze_only = spec.read_only and options.convert_to is None
    if analyze_only and output_path is not None:
        raise ReadOnlyFormatError(
            f"{source.origin}: the {spec.name!r} format can be read but not "
            f"written — there is no writer for it. Pass convert_to='xlsx' or "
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


def _is_table(source: Source, options: RedactOptions) -> bool:
    """Whether a text document's alignment declares a fixed-width table.

    Judged on the head, like every other content sniff here, with the final
    partial line dropped — a line cut off at 64 KB has a length no real row
    has, which is exactly the input that makes an alignment check lie. The
    adapter re-derives the layout from the whole document and falls back to
    scanning it whole if the full file disagrees.
    """
    from .fixedwidth import sniff

    try:
        text = source.head.decode(source.encoding, "ignore")
    except LookupError:  # pragma: no cover - the probe validated the name
        return False
    if len(source.head) >= HEAD_BYTES:
        cut = text.rfind("\n")
        text = text[: cut + 1] if cut > 0 else ""
    return sniff(text) is not None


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
