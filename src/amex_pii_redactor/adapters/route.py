"""`redact_any` — one front door, and the refusal that makes it safe.

A caller with a file uses :func:`redact_path`; one with a document in memory
uses :func:`redact_bytes`; one with text uses ``Redactor.redact``; one with a
dataframe uses :func:`redact_frame`. That is four functions to know before you
can redact anything, and the cost of knowing the wrong one is not a
``TypeError`` — hand a CSV *path* to the text API and it redacts twenty-one
characters, reports zero findings, returns cleanly, and the file it names is
untouched. This module exists so there is one function that cannot be called
wrongly in that direction.

## Detection

``Path`` is a file. ``bytes`` is a document. An object with ``read`` is a
stream. An object with ``columns``/``shape``/``index`` is a dataframe. None of
those four is ambiguous, and each routes to the machinery that already exists.

``str`` is the whole problem.

## The ambiguous `str`

``redact_any(r, "customer_data.csv")`` and ``redact_any(r, "Call Sarah on
555-0100")`` are the same type. The two wrong answers are not the same size:

* **Filename read as text.** Twenty-one characters are scanned, no finding is
  possible, the report says zero, the run is green — and the file is still
  sitting there in the clear. Nothing downstream can tell this apart from a
  file that was genuinely clean. This is the *undetectable* failure, and it is
  the same one :func:`registry.resolve` refuses a wrong-magic file over.
* **Text read as a filename.** ``FileNotFoundError``. Loud, immediate,
  attributable, and fixed by one keyword.

So the rule is asymmetric on purpose:

1. ``kind=`` wins outright. Two words from the caller settle it forever.
2. A `str` that **names an existing file** is that file. Checked *first*,
   before any judgement about shape: a string that reads as prose and also
   names a real file is rare enough to warn about and too dangerous to read
   as prose. Asking about shape first looks like the same rule and is not —
   it routes ``"cvv"`` as text with a file called ``cvv`` sitting right
   there, which is the leak this module exists to close.
3. A `str` that is **shaped like a path and names nothing** is
   :class:`AmbiguousInputError`. Not text — because the overwhelmingly likely
   reading of ``"report.csv"`` is a file, and the overwhelmingly likely reason
   it is missing is a bug in the caller's path handling, which redacting the
   string would hide behind a clean report.
4. Everything else is text.

"Shaped like a path" is deliberately narrow, because rule 3 is a refusal and a
refusal that fires on ordinary prose is a broken function: a single line, no
surrounding whitespace, under 1024 characters, and *either* a suffix that some
adapter claims *or* no whitespace at all plus a directory separator. ``"the
ratio was 1.5"`` has a suffix (``.5``) that no adapter claims. ``"See
/var/tmp/x.csv for details"`` has whitespace and no adapter-claimed suffix at
its end. Both are text, and no keyword is needed to say so.

## The empty inputs

A zero-byte file, an empty frame, a stream at EOF and a directory each get
their own refusal, because each of the first three otherwise produces a
*flawless* run: no findings, no warnings, a result that reads as success. That
is the signature this module is arranged to prevent, so it is refused at the
door rather than reported at the end. ``RedactOptions(allow_empty_input=True)``
accepts it for a caller who really does expect empty batches.

Note that :func:`redact_path` itself keeps its old behaviour on a zero-byte
file — it returns an empty redaction. The stricter bar belongs to the door
that had to *guess* what it was given: it has less information about the
caller's intent than a function that was handed a ``Path`` and asked to read
it, and the extra strictness is what buys back the guess.
"""
from __future__ import annotations

import enum
import os
import warnings
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from ..errors import (
    AmbiguousInputError,
    EmptyInputError,
    UnsupportedInputError,
)
from . import registry
from .dataframe import describe_frame, is_frame, is_pandas_frame
from .options import DEFAULT_OPTIONS, RedactOptions
from .redact import redact_bytes, redact_frame, redact_path

if TYPE_CHECKING:
    from ..engine import Redactor
    from .driver import FileRedactionResult

#: Longest `str` that will even be considered as a path. Every filesystem in
#: use caps a path far below this; a longer string is prose by construction.
MAX_PATH_CHARS = 1024


class InputKind(str, enum.Enum):
    """What :func:`redact_any` was given, or what it was told it was given."""

    AUTO = "auto"
    PATH = "path"
    TEXT = "text"
    BYTES = "bytes"
    STREAM = "stream"
    FRAME = "frame"


class AmbiguousInputWarning(UserWarning):
    """A `str` was routed as a file on the strength of the file existing.

    Warned rather than refused: the string did not look like a path, so the
    caller may well have meant the text — but a file of that exact name is
    there, and reading it is the answer that cannot leak. The result names the
    file it read, so the mistake is visible; this makes it visible sooner.
    """


def redact_any(
    redactor: Redactor,
    source: Any,
    *,
    kind: InputKind | str = InputKind.AUTO,
    filename: str | Path | None = None,
    output_path: str | Path | None = None,
    options: RedactOptions = DEFAULT_OPTIONS,
    media_type: str | None = None,
) -> FileRedactionResult:
    """Redact anything this library can read, and refuse anything it cannot.

    Accepts a filesystem path, raw ``bytes``, a file-like object, a pandas
    ``DataFrame``, and plain text. Always returns a
    :class:`driver.FileRedactionResult` carrying the same
    :class:`report.FindingsReport` every file adapter produces — the redacted
    document is in ``redacted_text``, ``redacted_bytes`` or ``redacted_frame``
    according to what went in.

    ``kind=`` forces the interpretation and is the documented way past the
    ambiguity in both directions: ``kind="text"`` scans a string that looks
    like a filename, ``kind="path"`` opens one that does not.
    """
    declared = InputKind(kind)
    resolved = classify(source) if declared is InputKind.AUTO else declared
    return _dispatch(
        redactor,
        source,
        resolved,
        # A caller who wrote kind="path" has already answered the question the
        # ambiguity warning asks. Warning them anyway is how a warning stops
        # being read, which costs the one case it exists for.
        declared=declared is not InputKind.AUTO,
        filename=filename,
        output_path=output_path,
        options=options,
        media_type=media_type,
    )


def classify(source: Any) -> InputKind:
    """What kind of input this is, or :class:`AmbiguousInputError`.

    Separated from the dispatch so the decision can be tested on its own —
    every branch here is a security decision, and one tested only through a
    redaction is one tested through a lot of machinery that could mask it.
    """
    if isinstance(source, PurePath):
        return InputKind.PATH
    if isinstance(source, (bytes, bytearray, memoryview)):
        return InputKind.BYTES
    if isinstance(source, str):
        return _classify_str(source)
    if hasattr(source, "read"):
        return InputKind.STREAM
    if is_frame(source):
        return InputKind.FRAME
    raise UnsupportedInputError(
        f"redact_any cannot tell what a {type(source).__name__} is. It accepts a "
        f"path (str or Path), raw bytes, a file-like object with .read(), a "
        f"pandas DataFrame, or text. Pass kind= to say which of those this is."
    )


def _classify_str(text: str) -> InputKind:
    """Path or text — the one call in this library that is a genuine guess.

    The order is the whole design, and it is *existence first*. Asking "does
    this look like a path?" first and only then "is it there?" reads as the
    same rule and is not: it routes `"cvv"` as text even when a file called
    `cvv` is sitting in the working directory, which is the leak this module
    exists to close. A file that is there is the strongest evidence available
    and it is checked before any judgement about shape.
    """
    if _could_be_a_name(text) and _is_existing_file(text):
        return InputKind.PATH
    if not looks_like_path(text):
        # Prose. Note that a directory named by prose lands here and is
        # scanned as text, deliberately: this library has no directory input,
        # so "meant a directory" cannot be a leak the way "meant a file" is,
        # and refusing every string that happens to match a folder name would
        # be a refusal on ordinary text for nothing.
        return InputKind.TEXT
    if _is_directory(text):
        raise AmbiguousInputError(
            f"{text!r} is a directory. redact_any redacts one document; a "
            f"directory is a traversal policy — which files, how deep, what to "
            f"do about symlinks — and guessing one would silently skip files "
            f"nobody would notice were skipped. Iterate it yourself and pass "
            f"each path."
        )
    raise AmbiguousInputError(
        f"{text!r} is shaped like a filename but nothing of that name exists. "
        f"Refusing to guess: reading it as text scans {len(text)} characters, "
        f"reports zero findings and returns cleanly, which is exactly what a "
        f"successful redaction of a clean file looks like — so if it really was "
        f"a path, the file ships unredacted and nothing downstream can tell. "
        f"Pass kind='text' to scan the string itself, or kind='path' to get a "
        f"FileNotFoundError naming it."
    )


def _could_be_a_name(text: str) -> bool:
    """Whether it is worth asking the filesystem about this string at all.

    A cheap gate in front of one ``stat``. Multi-line and very long strings
    are excluded because no filesystem holds such a name, and because
    ``Path(...).is_file()`` on a 40 KB string raises ``OSError`` on most
    platforms rather than answering.
    """
    return bool(
        text
        and len(text) <= MAX_PATH_CHARS
        and "\n" not in text
        and "\r" not in text
        and "\x00" not in text
    )


def looks_like_path(text: str) -> bool:
    """Whether a `str` is shaped like a filename rather than like prose.

    Narrow by design: a false positive here becomes a refusal on ordinary
    text, which would make the front door unusable for its commonest input.
    Two shapes qualify, and both are ones prose does not take —

    * an extension **some adapter claims**: `.csv`, `.json`, `.xlsx`. A
      sentence ending "1.5" has a suffix too, and no adapter claims `.5`.
    * a directory separator with **no whitespace anywhere**: `/var/data/x`.
      Prose that mentions a path has spaces around it; a path does not have
      spaces in the middle of it often enough to matter, and when it does the
      caller has `kind="path"`.
    """
    if not _could_be_a_name(text) or text != text.strip():
        return False
    if registry.claims_extension(PurePath(text).suffix):
        return True
    separators = {"/", os.sep, os.altsep or "/"}
    return any(sep in text for sep in separators) and not any(
        ch.isspace() for ch in text
    )


def _is_existing_file(text: str) -> bool:
    try:
        return Path(text).is_file()
    except OSError:  # pragma: no cover - platform-dependent name limits
        return False


def _is_directory(text: str) -> bool:
    try:
        return Path(text).is_dir()
    except OSError:  # pragma: no cover - platform-dependent name limits
        return False


# ------------------------------------------------------------------ routing


def _dispatch(
    redactor: Redactor,
    source: Any,
    kind: InputKind,
    *,
    declared: bool,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    if kind is InputKind.PATH:
        return _route_path(
            redactor, source, declared=declared, output_path=output_path,
            options=options, media_type=media_type,
        )
    if kind is InputKind.FRAME:
        if not is_pandas_frame(source):
            raise UnsupportedInputError(
                f"{describe_frame(source)} presents as a dataframe but this "
                f"library implements and tests only pandas. Convert it "
                f"explicitly — polars and pyarrow both offer .to_pandas() — so "
                f"that the conversion, and what it does to each column's type, "
                f"is a decision you made."
            )
        if output_path is not None:
            # Refused rather than ignored. A frame has no serialization this
            # library owns — csv, parquet and feather are all defensible and
            # all lossy in different places — so writing one would be choosing
            # a format on the caller's behalf. Ignoring the argument is worse
            # still: the call returns cleanly, the report looks right, and no
            # file appears where the pipeline's next step expects one.
            raise UnsupportedInputError(
                f"output_path={output_path!r} was given for a dataframe, which "
                f"has no on-disk form this library picks for you: to_csv, "
                f"to_parquet and to_feather lose different things. Take "
                f"result.redacted_frame and write it yourself, so the format "
                f"and its trade-offs are yours."
            )
        return redact_frame(redactor, source, options=options)
    if kind is InputKind.BYTES:
        return _route_bytes(
            redactor, bytes(source), filename=filename, output_path=output_path,
            options=options, media_type=media_type,
        )
    if kind is InputKind.STREAM:
        return _route_stream(
            redactor, source, filename=filename, output_path=output_path,
            options=options, media_type=media_type,
        )
    return _route_text(
        redactor, source, filename=filename, output_path=output_path,
        options=options, media_type=media_type,
    )


def _route_path(
    redactor: Redactor,
    source: Any,
    *,
    declared: bool = False,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: no such file. redact_any will not fall back to scanning "
            f"the path as text — that reports zero findings and returns "
            f"cleanly, so a mistyped path would look exactly like a clean file."
        )
    if path.is_dir():
        raise AmbiguousInputError(
            f"{path} is a directory, not a document. Iterate it and pass each "
            f"file: which files, how deep and what to do about symlinks are "
            f"decisions this function must not make on your behalf."
        )
    if not options.allow_empty_input and path.stat().st_size == 0:
        raise EmptyInputError(
            f"{path} is zero bytes. Redacting it reports zero findings and "
            f"returns cleanly, which is indistinguishable from a clean pass "
            f"over a real document — and an empty file usually means the step "
            f"that was supposed to write it did not. Pass "
            f"RedactOptions(allow_empty_input=True) if empty is expected."
        )
    if not declared and isinstance(source, str) and not looks_like_path(source):
        warnings.warn(
            f"{source!r} does not look like a filename, but a file of that "
            f"exact name exists and it was redacted as a file. Pass "
            f"kind='text' if you meant the string itself.",
            AmbiguousInputWarning,
            stacklevel=4,
        )
    return redact_path(
        redactor, path, output_path=output_path, options=options,
        media_type=media_type,
    )


def _route_bytes(
    redactor: Redactor,
    data: bytes,
    *,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    if not options.allow_empty_input and not data:
        raise EmptyInputError(
            "zero bytes were passed. There is nothing to scan, and reporting "
            "zero findings over nothing is indistinguishable from reporting "
            "zero findings over a clean document. Pass "
            "RedactOptions(allow_empty_input=True) if empty is expected."
        )
    return redact_bytes(
        redactor, data, filename=filename, output_path=output_path,
        options=options, media_type=media_type,
    )


def _route_stream(
    redactor: Redactor,
    stream: Any,
    *,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    """Read a file-like object, then treat it as the document it holds.

    A stream is **materialized**, and that is stated rather than discovered: a
    file-like object need not be seekable, need not be a file, and offers no
    way to size itself in advance, so none of the streaming adapters' bounded
    reads are available over one. A caller who needs the streaming guarantee
    has a path, and :func:`redact_path` is where the guarantee lives.

    The name comes from ``stream.name`` when there is one, because a
    ``open("customers.csv")`` carries its extension and an extension is the
    only thing separating a `.csv` from a `.tsv`. It is still checked against
    the content, exactly as a real file's would be.
    """
    hint = filename if filename is not None else _stream_name(stream)
    data = stream.read()
    if isinstance(data, str):
        # Already decoded, by whatever the caller opened it with. Encoding it
        # to UTF-8 loses nothing (UTF-8 is total over `str`) and lets the byte
        # path do format dispatch unchanged; `encoding=` is overridden rather
        # than honoured because there is no longer a byte stream for it to
        # describe, and applying it here would re-decode text that is already
        # text.
        options = _already_decoded(options)
        data = data.encode("utf-8")
    elif isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    elif not isinstance(data, bytes):
        raise UnsupportedInputError(
            f"{type(stream).__name__}.read() returned "
            f"{type(data).__name__}; a stream must yield str or bytes."
        )
    if not options.allow_empty_input and not data:
        raise EmptyInputError(
            f"{_origin(hint, stream)}: read() returned nothing — the stream is "
            f"empty or already at EOF. Scanning nothing reports zero findings "
            f"and returns cleanly, which is exactly what a clean document "
            f"reports, so a stream someone forgot to seek(0) would ship "
            f"unredacted. Pass RedactOptions(allow_empty_input=True) if an "
            f"empty stream is expected."
        )
    return redact_bytes(
        redactor, data, filename=hint, output_path=output_path, options=options,
        media_type=media_type,
    )


def _route_text(
    redactor: Redactor,
    text: str,
    *,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    """Scan a string as a document.

    Routed through the byte path rather than through ``Redactor.redact`` so
    that one input type does not get a different result shape, a different
    report, or a different set of format rules from every other one.

    **A bare string is prose, not a document of unknown format.** With no
    ``filename`` and no explicit ``format=``, the `text` adapter is forced
    rather than letting the content sniff run. The sniff fires on a leading
    ``{`` or ``[``, and the strings that start that way are at least as often
    a log line as they are JSON::

        [2024-01-01 10:00:00] INFO ssn 123-45-6789

    which sniffs as JSON, fails to parse, and raises MalformedDocumentError on
    input that was never malformed. Bytes keep the sniff, because bytes came
    from a file or a socket and their format really is unknown; a `str` came
    from a variable. A caller who does have a JSON string says so in one
    keyword — ``filename="x.json"`` or ``format="json"`` — and gets the key
    paths as field context, which is worth having and worth asking for.
    """
    if not options.allow_empty_input and not text:
        raise EmptyInputError(
            "the string is empty. Scanning nothing reports zero findings and "
            "returns cleanly, which is what a clean document also reports. "
            "Pass RedactOptions(allow_empty_input=True) if empty is expected."
        )
    options = _already_decoded(options)
    if filename is None and options.format is None and media_type is None:
        import dataclasses

        options = dataclasses.replace(options, format="text")
    return redact_bytes(
        redactor, text.encode("utf-8"), filename=filename,
        output_path=output_path, options=options, media_type=media_type,
    )


def _already_decoded(options: RedactOptions) -> RedactOptions:
    """Options for input that arrived as `str` and was encoded here.

    The bytes handed to the byte path are UTF-8 because this module just made
    them UTF-8, so the encoding is known rather than detected. A caller's own
    ``encoding=`` described bytes that no longer exist and is left in place
    only because silently discarding a setting is worse than a stated one
    being redundant — the probe honours an explicit encoding, and a caller who
    wrote ``encoding="latin-1"`` next to a `str` has a mistake worth seeing.
    """
    if options.encoding is not None:
        return options
    import dataclasses

    return dataclasses.replace(options, encoding="utf-8")


def _stream_name(stream: Any) -> str | None:
    name = getattr(stream, "name", None)
    return name if isinstance(name, str) and not name.startswith("<") else None


def _origin(hint: str | Path | None, stream: Any) -> str:
    return str(hint) if hint is not None else f"<{type(stream).__name__}>"
