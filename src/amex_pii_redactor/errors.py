"""Exception types raised by amex_pii_redactor."""
from __future__ import annotations


class RedactorError(Exception):
    """Base class for all library errors."""


class ConfigError(RedactorError):
    """Invalid RedactorConfig value."""


class ModelNotFoundError(RedactorError):
    """The GLiNER ONNX model or tokenizer files could not be located."""


class InputTooLargeError(RedactorError):
    """Input text exceeds the configured hard size limit."""


class FormatError(RedactorError):
    """Base class for every file-format adapter failure."""


class UnknownFormatError(FormatError):
    """No adapter claims this extension, media type or content."""


class FormatMismatchError(FormatError):
    """The extension and the content disagree about what this file is.

    Raised rather than guessed: reading an `.xlsx` as CSV yields garbage rows,
    zero findings and a green run — a silent whole-file leak.
    """


class DecodeError(FormatError):
    """The bytes could not be decoded losslessly by any candidate encoding.

    Never downgraded to a lossy decode. Mojibake breaks every regex and
    produces a clean-looking zero-finding run, so the file *looks* redacted
    and is not.
    """


class MissingExtraError(FormatError):
    """This format needs an optional dependency that is not installed."""


class ReadOnlyFormatError(FormatError):
    """This format can be read and reported on, but not written back.

    Raised rather than silently writing something else: an operator who asked
    for `book.xls` out and got a file that is not an `.xls` has a broken
    pipeline they will discover downstream, and one who got an empty file has
    a leak they may not discover at all.
    """


class AdapterUnavailableError(FormatError):
    """The registry declares this format but no adapter implements it.

    Distinct from :class:`MissingExtraError`, which the operator can fix with
    a `pip install`. This one is a defect in *this* build — the spec names a
    factory that is not there — and no action the operator takes will help, so
    the message says so rather than surfacing a bare `ModuleNotFoundError`
    naming a private module path.
    """


class MalformedDocumentError(FormatError):
    """The document is not well-formed for its declared format."""


class AmbiguousInputError(FormatError):
    """The front door cannot tell which of two inputs it was handed.

    Raised only by :func:`redact_any`, and only for a `str` that is shaped
    like a filename but names nothing on disk. Both readings are plausible and
    the two wrong answers are not symmetric: reading a filename as text
    redacts twenty characters, reports zero findings, and leaves the whole
    file in the clear — an undetectable leak with a green run. Reading text as
    a filename raises. So the ambiguous case refuses and names both overrides
    rather than picking the cheap one.
    """


class EmptyInputError(FormatError):
    """There was nothing to scan, and that is reported rather than passed.

    A zero-byte file, a dataframe with no cells and a stream already at EOF
    all redact perfectly: no findings, no errors, a result that looks exactly
    like a clean run over real data. When the input was meant to carry
    something, that is the one outcome no downstream check can distinguish
    from success. ``RedactOptions.allow_empty_input`` accepts it deliberately.
    """


class UnsupportedInputError(FormatError):
    """This object is dataframe-shaped (or otherwise structured) but is not a
    type this library has an implementation and tests for.

    Named separately from :class:`UnknownFormatError` because the action is
    different: there is no format to declare and no extra to install, only a
    conversion the caller has to make — and make knowingly, since converting
    is where a value's type, and therefore whether it is scanned at all, can
    change.
    """


class TypedColumnError(FormatError):
    """A finding landed in a column whose dtype cannot hold a mask, and the
    configured write-back policy is to refuse.

    ``<SSN>`` is not an ``int64``. Writing it needs the column retyped;
    keeping the dtype needs the value nulled. Both are losses a caller may
    reasonably decline, so ``frame_typed_writeback="refuse"`` exists — and it
    raises rather than skipping the cell, because skipping it would leave the
    account number in the frame with a report claiming it was found.
    """


class UnsafeDocumentError(FormatError):
    """The document uses a construct we refuse to process.

    DTDs, entity declarations and unbounded nesting are refused rather than
    parsed: an expansion bomb turns a 1 KB input into gigabytes of text.
    """
