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


class UnsafeDocumentError(FormatError):
    """The document uses a construct we refuse to process.

    DTDs, entity declarations and unbounded nesting are refused rather than
    parsed: an expansion bomb turns a 1 KB input into gigabytes of text.
    """
