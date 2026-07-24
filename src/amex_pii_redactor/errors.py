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
