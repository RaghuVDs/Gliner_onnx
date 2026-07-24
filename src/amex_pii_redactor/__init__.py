"""amex_pii_redactor: enterprise PII redaction driven by the Amex SDE catalog.

Typical use::

    from amex_pii_redactor import Redactor

    with Redactor() as r:
        result = r.redact("call John at 555-867-5309, SSN 123-45-6789")
        print(result.redacted_text)
"""
from .catalog import SDE, AxpClass, Category, Risk, SdeClass, all_sdes, detectable_sdes, get_sde
from .config import RedactorConfig
from .errors import ConfigError, InputTooLargeError, ModelNotFoundError, RedactorError
from .result import DetectionSource, Finding, RedactionResult

__version__ = "0.1.0"

__all__ = [
    "SDE",
    "AxpClass",
    "Category",
    "ConfigError",
    "DetectionSource",
    "Finding",
    "InputTooLargeError",
    "ModelNotFoundError",
    "RedactionResult",
    "Redactor",
    "RedactorConfig",
    "RedactorError",
    "Risk",
    "SdeClass",
    "__version__",
    "all_sdes",
    "detectable_sdes",
    "get_sde",
]


def __getattr__(name: str):  # lazy: engine pulls in numpy/onnxruntime machinery
    if name == "Redactor":
        from .engine import Redactor

        return Redactor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
