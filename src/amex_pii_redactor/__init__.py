"""amex_pii_redactor: enterprise PII redaction driven by the Amex SDE catalog.

The recommended way in is :func:`redact_any`, which takes a path, raw bytes, a
file-like object, a pandas ``DataFrame`` or plain text and routes it to the
right machinery::

    from amex_pii_redactor import redact_any

    print(redact_any("customers.csv").report.summary())
    print(redact_any("call John, SSN 123-45-6789").redacted_text)
    print(redact_any(dataframe, mask="fill").redacted_frame)

``redactor=`` is optional — omitted, a cached default is used, and
:func:`close_default_redactor` releases it. ``mask=`` picks the redaction style
for one call. Both are documented on :func:`redact_any`.

It refuses rather than guesses where a `str` could be either a filename or the
text itself; ``kind="text"`` and ``kind="path"`` settle it explicitly.
"""
from .catalog import SDE, AxpClass, Category, Risk, SdeClass, all_sdes, detectable_sdes, get_sde
from .config import RedactorConfig
from .cores import CoreBudget, CoreBudgetClamped
from .errors import (
    AmbiguousInputError,
    ConfigError,
    EmptyInputError,
    InputTooLargeError,
    ModelNotFoundError,
    RedactorError,
    TypedColumnError,
    UnsupportedInputError,
)
from .masking import MaskMode, MaskPolicy
from .result import DetectionSource, Finding, RedactionResult

__version__ = "0.2.0"

#: Exported lazily so that `import amex_pii_redactor` still costs nothing:
#: name -> the module it lives in. The adapter package pulls in the registry
#: and the report machinery, which the catalog-only user has no use for.
_LAZY = {
    "Redactor": "amex_pii_redactor.engine",
    "FileRedactionResult": "amex_pii_redactor.adapters.driver",
    "FindingsReport": "amex_pii_redactor.adapters.report",
    "InputKind": "amex_pii_redactor.adapters.route",
    "RedactOptions": "amex_pii_redactor.adapters.options",
    "ReportOptions": "amex_pii_redactor.adapters.options",
    "TypedWriteBack": "amex_pii_redactor.adapters.dataframe",
    "close_default_redactor": "amex_pii_redactor.adapters.route",
    "default_redactor": "amex_pii_redactor.adapters.route",
    "redact_any": "amex_pii_redactor.adapters.route",
    "redact_dataframe": "amex_pii_redactor.adapters.redact",
}

__all__ = [
    "SDE",
    "AmbiguousInputError",
    "AxpClass",
    "Category",
    "ConfigError",
    "CoreBudget",
    "CoreBudgetClamped",
    "DetectionSource",
    "EmptyInputError",
    "FileRedactionResult",
    "Finding",
    "FindingsReport",
    "InputKind",
    "InputTooLargeError",
    "MaskMode",
    "MaskPolicy",
    "ModelNotFoundError",
    "RedactOptions",
    "RedactionResult",
    "Redactor",
    "RedactorConfig",
    "RedactorError",
    "ReportOptions",
    "Risk",
    "SdeClass",
    "TypedColumnError",
    "TypedWriteBack",
    "UnsupportedInputError",
    "__version__",
    "all_sdes",
    "close_default_redactor",
    "default_redactor",
    "detectable_sdes",
    "get_sde",
    "redact_any",
    "redact_dataframe",
]


def __getattr__(name: str):  # lazy: engine pulls in numpy/onnxruntime machinery
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    # `redact_dataframe` is spelled `redact_frame` inside the adapters, where
    # "frame" is unambiguous; at the package root it sits beside `redact_any`
    # and a reader has to be told which kind of frame.
    attr = "redact_frame" if name == "redact_dataframe" else name
    return getattr(import_module(target), attr)
