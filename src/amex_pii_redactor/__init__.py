"""amex_pii_redactor: enterprise PII redaction driven by the Amex SDE catalog.

Typical use::

    from amex_pii_redactor import Redactor

    with Redactor() as r:
        result = r.redact("call John at 555-867-5309, SSN 123-45-6789")
        print(result.redacted_text)
        print(r.redact_dataframe(frame).redacted_frame)
"""
from .catalog import SDE, AxpClass, Category, Risk, SdeClass, all_sdes, detectable_sdes, get_sde
from .config import RedactorConfig
from .cores import CoreBudget, CoreBudgetClamped
from .errors import (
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
    "RedactOptions": "amex_pii_redactor.adapters.options",
    "ReportOptions": "amex_pii_redactor.adapters.options",
    "TypedWriteBack": "amex_pii_redactor.adapters.dataframe",
    "redact_dataframe": "amex_pii_redactor.adapters.redact",
}

__all__ = [
    "SDE",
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
    "detectable_sdes",
    "get_sde",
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
