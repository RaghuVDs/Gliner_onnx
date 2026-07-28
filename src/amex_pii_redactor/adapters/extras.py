"""Optional-dependency gate: `find_spec` here, `import` only inside a call.

The library's runtime dependency set is exactly `onnxruntime`, `tokenizers`
and `numpy`. Every format that needs more than the standard library declares
an extra, and the *only* place that extra may be imported is inside the
function that uses it — never at module import time, so
``import amex_pii_redactor`` keeps working on a bare install.
"""
from __future__ import annotations

from importlib.util import find_spec
from types import ModuleType

from ..errors import MissingExtraError

#: extra name -> the pip command that installs it. One table so an error
#: message can never name an extra that `pyproject.toml` does not define.
EXTRAS: dict[str, str] = {
    "yaml": "pip install 'amex-pii-redactor[yaml]'",
    "xlsx": "pip install 'amex-pii-redactor[xlsx]'",
    "xls": "pip install 'amex-pii-redactor[xls]'",
    "arrow": "pip install 'amex-pii-redactor[arrow]'",
    "avro": "pip install 'amex-pii-redactor[avro]'",
    "dataframe": "pip install 'amex-pii-redactor[dataframe]'",
    "charset": "pip install 'amex-pii-redactor[charset]'",
    # Not a format. The `encrypt` mask mode is the only thing that needs it,
    # but the table is the single place an error message may name an extra
    # from, so it lives here rather than growing a second one.
    "crypto": "pip install 'amex-pii-redactor[crypto]'",
    "formats": "pip install 'amex-pii-redactor[formats]'",
}


def find_module(module: str) -> str | None:
    """The module's name if it is importable, else ``None``.

    Uses :func:`importlib.util.find_spec`, which answers the question without
    executing the module — so a registry can list a dozen optional formats
    without paying an import for any of them.
    """
    try:
        return module if find_spec(module) is not None else None
    except (ImportError, ValueError):
        # ValueError: a namespace-package parent with no __spec__.
        return None


def have(modules: tuple[str, ...]) -> bool:
    """Whether every module backing an extra is importable."""
    return all(find_module(m) is not None for m in modules)


def require(module: str, *, extra: str, fmt: str) -> ModuleType:
    """Import ``module`` or raise with the exact command that installs it.

    The failure mode being guarded is a stack trace that says
    ``ModuleNotFoundError: openpyxl`` and leaves the operator to guess which
    extra owns it.
    """
    if extra not in EXTRAS:
        raise KeyError(f"unknown extra {extra!r}; known: {sorted(EXTRAS)}")
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingExtraError(
            f"{fmt} support needs the optional '{extra}' extra "
            f"(module {module!r}): {EXTRAS[extra]}"
        ) from exc
