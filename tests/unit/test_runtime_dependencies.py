"""The runtime dependency set is exactly three, and importing proves it.

Format support is where a dependency set goes to die: every new format wants
its own parser, each one is "just a small library", and eventually a bare
`import amex_pii_redactor` needs pyarrow. These tests fail the moment that
starts happening, in the two ways it can happen — a declared dependency, and
an accidental module-level import of an optional one.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

SRC = Path(__file__).resolve().parents[2] / "src" / "amex_pii_redactor"
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

RUNTIME_DEPENDENCIES = {"onnxruntime", "tokenizers", "numpy"}

#: Everything an extra can pull in. None of it may be imported at module scope.
#: `cryptography` is the first entry here that is not a format parser — it backs
#: `MaskMode.ENCRYPT` — and it is held to exactly the same rule: a redaction
#: that does not encrypt must not need it installed.
OPTIONAL_MODULES = {
    "yaml",
    "openpyxl",
    "xlrd",
    "pyarrow",
    "fastavro",
    "charset_normalizer",
    "pandas",
    "lxml",
    "defusedxml",
    "bs4",
    "chardet",
    "cryptography",
}

#: Build-time-only tooling, used by `scripts/quantize_export.py` to produce a
#: model artifact. Unlike an extra, there is no lazy-import escape hatch for
#: these: an extra is a feature a user may opt into, whereas quantizing a model
#: is something that happens once on a build machine and never in a redaction.
#: A `pip install amex-pii-redactor` does not get `onnx`, so an import of it
#: anywhere under src/ is an ImportError in production, not a slow path.
BUILD_TIME_MODULES = {"onnx", "onnxruntime.quantization", "onnxruntime.transformers"}


def _project() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_runtime_dependencies_are_exactly_the_three():
    declared = {
        d.split(">")[0].split("=")[0].split("[")[0].strip()
        for d in _project()["dependencies"]
    }
    assert declared == RUNTIME_DEPENDENCIES


def test_every_extra_a_spec_names_exists_in_pyproject():
    from amex_pii_redactor.adapters import registry
    from amex_pii_redactor.adapters.extras import EXTRAS

    declared = set(_project()["optional-dependencies"])
    assert set(EXTRAS) <= declared
    for spec in registry.SPECS:
        if spec.extra is not None:
            assert spec.extra in declared, spec.name


def test_the_aggregate_formats_extra_covers_every_other_one():
    """`pip install [formats]` has to mean all of them, or the docs lie."""
    extras = _project()["optional-dependencies"]
    aggregate = {d.split(">")[0].split("=")[0].strip() for d in extras["formats"]}
    for name, requirements in extras.items():
        if name in ("dev", "formats"):
            continue
        for req in requirements:
            assert req.split(">")[0].split("=")[0].strip() in aggregate, name


def _module_level_imports(path: Path) -> set[str]:
    """Imports that actually run when the module is imported.

    Descends into module-scope `try`/`if` blocks — a `try: import pyarrow` is
    still an import at import time — but not into `if TYPE_CHECKING:`, which
    never executes, and not into function or class bodies, which is exactly
    where an optional dependency is supposed to live.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
            elif isinstance(node, ast.If):
                if not _is_type_checking(node.test):
                    visit(node.body)
                visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body)
                visit(node.orelse)
                for handler in node.handlers:
                    visit(handler.body)

    visit(tree.body)
    return names


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


@pytest.mark.parametrize(
    "module", sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py"))
)
def test_no_module_imports_an_optional_dependency_at_import_time(module):
    imported = _module_level_imports(SRC / module)
    assert not (imported & OPTIONAL_MODULES), (
        f"{module} imports {imported & OPTIONAL_MODULES} at module scope; "
        f"optional dependencies must be imported inside the function that "
        f"uses them so a bare install still imports"
    )


def _all_imports(path: Path) -> set[str]:
    """Every imported module name anywhere in the file, dotted and undotted.

    Deliberately not restricted to module scope, unlike `_module_level_imports`.
    The lazy-import-inside-a-function trick is what makes an *optional* module
    acceptable; for a build-time module there is no acceptable place at all, so
    the whole tree is searched and both `onnxruntime` and
    `onnxruntime.quantization` are reported for the latter.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    # `import a.b.c` also makes `a` and `a.b` imported; match on any prefix.
    return {".".join(n.split(".")[:i + 1]) for n in names for i in range(n.count(".") + 1)}


@pytest.mark.parametrize(
    "module", sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py"))
)
def test_no_module_imports_build_time_tooling_anywhere(module):
    """Not even lazily. `onnx` is not installed by a production install.

    This is the guard on `scripts/quantize_export.py`: quantization tooling is
    allowed to exist in the repo, but the moment any of it is imported from
    under src/ the library stops installing from its three dependencies.
    """
    found = _all_imports(SRC / module) & BUILD_TIME_MODULES
    assert not found, (
        f"{module} imports build-time-only {sorted(found)}; that code belongs "
        f"in scripts/, which is not shipped and not importable at runtime"
    )


@pytest.mark.parametrize(
    "source",
    [
        "import onnx",
        "import onnx.helper",
        "from onnx import helper",
        "from onnxruntime.quantization import quantize_static",
        "import onnxruntime.quantization",
        "def f():\n    import onnx\n",           # lazy is still forbidden
        "try:\n    import onnx\nexcept ImportError:\n    onnx = None\n",
        "class C:\n    def m(self):\n        from onnx import load\n",
        "if True:\n    from onnxruntime.transformers.float16 import x\n",
    ],
)
def test_the_build_time_guard_actually_catches_a_violation(tmp_path, source):
    """A guard that cannot fail is not a guard.

    Every spelling below is a real way the quantization tooling could drift
    back into the library, including the lazy-import form that is *legal* for
    an optional extra -- which is the whole reason this needs its own test
    rather than reusing the OPTIONAL_MODULES machinery.
    """
    probe = tmp_path / "violation.py"
    probe.write_text(source, encoding="utf-8")
    assert _all_imports(probe) & BUILD_TIME_MODULES, source


def test_a_plain_onnxruntime_import_is_not_mistaken_for_the_quantizer():
    """`import onnxruntime` is the runtime dependency and must stay allowed."""
    assert not (_all_imports(SRC / "ml" / "session.py") & BUILD_TIME_MODULES)


def test_the_quantization_scripts_are_not_inside_the_package():
    """The tooling has to live somewhere that never ends up on an import path."""
    for name in ("quantize_export.py", "quant_eval.py", "quant_bench.py"):
        assert (PYPROJECT.parent / "scripts" / name).is_file(), name
        assert not list(SRC.rglob(name)), f"{name} must not live under src/"


def test_the_registry_imports_nothing_outside_the_standard_library():
    """It must be able to *list* twenty formats without paying for any."""
    imported = _module_level_imports(SRC / "adapters" / "registry.py")
    assert imported <= set(sys.stdlib_module_names), imported


def test_importing_the_package_pulls_in_no_optional_dependency():
    """In a subprocess: another test importing yaml first would mask this."""
    probe = (
        "import sys;"
        "import amex_pii_redactor;"
        "from amex_pii_redactor.adapters import registry, redact;"
        "registry.describe();"
        f"leaked = {sorted(OPTIONAL_MODULES)!r};"
        "print(sorted(m for m in leaked if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(SRC.parents[0])},
    )
    assert out.stdout.strip() == "[]", out.stdout


#: Refuses to import any optional module, so a bare install is simulated on a
#: developer machine that has every extra installed. Without this the promise
#: is only ever tested where it cannot fail.
_BARE_INSTALL = """
import sys

class Blocker:
    def find_module(self, name, path=None):
        return self.find_spec(name, path)
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{name} is not installed (simulated bare install)")
        return None

BLOCKED = %(blocked)r
sys.meta_path.insert(0, Blocker())
for name in list(sys.modules):
    if name.split(".")[0] in BLOCKED:
        del sys.modules[name]
"""


def _bare_install(body: str) -> str:
    return (_BARE_INSTALL % {"blocked": sorted(OPTIONAL_MODULES)}) + body


def _run_bare(body: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", _bare_install(body)],
        capture_output=True,
        text=True,
        # Not check=True: the whole point is to report *what* the bare install
        # printed to stderr when it failed, and CalledProcessError swallows it.
        check=False,
        env={**os.environ, "PYTHONPATH": str(SRC.parents[0])},
    )
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def test_the_library_still_redacts_text_with_only_the_three_core_deps():
    """The promise, exercised rather than inferred from an import.

    Importing cleanly and *working* are different claims, and the second is
    the one a bare install cares about. Every optional module is blocked at
    the import system, so this fails on a machine that has them all — which is
    every machine that has run the format suites once, and therefore the only
    place the promise could quietly stop being true.
    """
    body = (
        "from amex_pii_redactor import RedactorConfig\n"
        "from amex_pii_redactor.engine import Redactor\n"
        "with Redactor(RedactorConfig.pattern_only()) as r:\n"
        "    print(r.redact('ssn 123-45-6789').redacted_text)\n"
    )
    assert _run_bare(body).strip() == "ssn <SSN>"


def test_a_csv_file_still_redacts_with_only_the_three_core_deps():
    """csv, tsv, json, jsonl, xml, html and text declare no extra, so the
    adapter path has to work on a bare install too — and the adapter path is
    where an optional import is most tempting to write."""
    body = (
        "import tempfile, pathlib, warnings\n"
        "from amex_pii_redactor import RedactorConfig\n"
        "from amex_pii_redactor.engine import Redactor\n"
        "d = pathlib.Path(tempfile.mkdtemp())\n"
        "(d / 'c.csv').write_text('name,ssn\\nSarah,123-45-6789\\n')\n"
        "with Redactor(RedactorConfig.pattern_only()) as r:\n"
        "    print(r.redact_file(d / 'c.csv').redacted_text.strip())\n"
    )
    assert _run_bare(body).strip().endswith("Sarah,<SSN>")


def test_redact_any_routes_text_with_only_the_three_core_deps():
    """The new front door imports the dataframe module for its frame check, so
    it is exactly the kind of thing that drags pandas into a bare install."""
    body = (
        "from amex_pii_redactor import RedactorConfig, redact_any\n"
        "from amex_pii_redactor.engine import Redactor\n"
        "with Redactor(RedactorConfig.pattern_only()) as r:\n"
        "    print(redact_any(r, 'ssn 123-45-6789').redacted_text)\n"
    )
    assert _run_bare(body).strip() == "ssn <SSN>"


def test_a_dataframe_without_pandas_names_the_extra():
    """And the failure an operator without the extra actually sees."""
    body = (
        "from amex_pii_redactor.adapters import registry\n"
        "from amex_pii_redactor.adapters.options import RedactOptions\n"
        "from amex_pii_redactor.errors import MissingExtraError\n"
        "spec = registry.get('dataframe')\n"
        "assert not spec.installed\n"
        "try:\n"
        "    spec.build(None, None, RedactOptions())\n"
        "except MissingExtraError as exc:\n"
        "    print('OK' if '[dataframe]' in str(exc) else str(exc))\n"
    )
    assert _run_bare(body).strip() == "OK"


def test_the_new_mask_modes_still_work_with_only_the_three_core_deps():
    """Three of the four new modes need no extra at all, and one does.

    The tempting shortcut when adding `cryptography` is a module-scope import
    in `crypto.py`, which would take `hash`, `surrogate` and `partial` down
    with `encrypt` on a bare install — and take `import amex_pii_redactor` with
    them, since `masking` imports `crypto`.
    """
    body = (
        "from amex_pii_redactor import RedactorConfig\n"
        "from amex_pii_redactor.engine import Redactor\n"
        "from amex_pii_redactor.masking import MaskMode, MaskPolicy\n"
        "for policy in (MaskPolicy(mode=MaskMode.PARTIAL),\n"
        "               MaskPolicy(mode=MaskMode.HASH, salt=b'salt'),\n"
        "               MaskPolicy(mode=MaskMode.SURROGATE, key=b'key')):\n"
        "    with Redactor(RedactorConfig.pattern_only(mask=policy)) as r:\n"
        "        out = r.redact('ssn 123-45-6789').redacted_text\n"
        "        assert '123-45-6789' not in out, out\n"
        "print('ok')\n"
    )
    assert _run_bare(body).strip() == "ok"


def test_the_encrypt_mode_without_cryptography_names_the_pip_command():
    """The failure an operator without the extra actually sees."""
    body = (
        "from amex_pii_redactor.errors import MissingExtraError\n"
        "from amex_pii_redactor.masking import MaskMode, MaskPolicy\n"
        "from amex_pii_redactor.result import DetectionSource, Finding\n"
        "f = Finding(sde_id='SDE_11', mask='SSN', start=0, end=11, score=1.0,\n"
        "            source=DetectionSource.PATTERN, matched_text='123-45-6789')\n"
        "try:\n"
        "    MaskPolicy(mode=MaskMode.ENCRYPT, key=b'k').render(f)\n"
        "except MissingExtraError as exc:\n"
        "    print('OK' if \"pip install 'amex-pii-redactor[crypto]'\" in str(exc)"
        " else str(exc))\n"
    )
    assert _run_bare(body).strip() == "OK"


def test_the_bare_install_simulation_actually_blocks_something():
    """A guard that cannot fail is not a guard."""
    body = (
        "try:\n"
        "    import pandas\n"
        "except ImportError as exc:\n"
        "    print('blocked')\n"
    )
    assert _run_bare(body).strip() == "blocked"
