# PII Redactor Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the six verified gaps in the completed `amex_pii_redactor` v0.1.0: git baseline, mypy cleanliness, the missing `adapters/` txt-file API, partial card-number recognizers, model-loading tests, and a thread-safety test.

**Architecture:** The library is already built and green (317 tests, F1 gates passing). Every task below is additive or corrective against the existing structure at `/mnt/j/Gliner_onnx/src/amex_pii_redactor/`; none changes public API semantics except Task 3, which adds `Redactor.redact_file`.

**Tech Stack:** Python 3.10+, onnxruntime, tokenizers, numpy; pytest, ruff, mypy (dev). Interpreter: `~/.venvs/gliner_onnx/bin/python` (venv lives on ext4, NOT /mnt/j).

## Global Constraints

- Runtime deps stay exactly: `onnxruntime>=1.17`, `tokenizers>=0.15`, `numpy>=1.24` — nothing new.
- Python floor is 3.10: no `typing.Self`/`StrEnum` outside `TYPE_CHECKING` guards.
- Redacted output may only ever contain registry mask tokens (`<{mask}>` by default); recognizer class names must never leak.
- All test commands use `~/.venvs/gliner_onnx/bin/python -m pytest`; full check is `-q` (fast), `-m model` needs the local model at `gliner-pii-base/`.
- `ruff check src/ scripts/ tests/` must stay clean after every task.
- The 197 MB model directory `gliner-pii-base/` must never be committed to git.

---

### Task 1: Git baseline (.gitignore + initial commit)

**Files:**
- Create: `/mnt/j/Gliner_onnx/.gitignore`

**Interfaces:**
- Consumes: existing repo state (git initialized on `main`, zero commits).
- Produces: a committed baseline all later tasks commit on top of.

- [ ] **Step 1: Write .gitignore**

```gitignore
# model snapshot (197 MB) — distributed out-of-band, never committed
gliner-pii-base/

__pycache__/
*.py[cod]
*.egg-info/
.venv/
.pytest_cache/
.mypy_cache/
.ruff_cache/
dist/
build/
```

- [ ] **Step 2: Verify the model directory is excluded**

Run: `cd /mnt/j/Gliner_onnx && git status --short | head -20`
Expected: `gliner-pii-base/` does NOT appear; `README.md`, `docs/`, `pyproject.toml`, `scripts/`, `src/`, `tests/`, `.gitignore` do.

- [ ] **Step 3: Initial commit**

```bash
cd /mnt/j/Gliner_onnx
git add .gitignore README.md docs/ pyproject.toml scripts/ src/ tests/
git commit -m "feat: amex_pii_redactor v0.1.0 — hybrid pattern+GLiNER ONNX PII redaction library"
```

- [ ] **Step 4: Verify**

Run: `git log --oneline && git status --short`
Expected: one commit; empty status (or only ignored paths).

---

### Task 2: mypy clean + configuration

**Files:**
- Modify: `src/amex_pii_redactor/engine.py` (the `self._pool = None` line in `__init__`, and imports at top)
- Modify: `src/amex_pii_redactor/parallel.py` (`run_batch` body)
- Modify: `pyproject.toml` (add `[tool.mypy]`)

**Interfaces:**
- Consumes: `LazyPool` from `parallel.py` (exists: `LazyPool(config, workers)`, `.workers`, `.executor()`, `.close()`).
- Produces: `Redactor._pool: LazyPool | None` annotation later tasks may rely on.

- [ ] **Step 1: Reproduce the two errors**

Run: `~/.venvs/gliner_onnx/bin/mypy src/amex_pii_redactor --ignore-missing-imports`
Expected: FAIL —
```
src/amex_pii_redactor/parallel.py:87: error: Incompatible types in assignment (expression has type "LazyPool", variable has type "None")
src/amex_pii_redactor/parallel.py:89: error: "None" has no attribute "executor"
```

- [ ] **Step 2: Annotate the pool attribute in engine.py**

In `src/amex_pii_redactor/engine.py`, the `TYPE_CHECKING` block already exists; extend it and the attribute:

```python
if TYPE_CHECKING:  # typing.Self needs 3.11+; annotations are lazy (PEP 563)
    from typing import Self

    from .parallel import LazyPool
```

and in `__init__` replace `self._pool = None          # lazy process pool (batch API)` with:

```python
        self._pool: LazyPool | None = None  # lazy process pool (batch API)
```

- [ ] **Step 3: Verify mypy is clean**

Run: `~/.venvs/gliner_onnx/bin/mypy src/amex_pii_redactor --ignore-missing-imports`
Expected: `Success: no issues found in 46 source files` (count may differ after Task 3).

- [ ] **Step 4: Pin the config in pyproject.toml**

Append to `pyproject.toml`:

```toml
[tool.mypy]
python_version = "3.10"
ignore_missing_imports = true
warn_unused_ignores = true
```

- [ ] **Step 5: Full check + commit**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/ -q -m "not model and not slow" && ~/.venvs/gliner_onnx/bin/ruff check src/ scripts/ tests/ && ~/.venvs/gliner_onnx/bin/mypy src/amex_pii_redactor`
Expected: 300 passed; ruff clean; mypy clean.

```bash
git add src/amex_pii_redactor/engine.py pyproject.toml
git commit -m "fix: type Redactor._pool as LazyPool | None; add mypy config"
```

---

### Task 3: adapters package + Redactor.redact_file for .txt

**Files:**
- Create: `src/amex_pii_redactor/adapters/__init__.py`
- Create: `src/amex_pii_redactor/adapters/text.py`
- Modify: `src/amex_pii_redactor/engine.py` (add `redact_file` method after `redact_batch`)
- Test: `tests/integration/test_adapters.py`

**Interfaces:**
- Consumes: `Redactor.redact(text: str) -> RedactionResult` (exists).
- Produces: `redact_text_file(redactor, path, *, output_path=None, encoding="utf-8", errors="strict") -> RedactionResult` in `adapters.text`, and `Redactor.redact_file(path, *, output_path=None, encoding="utf-8", errors="strict") -> RedactionResult`. `RedactionResult` is unchanged.

- [ ] **Step 1: Write the failing tests**

```python
# tests/integration/test_adapters.py
"""Tests for the .txt file adapter (v1 file-format seam)."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        yield r


def test_redact_file_returns_result(redactor, tmp_path):
    src = tmp_path / "note.txt"
    src.write_text("ssn 123-45-6789 on file", encoding="utf-8")
    result = redactor.redact_file(src)
    assert result.redacted_text == "ssn <SSN> on file"
    assert result.findings[0].sde_id == "SDE_11"


def test_redact_file_writes_output_path(redactor, tmp_path):
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("email a@b.io thanks", encoding="utf-8")
    redactor.redact_file(src, output_path=dst)
    assert dst.read_text(encoding="utf-8") == "email <EMAIL_ADDRESS> thanks"
    # input file untouched
    assert src.read_text(encoding="utf-8") == "email a@b.io thanks"


def test_redact_file_unicode_content(redactor, tmp_path):
    src = tmp_path / "u.txt"
    src.write_text("café — ssn １２３-45-6789 🎉", encoding="utf-8")
    result = redactor.redact_file(src)
    assert "<SSN>" in result.redacted_text
    assert result.redacted_text.startswith("café — ")


def test_redact_file_encoding_and_errors_kwargs(redactor, tmp_path):
    src = tmp_path / "latin.txt"
    src.write_bytes("ssn 123-45-6789 café".encode("latin-1"))
    result = redactor.redact_file(src, encoding="latin-1")
    assert "<SSN>" in result.redacted_text
    # bad bytes with errors="replace" must not raise
    src.write_bytes(b"ssn 123-45-6789 \xff\xfe")
    result2 = redactor.redact_file(src, encoding="utf-8", errors="replace")
    assert "<SSN>" in result2.redacted_text


def test_redact_file_missing_raises(redactor, tmp_path):
    with pytest.raises(FileNotFoundError):
        redactor.redact_file(tmp_path / "nope.txt")


def test_redact_file_empty(redactor, tmp_path):
    src = tmp_path / "empty.txt"
    src.write_text("", encoding="utf-8")
    result = redactor.redact_file(src)
    assert result.redacted_text == ""
    assert result.findings == ()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/integration/test_adapters.py -q`
Expected: FAIL — `AttributeError: 'Redactor' object has no attribute 'redact_file'`

- [ ] **Step 3: Implement the adapter**

```python
# src/amex_pii_redactor/adapters/text.py
"""Plain-text (.txt) adapter — the v1 file-format seam.

Future formats (csv, json, docx, ...) get their own module here exposing the
same shape: read -> Redactor.redact -> optionally write.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..result import RedactionResult

if TYPE_CHECKING:
    from ..engine import Redactor


def redact_text_file(
    redactor: "Redactor",
    path: str | Path,
    *,
    output_path: str | Path | None = None,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> RedactionResult:
    """Redact a plain-text file; optionally write the redacted text out.

    The input file is never modified. Finding offsets index the decoded
    text exactly as read (``encoding``/``errors`` are the caller's contract
    for what that text is).
    """
    text = Path(path).read_text(encoding=encoding, errors=errors)
    result = redactor.redact(text)
    if output_path is not None:
        Path(output_path).write_text(
            result.redacted_text, encoding=encoding, errors=errors
        )
    return result
```

```python
# src/amex_pii_redactor/adapters/__init__.py
"""File-format adapters (v1: plain text)."""
from .text import redact_text_file

__all__ = ["redact_text_file"]
```

In `src/amex_pii_redactor/engine.py`, add after the `redact_batch` method:

```python
    def redact_file(
        self,
        path,
        *,
        output_path=None,
        encoding: str = "utf-8",
        errors: str = "strict",
    ) -> RedactionResult:
        """Redact a plain-text file (see adapters.text.redact_text_file)."""
        from .adapters.text import redact_text_file

        return redact_text_file(
            self, path, output_path=output_path, encoding=encoding, errors=errors
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/integration/test_adapters.py -q`
Expected: 6 passed

- [ ] **Step 5: Full check + commit**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/ -q -m "not model and not slow" && ~/.venvs/gliner_onnx/bin/ruff check src/ tests/ && ~/.venvs/gliner_onnx/bin/mypy src/amex_pii_redactor`
Expected: all green.

```bash
git add src/amex_pii_redactor/adapters/ src/amex_pii_redactor/engine.py tests/integration/test_adapters.py
git commit -m "feat: adapters package with redact_file for plain-text files"
```

---

### Task 4: Partial card-number recognizers (SDE_01 / SDE_03)

**Files:**
- Modify: `src/amex_pii_redactor/recognizers/global_/payment_card.py` (append two classes)
- Modify: `src/amex_pii_redactor/recognizers/global_/__init__.py` (import + register in `build()`)
- Test: `tests/functional/test_recognizers.py` (append tests)

**Interfaces:**
- Consumes: `PatternRecognizer(sde_id, patterns, match_group=...)` and `PatternDef(regex, base_score, flags)` from `recognizers/base.py` (exist).
- Produces: `AmexPartialPanRecognizer` (SDE_01) and `OtherPartialPanRecognizer` (SDE_03), registered in `global_.build()`.

The catalog defines SDE_01/SDE_03 as "Account number (Full/**Partial**/Scrambled)". Full numbers are covered; this adds "ending in NNNN" disclosures. Brand words decide the SDE; a brandless "card ending in 1234" maps to SDE_01 (Amex-first enterprise default — both are P1/PCI/PAN, so risk treatment is identical either way; the mapping choice is documented in the class docstring).

- [ ] **Step 1: Write the failing tests** (append to `tests/functional/test_recognizers.py`)

```python
def test_amex_partial_pan():
    from amex_pii_redactor.recognizers.global_ import AmexPartialPanRecognizer

    r = AmexPartialPanRecognizer()
    assert spans(r, "Amex card ending in 10005 was charged") == ["10005"]
    assert spans(r, "american express ending in 1005") == ["1005"]
    assert spans(r, "card ending in 4444") == ["4444"]  # brandless -> Amex default
    assert spans(r, "the code 10005 alone") == []


def test_other_partial_pan():
    from amex_pii_redactor.recognizers.global_ import OtherPartialPanRecognizer

    r = OtherPartialPanRecognizer()
    assert spans(r, "Visa ending in 4242 declined") == ["4242"]
    assert spans(r, "mastercard, last four: 4444") == ["4444"]
    assert spans(r, "discover card ends in 1117") == ["1117"]
    assert spans(r, "story ending in tears") == []
```

- [ ] **Step 2: Run to verify failure**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/functional/test_recognizers.py -q -k partial_pan`
Expected: FAIL — `ImportError: cannot import name 'AmexPartialPanRecognizer'`

- [ ] **Step 3: Implement** (append to `payment_card.py`)

```python
_PARTIAL_TAIL = (
    r"[^\n\d]{0,24}?"
    r"(?:ending in|ends in|last (?:four|4|5)(?: digits)?)"
    r"\s*[:\-]?\s*"
    r"(\d{4,5})(?!\d)"
)


class AmexPartialPanRecognizer(PatternRecognizer):
    """SDE_01: partial Amex PAN disclosures ("Amex ending in 10005").

    A brandless "card ending in NNNN" also lands here: this is an
    Amex-enterprise library and SDE_01/SDE_03 share risk treatment
    (P1, PCI, PAN), so the default only affects the mask label.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_01",
            [
                PatternDef(
                    r"(?:amex|american express)" + _PARTIAL_TAIL, 0.85, re.IGNORECASE
                ),
                PatternDef(
                    r"(?<![a-z])card(?! type)" + _PARTIAL_TAIL, 0.75, re.IGNORECASE
                ),
            ],
            match_group=1,
        )


class OtherPartialPanRecognizer(PatternRecognizer):
    """SDE_03: partial other-network PAN disclosures ("Visa ending in 4242")."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_03",
            [
                PatternDef(
                    r"(?:visa|master\s?card|discover|jcb)(?:\s+card)?" + _PARTIAL_TAIL,
                    0.85,
                    re.IGNORECASE,
                ),
            ],
            match_group=1,
        )
```

In `global_/__init__.py`, extend the `payment_card` import block with
`AmexPartialPanRecognizer, OtherPartialPanRecognizer` and add
`AmexPartialPanRecognizer(),` and `OtherPartialPanRecognizer(),` to the list
in `build()` (right after `OtherPanRecognizer(),`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/functional/test_recognizers.py -q`
Expected: all pass (66+). Note the overlap case "Visa ending in 4242" also
produces an SDE_01 candidate from the brandless pattern only when the word
"card" appears — the resolver keeps one non-overlapping winner either way;
if both fire on the same span the higher score (brand-specific 0.85) wins.

- [ ] **Step 5: Full check + commit**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/ -q -m "not model and not slow" && ~/.venvs/gliner_onnx/bin/ruff check src/ tests/`
Expected: all green (adversarial `test_near_misses_ignored` still passes — "ticket id 12345" has no "ending in" phrase).

```bash
git add src/amex_pii_redactor/recognizers/global_/ tests/functional/test_recognizers.py
git commit -m "feat: partial card-number recognizers (SDE_01/SDE_03 'ending in NNNN')"
```

---

### Task 5: Model-loading edge tests (ModelNotFoundError, model_cache_dir)

**Files:**
- Test: `tests/unit/test_ml_session.py` (new)

**Interfaces:**
- Consumes: `resolve_model_files(config) -> tuple[Path, Path]` and `_cached_copy(src, dst) -> Path` from `ml/session.py` (exist); `ModelNotFoundError` from `errors.py`.
- Produces: nothing new — pure test coverage.

- [ ] **Step 1: Write the tests**

```python
# tests/unit/test_ml_session.py
"""Unit tests for model file resolution and caching (no ONNX session)."""
from __future__ import annotations

import pytest

from amex_pii_redactor import ModelNotFoundError, RedactorConfig
from amex_pii_redactor.ml.session import _cached_copy, resolve_model_files


def test_missing_model_dir_raises(tmp_path):
    cfg = RedactorConfig(model_dir=str(tmp_path / "nowhere"))
    with pytest.raises(ModelNotFoundError, match="AMEX_PII_MODEL_DIR"):
        resolve_model_files(cfg)


def test_partial_model_dir_raises(tmp_path):
    # tokenizer present but weights missing must still raise
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    cfg = RedactorConfig(model_dir=str(tmp_path))
    with pytest.raises(ModelNotFoundError):
        resolve_model_files(cfg)


def _fake_model_dir(tmp_path):
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model_quint8.onnx").write_bytes(b"weights-bytes")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return tmp_path


def test_resolve_without_cache_returns_source_paths(tmp_path):
    d = _fake_model_dir(tmp_path)
    cfg = RedactorConfig(model_dir=str(d))
    onnx_path, tok_path = resolve_model_files(cfg)
    assert onnx_path == d / "onnx" / "model_quint8.onnx"
    assert tok_path == d / "tokenizer.json"


def test_resolve_with_cache_copies_once(tmp_path):
    src_dir = tmp_path / "src_dir"
    src_dir.mkdir()
    d = _fake_model_dir(src_dir)
    cache = tmp_path / "cache"
    cfg = RedactorConfig(model_dir=str(d), model_cache_dir=str(cache))
    onnx_path, tok_path = resolve_model_files(cfg)
    assert onnx_path == cache / "model_quint8.onnx"
    assert onnx_path.read_bytes() == b"weights-bytes"
    first_mtime = onnx_path.stat().st_mtime_ns
    # second resolve: same size -> no re-copy
    onnx_path2, _ = resolve_model_files(cfg)
    assert onnx_path2.stat().st_mtime_ns == first_mtime


def test_cached_copy_recopies_on_size_mismatch(tmp_path):
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(b"aaaa")
    _cached_copy(src, dst)
    src.write_bytes(b"bbbbbb")  # different size
    out = _cached_copy(src, dst)
    assert out.read_bytes() == b"bbbbbb"
```

- [ ] **Step 2: Run the tests**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/unit/test_ml_session.py -q`
Expected: 6 passed — these test existing behavior; a failure means a real
bug in `session.py`, which must be fixed (not the test weakened).

- [ ] **Step 3: Commit**

```bash
git add tests/unit/test_ml_session.py
git commit -m "test: cover ModelNotFoundError and model_cache_dir copy semantics"
```

---

### Task 6: Thread-safety test for a shared Redactor

**Files:**
- Test: `tests/integration/test_thread_safety.py` (new)

**Interfaces:**
- Consumes: `Redactor.redact` / `Redactor.analyze` (exist). The engine docstring promises: "a single Redactor may be shared across threads".
- Produces: test coverage backing that promise.

- [ ] **Step 1: Write the test**

```python
# tests/integration/test_thread_safety.py
"""A shared Redactor must be safe and deterministic across threads."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

DOCS = [
    "ssn 123-45-6789 on record",
    "email jane_doe4@corpmail.io thanks",
    "call (555) 867-5309 now",
    "card 3782 822463 10005 charged",
    "from ip 10.20.30.40 today",
]


def test_shared_redactor_across_threads_pattern_only():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        expected = [r.redact(d).redacted_text for d in DOCS]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(20):  # 20 rounds x 5 docs across 8 threads
                results = list(pool.map(lambda d: r.redact(d).redacted_text, DOCS))
                assert results == expected


@pytest.mark.model
def test_shared_redactor_across_threads_with_ml(model_dir):
    with Redactor(RedactorConfig(model_dir=str(model_dir))) as r:
        expected = [r.redact(d).redacted_text for d in DOCS]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda d: r.redact(d).redacted_text, DOCS * 4))
            assert results == expected * 4
```

- [ ] **Step 2: Run**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/integration/test_thread_safety.py -q`
Expected: 2 passed (or 1 passed + 1 skipped without the model). If the ML
variant fails or deadlocks, the bug is in `engine._ml_pool` submission from
multiple caller threads — the single ML worker thread serializes predicts,
so a failure here means shared-state corruption in `GlinerOnnxModel` and
must be investigated, not skipped.

- [ ] **Step 3: Full suite + commit**

Run: `~/.venvs/gliner_onnx/bin/python -m pytest tests/ -q 2>&1 | tail -2`
Expected: 331+ passed (317 + ~14 new across Tasks 3-6).

```bash
git add tests/integration/test_thread_safety.py
git commit -m "test: verify shared Redactor is thread-safe and deterministic"
```

---

## Future improvements (explicitly NOT in this plan — YAGNI until asked)

- **ML latency:** fp16/fp32 model variant download + config switch; running window batches through parallel ORT sessions; IO binding. Today: ~60–130 ms per 464-token window (quantized, CPU).
- **ML recall:** the 12-doc ML corpus is thin; expand with public synthetic PII sets, then re-calibrate `ML_DEFAULT_THRESHOLDS` (known miss: one person name at default threshold).
- **Unicode confusables:** replace the curated 68-entry table with a generated module from Unicode `confusables.txt` (keep zero runtime deps by generating at build time).
- **Streaming API** for inputs too large to hold in memory (chunked redact with cross-chunk overlap, like the ML windowing).
- **More file formats:** csv/json-aware adapters (redact values, not keys), then docx/pdf — each as its own `adapters/` module.
- **More regions:** `regions/uk/`, `regions/in/` etc. — the folder structure and `get_region_recognizers` seam are ready.
- **CI:** GitHub Actions running `pytest -m "not model"` + ruff + mypy once the repo has a remote; model-marked tests need a cached model artifact.
- **Telemetry hooks:** optional callback for per-SDE finding counts (never raw values) for enterprise audit dashboards.
