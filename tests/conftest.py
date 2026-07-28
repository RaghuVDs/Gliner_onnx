"""Shared fixtures: model-dir discovery, @pytest.mark.model gating, and the
document set every differential ("old path == new path") test runs over."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("AMEX_PII_MODEL_DIR", REPO_ROOT / "gliner-pii-base"))
FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: Every labeled corpus, not only the four the F1 floors are stated over.
#: A differential test asks "did this change any answer anywhere", which is a
#: broader question than "did the gated numbers move" — the four frozen corpora
#: cover 11 SDEs between them, while these ten reach every recognizer and the
#: multi-window and tabular shapes the frozen four have none of.
CORPORA = (
    "corpus_structured.jsonl",
    "corpus_messy.jsonl",
    "corpus_ocr.jsonl",
    "corpus_ml.jsonl",
    "corpus_coverage.jsonl",
    "corpus_tabular.jsonl",
    "corpus_negatives.jsonl",
    "corpus_checksum_fail.jsonl",
    "corpus_ocr_hard.jsonl",
    "corpus_multiwindow.jsonl",
    "corpus_ml_coverage.jsonl",
)

#: Shapes a labeled corpus does not contain: empty and whitespace input,
#: bare triggers with no value, values with no trigger, confusables and
#: zero-width characters inside a trigger, de-obfuscated addresses, camelCase
#: field names, and a document long enough that a trigger falls outside every
#: context window. A latency change that alters any of these is not
#: semantics-preserving however good its numbers are.
ADVERSARIAL: tuple[str, ...] = (
    "", " ", "\n\n", "cvv", "cvv:", "CVV 123", "CvV 123", "cvvcode 123",
    "the cvvs are 123", "no context at all 4111111111111111",
    "card 4111111111111111 and amex 378282246310005 together",
    "3782-822463-10005", "378282246310005 378282246310005",
    "dob: 01/02/1990", "passport number", "badge number A12345",
    "membership rewards 123456789012", "driver's license D1234567",
    "e-mail j at example dot com", "j (at) example (dot) com",
    "reach me at john dot smith at example dot com",
    "No further action required at this time; follow-up scheduled.",
    "routingNumber 021000021", "accountNumber 4111111111111111",
    "security answer: Fluffy", "%B378282246310005^DOE/JOHN^2707101?",
    ";4111111111111111=27071010000000000000?",
    "password is Hunter2x", "pin: 4821", "ssn ending in 6789",
    "Visa ending in 4242", "Amex ending in 10005",
    "\u200bcvv\u200b 123", "ｃｖｖ 123", "café 3782 822463 10005",
    "ﬁancé ssn 123-45-6789", "x" * 3000 + " cvv 123",
)


def corpus_documents() -> list[str]:
    """Every labeled document from all four corpora, in file order."""
    docs: list[str] = []
    for name in CORPORA:
        text = (FIXTURES / name).read_text(encoding="utf-8")
        docs += [json.loads(line)["text"] for line in text.splitlines() if line.strip()]
    return docs


@pytest.fixture(scope="session")
def differential_texts() -> list[str]:
    """The labeled corpora plus the adversarial strings, as one list."""
    return corpus_documents() + list(ADVERSARIAL)


#: Characters per packed blob. The default chunking cuts ~1 500 characters to
#: a window, so 20 KB is about thirteen windows — comfortably more than the
#: 8-way concurrency the shipped default runs, which is what a rung needs in
#: order to actually reach the concurrency it claims.
_PACK_CHARS = 20_000


def packed_documents(target_chars: int = _PACK_CHARS, limit: int | None = None) -> list[str]:
    """Corpus documents joined until each blob spans many model windows.

    Every labeled document in this repository is short — the longest is 242
    characters — so each one produces exactly **one** model window, and
    `GlinerOnnxModel._score` skips the thread pool entirely for a single
    window. A concurrency experiment run over the raw corpus therefore never
    reaches the concurrent path: it compares serial against serial and looks
    exactly like a run that proved something. Packing is what gives those tests
    a workload where concurrency exists at all.
    """
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for doc in corpus_documents():
        buf.append(doc)
        size += len(doc) + 1
        if size >= target_chars:
            out.append("\n".join(buf))
            buf, size = [], 0
            if limit is not None and len(out) == limit:
                return out
    if buf:
        out.append("\n".join(buf))
    return out


@pytest.fixture(scope="session")
def multiwindow_texts() -> list[str]:
    """Multi-window blobs plus the adversarial shapes no corpus contains.

    The pair matters: the blobs are the only documents where concurrency is
    reachable, and the adversarial strings are the empty/whitespace/bare-trigger
    edges the labeled corpora have none of.
    """
    return packed_documents(limit=2) + list(ADVERSARIAL)


@pytest.fixture(scope="session")
def multiwindow_batch() -> list[str]:
    """Several multi-window blobs, for the batch/process-pool path."""
    return packed_documents(limit=4)

_HAS_MODEL = (MODEL_DIR / "onnx" / "model_quint8.onnx").is_file() and (
    MODEL_DIR / "tokenizer.json"
).is_file()


def pytest_collection_modifyitems(config, items):
    if _HAS_MODEL:
        return
    skip = pytest.mark.skip(reason=f"GLiNER model not found under {MODEL_DIR}")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return MODEL_DIR


def _assert_scales_linearly(run, build, *, base: int = 20_000, tolerance: float = 6.0):
    """Assert a scanner does not blow up super-linearly on adversarial input.

    A wall-clock budget is the wrong shape for a ReDoS test. Catastrophic
    backtracking is *exponential in the input*, so the thing to measure is how
    the cost grows -- and a ratio is immune to the machine being busy, whereas
    an absolute budget is exactly as flaky as the CI box is loaded. One
    `verify.py` run in this project failed a 2.0-second assertion under
    concurrent load and passed clean uncontended, which is a test reporting on
    the runner rather than on the code.

    ``build(n)`` returns adversarial input of size ``n``. Doubling it should at
    worst double the time; a pattern that backtracks catastrophically takes
    orders of magnitude longer, so a generous tolerance still catches it while
    leaving normal variance alone.

    **Each side is the minimum of several runs, not a single sample.** The
    ratio is immune to a *uniformly* slow machine, but not to a one-off stall
    landing on one side of a division: this assertion failed at 15.4x on a
    5.9ms baseline where the large side measured 91ms, which is a garbage
    collection or a scheduler preemption, not backtracking. Minimum is the
    right estimator because interference only ever *adds* time -- the fastest
    observed run is the one least contaminated by it, and no amount of load can
    make a run finish faster than the code allows.

    The floor on the small side survives as a second guard, but it was never
    sufficient on its own: it protects against dividing by a near-zero timing,
    and the failure above divided by 5.9ms -- comfortably above any floor -- so
    the floor never engaged. Repetition is what fixes it.

    The build is hoisted out of the timed region for the same reason: it is not
    the thing under test, and on a 40 000-character adversarial payload it is
    not free.
    """
    import time

    def measure(size: int, rounds: int = 5) -> float:
        payload = build(size)
        best = float("inf")
        for _ in range(rounds):
            start = time.perf_counter()
            run(payload)
            best = min(best, time.perf_counter() - start)
        return best

    small = max(measure(base), 1e-3)
    large = measure(base * 2)
    assert large <= small * tolerance, (
        f"doubling the input multiplied the time by {large / small:.1f}x "
        f"({small * 1000:.1f}ms -> {large * 1000:.1f}ms); a linear scan should "
        f"be near 2x, so this looks like catastrophic backtracking"
    )


@pytest.fixture(scope="session")
def assert_scales_linearly():
    """The scaling assertion, as a fixture so tests read as one call."""
    return _assert_scales_linearly
