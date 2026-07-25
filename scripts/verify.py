"""One command that answers 'is this tree shippable?'.

Runs every gate the project claims and prints a compact table. Intended for use
before a commit, after a merge, and in CI. Exits non-zero if any gate fails, so
it can be wired straight into a pre-merge check.

Usage:
    ~/.venvs/gliner_onnx/bin/python scripts/verify.py [--fast]

``--fast`` skips the model-backed and slow-marked suites, which need the ONNX
weights and take about a minute.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

#: Gate name -> (argv, predicate over stdout+stderr). A predicate of None means
#: "exit status 0 is the whole test".
Gate = tuple[list[str], object]


def run(argv: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        argv, cwd=ROOT, capture_output=True, text=True, check=False
    )
    return proc.returncode, proc.stdout + proc.stderr


def f1_totals(output: str) -> dict[str, tuple[float, float, float]]:
    """Parse the harness report into {corpus: (precision, recall, f1)}.

    The harness interleaves Wilson intervals (``[0.99,1.00]``) between the point
    estimates, so take the bare floats in order rather than fixed columns — the
    column layout has changed once already.
    """
    totals: dict[str, tuple[float, float, float]] = {}
    corpus = None
    for line in output.splitlines():
        if line.startswith("== "):
            corpus = line.strip("= ").split(" /")[0].split("#")[0].strip()
        elif line.startswith("TOTAL") and corpus:
            plain = [p for p in line.split()[1:] if not p.startswith("[")]
            precision, recall, f1 = (float(v) for v in plain[:3])
            totals[corpus] = (precision, recall, f1)
    return totals


#: The published floors. Raising one is a decision; lowering one to make a
#: change pass is how a regression ships.
F1_FLOORS = {
    "corpus_structured.jsonl": 0.99,
    "corpus_messy.jsonl": 0.97,
    "corpus_ocr.jsonl": 0.95,
    "corpus_ml.jsonl": 0.70,
}

RUNTIME_DEPENDENCIES = {"onnxruntime", "tokenizers", "numpy"}


def check_runtime_dependencies() -> tuple[bool, str]:
    """The three-dependency promise, read from the packaging metadata."""
    import tomllib

    with (ROOT / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)
    declared = {
        spec.split(">")[0].split("=")[0].split("[")[0].strip()
        for spec in data["project"]["dependencies"]
    }
    if declared == RUNTIME_DEPENDENCIES:
        return True, f"exactly {len(declared)}: {', '.join(sorted(declared))}"
    extra = declared - RUNTIME_DEPENDENCIES
    missing = RUNTIME_DEPENDENCIES - declared
    return False, f"unexpected {sorted(extra)}, missing {sorted(missing)}"


def main() -> int:
    fast = "--fast" in sys.argv
    results: list[tuple[str, bool, str]] = []

    checks: list[tuple[str, list[str]]] = [
        ("ruff", [PY, "-m", "ruff", "check", "src", "tests"]),
        ("mypy", [PY, "-m", "mypy", "src"]),
        ("pytest (fast)", [PY, "-m", "pytest", "-q", "-x"]),
    ]
    if not fast:
        checks.append(
            ("pytest (slow+model)", [PY, "-m", "pytest", "-q", "-m", "slow or model"])
        )

    for name, argv in checks:
        t0 = time.perf_counter()
        code, out = run(argv)
        detail = out.strip().splitlines()[-1] if out.strip() else ""
        results.append((name, code == 0, f"{detail[:60]}  [{time.perf_counter()-t0:.0f}s]"))

    ok, detail = check_runtime_dependencies()
    results.append(("runtime deps", ok, detail))

    harness = [PY, "tests/benchmarks/f1_harness.py"] + ([] if fast else ["--ml"])
    code, out = run(harness)
    if code != 0:
        results.append(("f1 harness", False, "harness failed to run"))
    else:
        for corpus, floor in F1_FLOORS.items():
            totals = f1_totals(out).get(corpus)
            if totals is None:
                if fast and corpus == "corpus_ml.jsonl":
                    continue
                results.append((f"F1 {corpus}", False, "not reported"))
                continue
            precision, recall, f1 = totals
            results.append((
                f"F1 {corpus}",
                f1 >= floor,
                f"P {precision:.3f}  R {recall:.3f}  F1 {f1:.3f}  (floor {floor})",
            ))

    width = max(len(name) for name, _, _ in results)
    print()
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
    failed = [name for name, ok, _ in results if not ok]
    print()
    if failed:
        print(f"{len(failed)} gate(s) failed: {', '.join(failed)}")
        return 1
    print(f"all {len(results)} gates pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
