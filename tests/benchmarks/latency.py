"""Latency benchmark: p50/p95/p99 across input sizes and modes.

Usage: ~/.venvs/gliner_onnx/bin/python tests/benchmarks/latency.py [--ml] [--batch]
Cold-start (first call incl. model load) is reported separately from warm
percentiles.
"""
from __future__ import annotations

import statistics
import sys
import time

BASE_DOC = (
    "Case note: customer John Smith called from 555-867-5309 about card "
    "3782 822463 10005 (exp 07/27). Verified SSN 123-45-6789 and email "
    "john.smith@example.com, IP 192.168.1.77, routing 021000021. "
    "Address on file: 742 Evergreen Terrace, Springfield. "
    "No further action required at this time; follow-up scheduled. "
)


def make_doc(target_bytes: int) -> str:
    reps = max(1, target_bytes // len(BASE_DOC))
    return BASE_DOC * reps


def percentiles(samples_ms: list[float]) -> tuple[float, float, float]:
    qs = statistics.quantiles(samples_ms, n=100, method="inclusive")
    return qs[49], qs[94], qs[98]


def bench_single(redactor, size: int, iters: int) -> dict:
    doc = make_doc(size)
    t0 = time.perf_counter()
    redactor.redact(doc)
    cold_ms = (time.perf_counter() - t0) * 1000
    for _ in range(3):
        redactor.redact(doc)  # warmup
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        redactor.redact(doc)
        samples.append((time.perf_counter() - t0) * 1000)
    p50, p95, p99 = percentiles(samples)
    return {
        "size": len(doc),
        "cold_ms": cold_ms,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "mb_per_s": (len(doc) / 1e6) / (p50 / 1000),
    }


def main() -> None:
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor

    run_ml = "--ml" in sys.argv
    run_batch = "--batch" in sys.argv

    modes: list[tuple[str, RedactorConfig]] = [
        ("pattern-only", RedactorConfig(enable_ml=False)),
    ]
    if run_ml:
        modes.append(("pattern+ml", RedactorConfig()))

    sizes = [1_000, 10_000, 100_000, 1_000_000]
    iters = {1_000: 200, 10_000: 100, 100_000: 30, 1_000_000: 10}

    for name, cfg in modes:
        print(f"\n== mode: {name} ==")
        print(f"{'size':>10} {'cold(ms)':>10} {'p50(ms)':>9} {'p95(ms)':>9} "
              f"{'p99(ms)':>9} {'MB/s':>8}")
        with Redactor(cfg) as r:
            for size in sizes:
                if name == "pattern+ml" and size > 100_000:
                    continue  # ML on 1MB docs is dominated by chunk count
                row = bench_single(r, size, iters[size])
                print(f"{row['size']:>10} {row['cold_ms']:>10.1f} {row['p50']:>9.2f} "
                      f"{row['p95']:>9.2f} {row['p99']:>9.2f} {row['mb_per_s']:>8.2f}")

    if run_batch:
        print("\n== batch scaling (pattern-only, 100 docs x ~20KB) ==")
        docs = [make_doc(20_000) for _ in range(100)]
        for workers in (1, 2, 4):
            cfg = RedactorConfig(enable_ml=False, workers=workers)
            with Redactor(cfg) as r:
                r.redact_batch(docs[:8])  # trigger/warm pool if it will be used
                t0 = time.perf_counter()
                r.redact_batch(docs)
                dt = time.perf_counter() - t0
                print(f"workers={workers}: {dt * 1000:>8.1f} ms "
                      f"({sum(map(len, docs)) / 1e6 / dt:.2f} MB/s)")


if __name__ == "__main__":
    main()
