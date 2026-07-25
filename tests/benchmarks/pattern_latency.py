"""Pattern-path latency: the fixed set of documents every change here is judged on.

`latency.py` measures the whole library across input sizes. This one measures
only `RedactorConfig.pattern_only()`, on the four document shapes that have
historically moved independently of each other:

- **prose** — the servicing case note, the shape the throughput number quotes.
- **camelCase** — JSON/CSV field data, which turns on the camel-aware context
  matcher and so costs an IGNORECASE search the prose path never pays.
- **non-ASCII** — accented text, which leaves `normalize()`'s vectorized ASCII
  fast path. Scattered accents fragment the document into runs, and the cost
  has historically been per *run*, not per character.
- **1 MB prose** — the same shape an order of magnitude larger, to catch any
  term that is superlinear in document size.

Usage:

    ~/.venvs/gliner_onnx/bin/python tests/benchmarks/pattern_latency.py

Median of 7 warm runs, because a mean over a WSL2 box with background load
reports the noise rather than the change. Add ``--json`` to emit a machine
readable row per case (the differential harnesses do not use this; it exists so
a before/after pair can be diffed rather than eyeballed).
"""
from __future__ import annotations

import json
import statistics
import sys
import time

#: Servicing case note: one entity of most pattern SDEs plus filler prose.
BASE = ("Case note: customer John Smith called from 555-867-5309 about card "
        "3782 822463 10005 (exp 07/27). Verified SSN 123-45-6789 and email "
        "john.smith@example.com, IP 192.168.1.77, routing 021000021. "
        "Address on file: 742 Evergreen Terrace, Springfield. "
        "No further action required at this time; follow-up scheduled. ")

#: Field-name data. Every context word arrives as a camelCase key, so the
#: document has a hump and the camel matcher is what every candidate pays for.
CAMEL = ("accountNumber 4111111111111111 routingNumber 021000021 "
         "customerName John Smith emailAddress j@x.io phoneNumber 5558675309 ")

#: ~7% accented, the density the latency review measured `normalize()` at.
#: Accents are scattered rather than clustered deliberately: the cost that
#: matters is per ASCII run, and clustering them would hide it.
ACCENTED = ("Note de dossier: le client José Martínez a téléphoné au "
            "555-867-5309 au sujet de la carte 3782 822463 10005. "
            "Adresse: 742 Evergreen Terrace, Springfield. Numéro vérifié. ")

SIZE = 200_000
BIG = 1_000_000
RUNS = 7


def make_doc(base: str, target_bytes: int) -> str:
    return base * max(1, target_bytes // len(base))


CASES: tuple[tuple[str, str, int], ...] = (
    ("prose", BASE, SIZE),
    ("camelCase fields", CAMEL, SIZE),
    ("non-ASCII (7% accented)", ACCENTED, SIZE),
    ("prose 1 MB", BASE, BIG),
)


def median_ms(fn, doc: str, runs: int = RUNS) -> float:
    fn(doc)  # warm: first call pays import and regex-cache costs
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(doc)
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def main() -> None:
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor

    as_json = "--json" in sys.argv
    rows = []
    with Redactor(RedactorConfig.pattern_only()) as r:
        for name, base, size in CASES:
            doc = make_doc(base, size)
            ms = median_ms(r.redact, doc)
            rows.append({
                "case": name,
                "bytes": len(doc),
                "ms": round(ms, 2),
                "mb_per_s": round((len(doc) / 1e6) / (ms / 1000), 3),
            })

    if as_json:
        for row in rows:
            print(json.dumps(row))
        return
    print(f"{'case':<26}{'size':>9}{'median ms':>12}{'MB/s':>9}")
    for row in rows:
        print(f"{row['case']:<26}{row['bytes'] // 1000:>7} KB"
              f"{row['ms']:>12.1f}{row['mb_per_s']:>9.2f}")


if __name__ == "__main__":
    main()
