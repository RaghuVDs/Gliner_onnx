"""What the result cache is worth, and what it costs when it never hits.

Four workloads, cache on against cache off, with peak memory for each:

* **tabular** — a CSV-shaped document scanned through the per-call API, which
  is where a repeated value costs a full scan today.
* **prose** — the case a cache can only lose. Every call is distinct, so every
  lookup is a miss and the key is pure overhead. Reported because a cost that
  is only measured on the workload it helps is not measured.
* **distinct** — the worst case: tabular *shaped* data with no repetition at
  all, so the cache does the bookkeeping of the tabular run and returns the
  loss of the prose run.
* **reprocess** — the same documents scanned twice, which is the pipeline the
  opt-in cache exists for.

Run with ``--ml`` to price the same thing with the model on. That is slow (the
model is ~99.7% of the work), so the row counts drop accordingly.

    python tests/benchmarks/cache_bench.py
    python tests/benchmarks/cache_bench.py --ml
"""
from __future__ import annotations

import argparse
import random
import time
import tracemalloc

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.base import AmbientContext

CITIES = ["Phoenix", "Austin", "Denver", "Seattle", "Boston", "Miami", "Reno"]
STATES = ["AZ", "TX", "CO", "WA", "MA", "FL", "NV"]
STATUS = ["settled", "pending", "declined", "reversed"]
MCC = ["5411", "5812", "4111", "5999", "7011"]
CURRENCIES = ["USD", "EUR", "GBP"]
FIRST = ["James", "Maria", "Chen", "Aisha", "Robert", "Elena"]
LAST = ["Okafor", "Nguyen", "Delgado", "Fitzgerald", "Kowalski"]

COLUMNS = (
    "transaction_id", "cardholder_name", "city", "state",
    "status", "merchant_category", "currency", "amount",
)

#: Servicing-note filler. Deliberately ordinary English: the prose workload
#: exists to price the cache when it can only lose, so its content must not
#: accidentally be repetitive at the call level.
PROSE_TEXT = (
    "the cardmember called about a disputed charge on their account and "
    "asked whether the merchant had been contacted regarding the refund "
    "promised during the previous conversation with the servicing agent"
)
PROSE_VOCABULARY = PROSE_TEXT.split()


def tabular_cells(rows: int, *, distinct: bool, seed: int = 7) -> list[str]:
    """One flat list of cell values, in row-major order."""
    r = random.Random(seed)
    out: list[str] = []
    for i in range(rows):
        if distinct:
            out += [f"{name}-{i}-{r.randrange(10**9)}" for name in COLUMNS]
        else:
            out += [
                f"TXN{1000000 + i}",
                f"{r.choice(FIRST)} {r.choice(LAST)}",
                r.choice(CITIES),
                r.choice(STATES),
                r.choice(STATUS),
                r.choice(MCC),
                r.choice(CURRENCIES),
                f"{r.randrange(1, 99999) / 100:.2f}",
            ]
    return out


def prose_documents(count: int, size: int, seed: int = 3) -> list[str]:
    r = random.Random(seed)
    words = PROSE_VOCABULARY
    docs = []
    for i in range(count):
        parts = [f"case note {i}. "]
        n = 0
        while n < size:
            s = " ".join(r.choice(words) for _ in range(r.randrange(8, 20)))
            if r.random() < 0.08:
                s += f" {r.choice(FIRST)} {r.choice(LAST)} in {r.choice(CITIES)}"
            s += ". "
            parts.append(s)
            n += len(s)
        docs.append("".join(parts))
    return docs


def ambient_for(cell: str, column: str) -> AmbientContext:
    return AmbientContext(bounds=((0, len(cell)),), texts=(column,))


def _drive_cells(r: Redactor, cells: list[str], passes: int) -> int:
    total = 0
    for _ in range(passes):
        for i, cell in enumerate(cells):
            total += len(r.analyze(cell, ambient=ambient_for(cell, COLUMNS[i % 8])))
    return total


def _drive_docs(r: Redactor, docs: list[str], passes: int) -> int:
    total = 0
    for _ in range(passes):
        for doc in docs:
            total += len(r.analyze(doc))
    return total


def _measure(config: RedactorConfig, drive, payload, passes: int):
    """Time and memory in two separate runs.

    ``tracemalloc`` roughly doubles the cost of allocation-heavy code, and the
    cache is exactly that, so timing under it would charge the cache for the
    profiler. The timed run is unprofiled; a second run reports peak memory.
    """
    with Redactor(config) as r:
        t0 = time.perf_counter()
        total = drive(r, payload, passes)
        dt = time.perf_counter() - t0
        stats = r.cache_stats
    with Redactor(config) as r:
        tracemalloc.start()
        drive(r, payload, passes)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return dt, total, peak, stats


def time_cells(config: RedactorConfig, cells: list[str], passes: int = 1):
    """Scan every cell through the per-call API, with its column as context."""
    return _measure(config, _drive_cells, cells, passes)


def time_docs(config: RedactorConfig, docs: list[str], passes: int = 1):
    return _measure(config, _drive_docs, docs, passes)


def report(name: str, off, on) -> None:
    t_off, n_off, m_off, _ = off
    t_on, n_on, m_on, stats = on
    verdict = "FASTER" if t_on < t_off else "SLOWER"
    print(f"\n{name}")
    print(f"  cache off  {t_off:8.3f} s   {n_off:>7} findings   peak {m_off/1e6:7.1f} MB")
    print(f"  cache on   {t_on:8.3f} s   {n_on:>7} findings   peak {m_on/1e6:7.1f} MB")
    print(f"  {t_off/t_on:.2f}x {verdict}   hit rate {stats.hit_rate:.1%} "
          f"({stats.hits} hits, {stats.misses} misses, {stats.size} entries)")
    assert n_off == n_on, "cache changed the finding count -- stop and investigate"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", action="store_true", help="model on (slow)")
    ap.add_argument("--rows", type=int, default=0)
    args = ap.parse_args()

    make = RedactorConfig if args.ml else RedactorConfig.pattern_only
    rows = args.rows or (400 if args.ml else 50_000)
    docs_n, docs_kb = (2, 40) if args.ml else (8, 200)
    cap = 200_000

    print(f"result cache benchmark  ({'pattern+ML' if args.ml else 'pattern-only'}, "
          f"{rows} rows, {docs_n} x {docs_kb} KB prose)")

    cells = tabular_cells(rows, distinct=False)
    report(f"tabular: {len(cells)} cells, {len(set(cells))} distinct",
           time_cells(make(), cells),
           time_cells(make(result_cache=cap), cells))

    docs = prose_documents(docs_n, docs_kb * 1024)
    report(f"prose: {docs_n} documents of ~{docs_kb} KB, all distinct",
           time_docs(make(), docs),
           time_docs(make(result_cache=cap), docs))

    worst = tabular_cells(rows, distinct=True)
    report(f"worst case: {len(worst)} cells, all distinct",
           time_cells(make(), worst),
           time_cells(make(result_cache=cap), worst))

    report(f"reprocess: {docs_n} documents scanned twice",
           time_docs(make(), docs, passes=2),
           time_docs(make(result_cache=cap), docs, passes=2))


if __name__ == "__main__":
    main()
