"""Measure what packing a batch buys over scanning a structured file cell by cell.

    PYTHONPATH=src python scripts/bench_pack.py [rows] [cols]

Prints per-cell vs packed wall time. The number this justifies is in
`adapters/driver.py`: a format adapter must never call `Redactor.redact()`
once per cell, and the record separator must not be sized generously "to be
safe" — every character of it is scanned by every pattern on every file.
"""
from __future__ import annotations

import sys
import time

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.base import TextUnit
from amex_pii_redactor.adapters.driver import pack, split
from amex_pii_redactor.engine import Redactor

ABA = "021000021"
COLUMNS = ("customer_id", "name", "routing_number", "amount", "notes")
VALUES = ("row{i:05d}", "Alice Smith", ABA, "12.50", "nothing to see")


def make_units(rows: int, cols: int) -> list[TextUnit]:
    """A `rows` x `cols` table — one group per row, as a CSV adapter emits."""
    units = []
    uid = 0
    for i in range(rows):
        for c in range(cols):
            units.append(
                TextUnit(
                    uid=uid,
                    text=VALUES[c % len(VALUES)].format(i=i),
                    address=f"row {i + 2}, column {COLUMNS[c % len(COLUMNS)]}",
                    context=COLUMNS[c % len(COLUMNS)],
                    column=COLUMNS[c % len(COLUMNS)],
                    group=i,
                )
            )
            uid += 1
    return units


def main() -> None:
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000
    cols = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    units = make_units(rows, cols)
    content = sum(len(u.text) for u in units)

    with Redactor(RedactorConfig.pattern_only()) as r:
        r.redact("warm up the compiled patterns")

        t0 = time.perf_counter()
        per_cell = [r.redact(u.text) for u in units]
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        packed, starts, ambient = pack(units)
        findings = r.analyze(packed, ambient=ambient)
        outcomes = split(units, starts, findings, r.config.mask_policy)
        t3 = time.perf_counter()

    cell_s, pack_s = t1 - t0, t3 - t2
    n = len(units)
    print(f"cells               {n} ({rows} rows x {cols} cols, {content} chars)")
    print(f"packed text         {len(packed)} chars "
          f"({len(packed) / content:.2f}x content)")
    print(f"per-cell redact()   {cell_s:7.3f} s   ({cell_s / n * 1e6:6.1f} us/cell)")
    print(f"packed batch        {pack_s:7.3f} s   ({pack_s / n * 1e6:6.1f} us/cell)")
    print(f"speedup             {cell_s / pack_s:7.1f}x")
    print(f"findings  packed {sum(len(o.findings) for o in outcomes)}  "
          f"per-cell {sum(len(p.findings) for p in per_cell)}")


if __name__ == "__main__":
    main()
