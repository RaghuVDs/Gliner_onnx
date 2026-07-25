"""The streaming claim, measured: a 1M-row file holds one batch, not a file.

`AdapterSpec.streaming` is a promise about memory, and an unmeasured promise
about memory is how a library ends up loading a 4 GB export into RAM in
production. Two measurements, because each catches something the other misses:

* **Peak resident growth** over a 1M-row run. This is the number an operator
  cares about, and it counts everything — the parser, the writer, the report,
  the interpreter's own churn.
* **`tracemalloc` peak against row count.** Resident memory is noisy and only
  ever grows, so a slow leak can hide inside allocator slack. Comparing the
  traced peak at 20k and 100k rows says whether anything is accumulating
  *per row*, which is the failure mode that matters.
"""
from __future__ import annotations

import tracemalloc
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions, ReportOptions
from amex_pii_redactor.engine import Redactor

resource = pytest.importorskip("resource", reason="POSIX-only RSS measurement")

ABA = "021000021"

#: Resident growth allowed across a 1M-row (19 MB) run. The batch is 256 KB of
#: text; everything downstream of it is a small multiple. Anything that keeps a
#: row, a finding or a report record blows straight past this.
RSS_BUDGET_MB = 64

#: How much the traced peak may grow when the row count grows 5x. Not 1.0:
#: batch boundaries land differently and free lists differ run to run.
PEAK_RATIO = 1.35


def _write(path, rows: int, column: str) -> None:
    """A narrow file — the shape where per-row overhead shows up worst."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"customer_id,{column}\n")
        fh.writelines(f"c{i:07d},{ABA}\n" for i in range(rows))


def _rss_kb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        # Warm the compiled patterns so their allocation is not counted below.
        r.redact("ssn 123-45-6789")
        yield r


@pytest.mark.slow
def test_one_million_rows_stream_within_a_memory_bound(redactor, tmp_path):
    rows = 1_000_000
    src = tmp_path / "million.csv"
    _write(src, rows, "qty")
    out = tmp_path / "million-out.csv"
    assert src.stat().st_size > 18_000_000

    before = _rss_kb()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(
            src,
            output_path=out,
            # `qty` is not a bank context word, so nothing is found: this
            # measures the traversal, not the report.
            options=RedactOptions(warn_on_zero_findings=False),
        )
    growth_mb = (_rss_kb() - before) / 1024

    assert result.units_scanned == (rows + 1) * 2  # + the header row, also scanned
    assert result.findings_total == 0
    assert out.stat().st_size >= src.stat().st_size
    assert growth_mb < RSS_BUDGET_MB, (
        f"resident memory grew {growth_mb:.0f} MB on a "
        f"{src.stat().st_size / 1e6:.0f} MB file; something is accumulating"
    )


@pytest.mark.slow
def test_traced_peak_does_not_grow_with_the_row_count(redactor, tmp_path):
    """5x the rows, the same peak. That is what "streaming" has to mean."""
    peaks = {}
    for rows in (20_000, 100_000):
        src = tmp_path / f"rows{rows}.csv"
        _write(src, rows, "qty")
        tracemalloc.start(1)  # one frame: the traceback depth is what costs
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                redactor.redact_file(
                    src,
                    output_path=tmp_path / f"out{rows}.csv",
                    options=RedactOptions(warn_on_zero_findings=False),
                )
            peaks[rows] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert peaks[100_000] < peaks[20_000] * PEAK_RATIO, peaks


@pytest.mark.slow
def test_a_finding_in_every_row_still_bounds_memory(redactor, tmp_path):
    """The report is the other thing that can grow per row, so it is capped."""
    rows = 200_000
    src = tmp_path / "hits.csv"
    _write(src, rows, "routing_number")

    before = _rss_kb()
    result = redactor.redact_file(
        src,
        output_path=tmp_path / "hits-out.csv",
        options=RedactOptions(report=ReportOptions(max_units=1_000)),
    )
    growth_mb = (_rss_kb() - before) / 1024

    assert result.findings_total == rows          # totals stay complete
    assert len(result.report.records) == 1_000    # detail is capped
    assert result.report.records_truncated
    assert growth_mb < RSS_BUDGET_MB, growth_mb


def test_report_detail_uncapped_is_the_caller_choosing_to_pay(redactor, tmp_path):
    """Not a bug — but it has to be a decision, not a default."""
    rows = 5_000
    src = tmp_path / "detail.csv"
    _write(src, rows, "routing_number")
    result = redactor.redact_file(
        src,
        output_path=tmp_path / "detail-out.csv",
        options=RedactOptions(report=ReportOptions(max_units=None)),
    )
    assert len(result.report.records) == rows
    assert not result.report.records_truncated
