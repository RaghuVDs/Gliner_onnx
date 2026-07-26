"""The columnar formats scan string columns only. That is a gap, pinned here.

`xlsx` scans every cell by its displayed value, because a cell type is not a
hiding place. `parquet`, `orc` and `avro` do not, and the reason is a real
tension rather than an oversight: their schema is part of the contract. A mask
is not an `int64`, so a finding in a numeric column forces a choice —

* **retype the column** to string, which changes the schema every consumer
  reads, or
* **null the value**, which preserves the schema and removes the data but
  silently loses the distinction between "redacted" and "was always missing",
  or
* **refuse to write** and report, leaving the caller to decide.

All three are defensible and none should be picked by accident, so the current
behaviour is to scan strings only and say so. The test below asserts the gap
exists; when it is closed, this fails and the decision gets written down.
"""
from __future__ import annotations

import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def write_table(path):
    table = pa.table(
        {
            "ssn": pa.array([123456789, 987654321], pa.int64()),
            "note": pa.array(["ssn 123-45-6789", "clean"]),
        }
    )
    pq.write_table(table, path)
    return table


def test_a_string_column_is_still_scanned(redactor, tmp_path):
    """The half that works, asserted so the xfail below cannot pass vacuously
    because the whole adapter broke."""
    src, dst = tmp_path / "d.parquet", tmp_path / "o.parquet"
    write_table(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=dst)
    assert result.findings_total >= 1
    assert "123-45-6789" not in str(pq.read_table(dst).to_pydict())


@pytest.mark.xfail(
    reason="parquet/orc/avro scan string columns only; a numeric column holding "
           "an SSN is not detected. Closing it requires choosing between "
           "retyping the column, nulling the value, and refusing to write.",
    strict=True,
)
def test_a_numeric_column_holding_an_ssn_is_detected(redactor, tmp_path):
    src, dst = tmp_path / "n.parquet", tmp_path / "n-out.parquet"
    write_table(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        redactor.redact_file(src, output_path=dst)
    assert 123456789 not in pq.read_table(dst).to_pydict()["ssn"]


def test_the_schema_is_preserved_exactly_today(redactor, tmp_path):
    """Whatever closes the gap has to keep this true, or say why it does not."""
    src, dst = tmp_path / "s.parquet", tmp_path / "s-out.parquet"
    original = write_table(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        redactor.redact_file(src, output_path=dst)
    assert pq.read_table(dst).schema == original.schema
