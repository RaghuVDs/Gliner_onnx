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

## Why the dataframe adapter's answer does not close this one

`adapters/dataframe.py` faces the identical question — an account number held
as `int64` is still an account number — and answers it: scan every column by
its rendered value, and let `RedactOptions.frame_typed_writeback` pick between
exactly the three options above, defaulting to `retype`. So the *decision* now
has a precedent, and this file is no longer the only place it is written down.

The gap below is nevertheless still open, deliberately, because the two
formats do not have the same escape hatch:

* pandas has an `object` dtype. Retyping an `int64` column to `object` writes
  the mask and leaves every untouched value as the Python `int` it already
  was, so the loss is confined to the column's declared type.
* Arrow has no `object`. Retyping means `int64 -> string`, and every untouched
  value in that column becomes the *text* of a number for every consumer
  downstream — a Spark job, a Snowflake external table, a Parquet reader in
  another language. That is a schema change published to readers this library
  will never see, and `test_the_schema_is_preserved_exactly_today` below is
  the promise it would break.

The measurement that decided the pandas default also does not transfer.
`null` was rejected there because nulling one cell of a numpy `int64` upcasts
the whole column to `float64` (pinned in
`tests/integration/test_dataframe_typed_columns.py`). Arrow has a real null
for every type, so `null` there costs exactly what its name says and is
probably the right answer — a different answer, from the same reasoning,
because the substrate is different.

So the `xfail` stays strict. Closing it is a separate piece of work with a
separate write-up, and it should read the pandas one first.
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


def test_the_dataframe_adapter_does_not_have_this_gap(redactor):
    """The counterpart, asserted here so the two cannot drift apart silently.

    The same nine digits, the same `ssn` label, the same `int64` — found in a
    frame and not in a Parquet file. That difference is a decision (see this
    module's docstring), and a decision nobody can see is indistinguishable
    from an oversight. If someone closes the columnar gap, the `xfail` above
    fires; if someone re-opens the dataframe one, this fires.
    """
    pd = pytest.importorskip("pandas")
    from amex_pii_redactor.adapters.options import RedactOptions

    # The same two values the Parquet fixture above writes. Only the first is
    # a valid SSN — the SSA never issued area 987 — so the assertion is the
    # same one the xfail makes: that value must not survive.
    frame = pd.DataFrame({"ssn": [123456789, 987654321]})
    assert frame["ssn"].dtype == "int64"
    result = redactor.redact_dataframe(
        frame, options=RedactOptions(warn_on_zero_findings=False)
    )
    assert result.findings_total >= 1
    assert 123456789 not in result.redacted_frame["ssn"].tolist()
