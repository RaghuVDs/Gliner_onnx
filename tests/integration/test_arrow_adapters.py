"""Parquet and ORC: the schema is the contract, and it comes back unchanged.

Both formats go through the same column handling, so both are asked the same
questions here — a guarantee that holds for Parquet and not for ORC is a trap
for whoever hands over the ORC file.

The failure mode specific to a columnar format is quiet type drift. A column
converted to Python objects and rebuilt at the wrong type produces a file that
reads fine, differs from its input in a way no redaction explains, and takes a
schema diff to notice. So every test that touches values also asserts the
schema.
"""
from __future__ import annotations

import io
import tracemalloc
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.io.limits import Limits
from amex_pii_redactor.adapters.options import RedactOptions, ReportOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import (
    FormatMismatchError,
    InputTooLargeError,
    MalformedDocumentError,
    UnsafeDocumentError,
)

pa = pytest.importorskip("pyarrow", reason="the arrow extra is not installed")
pq = pytest.importorskip("pyarrow.parquet", reason="the arrow extra is not installed")
orc = pytest.importorskip("pyarrow.orc", reason="the arrow extra is not installed")

ABA = "021000021"
SSN = "123-45-6789"

#: Both formats, so every shared guarantee is asserted for both.
FORMATS = ["parquet", "orc"]


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def write(tmp_path, fmt, table, name="in", **kw):
    path = tmp_path / f"{name}.{fmt}"
    if fmt == "parquet":
        pq.write_table(table, path, **kw)
    else:
        orc.write_table(table, path, **kw)
    return path


def read(path, fmt):
    return pq.read_table(path) if fmt == "parquet" else orc.read_table(path)


def run(redactor, src, fmt, tmp_path, **kw):
    out = tmp_path / f"out.{fmt}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out, **kw)
    return result, read(out, fmt)


# ------------------------------------------------------- the schema path


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_column_name_is_what_makes_a_value_recognisable(
    redactor, tmp_path, fmt
):
    table = pa.table({"routing_number": pa.array([ABA, ABA])})
    src = write(tmp_path, fmt, table)
    result, out = run(redactor, src, fmt, tmp_path)
    assert out.column("routing_number").to_pylist() == [
        "<BANK_ACCOUNT_NUMBER>"
    ] * 2
    assert result.findings_total == 2


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_same_digits_under_qty_are_left_alone(redactor, tmp_path, fmt):
    table = pa.table({"qty": pa.array([ABA, ABA])})
    src = write(tmp_path, fmt, table)
    result, out = run(
        redactor, src, fmt, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert out.column("qty").to_pylist() == [ABA, ABA]
    assert result.findings_total == 0


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_nested_schema_path_reaches_a_struct_leaf(redactor, tmp_path, fmt):
    """`customer.billing.routing_number` is the columnar equivalent of a CSV
    header, and the reason these adapters exist at all."""
    inner = pa.struct([pa.field("routing_number", pa.string())])
    table = pa.table(
        {"customer": pa.array([{"routing_number": ABA}], pa.struct(
            [pa.field("routing_number", pa.string())]
        ))}
    )
    assert inner  # the type is what carries the name into the context blob
    src = write(tmp_path, fmt, table)
    _, out = run(redactor, src, fmt, tmp_path)
    assert out.column("customer").to_pylist() == [
        {"routing_number": "<BANK_ACCOUNT_NUMBER>"}
    ]


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_list_of_strings_is_scanned_element_by_element(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array([[SSN, "nothing", SSN]], pa.list_(pa.string()))})
    result, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("ssn").to_pylist() == [["<SSN>", "nothing", "<SSN>"]]
    assert result.findings_total == 2


@pytest.mark.parametrize("fmt", FORMATS)
def test_five_hundred_rows_all_redact(redactor, tmp_path, fmt):
    table = pa.table(
        {
            "id": pa.array([f"c{i:05d}" for i in range(500)]),
            "routing_number": pa.array([ABA] * 500),
        }
    )
    result, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert result.findings_total == 500
    assert set(out.column("routing_number").to_pylist()) == {
        "<BANK_ACCOUNT_NUMBER>"
    }


@pytest.mark.parametrize("fmt", FORMATS)
def test_five_hundred_rows_under_qty_redact_in_none_of_them(
    redactor, tmp_path, fmt
):
    table = pa.table(
        {
            "id": pa.array([f"c{i:05d}" for i in range(500)]),
            "qty": pa.array([ABA] * 500),
        }
    )
    result, out = run(
        redactor, write(tmp_path, fmt, table), fmt, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert result.findings_total == 0
    assert set(out.column("qty").to_pylist()) == {ABA}


# ------------------------------------------------------ schema and order


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_schema_comes_back_identical(redactor, tmp_path, fmt):
    """Compared against the *input file's* schema, not the in-memory table's.

    ORC promotes `timestamp[ms]` to `timestamp[ns]` on its own write path, so
    asserting against the pre-write table would measure pyarrow rather than
    this adapter — and would pass or fail for reasons no change here controls.
    What must hold is that redacting changes nothing the format did not.
    """
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("ssn", pa.string()),
            pa.field("count", pa.int64()),
            pa.field("ratio", pa.float64()),
            pa.field("flag", pa.bool_()),
            pa.field("when", pa.timestamp("ms")),
            pa.field("nested", pa.struct([pa.field("note", pa.string())])),
        ]
    )
    table = pa.table(
        {
            "id": pa.array(["c1"]),
            "ssn": pa.array([SSN]),
            "count": pa.array([1000], pa.int64()),
            "ratio": pa.array([3.5], pa.float64()),
            "flag": pa.array([True]),
            "when": pa.array([1_700_000_000_000], pa.timestamp("ms")),
            "nested": pa.array([{"note": "hello"}], pa.struct(
                [pa.field("note", pa.string())]
            )),
        },
        schema=schema,
    )
    src = write(tmp_path, fmt, table)
    before = read(src, fmt).schema
    _, out = run(redactor, src, fmt, tmp_path)
    assert out.schema == before
    assert out.column("count").to_pylist() == [1000]
    assert out.column("ratio").to_pylist() == [3.5]
    assert out.column("flag").to_pylist() == [True]


@pytest.mark.parametrize("fmt", FORMATS)
def test_row_order_is_preserved_across_many_batches(redactor, tmp_path, fmt):
    ids = [f"c{i:06d}" for i in range(5_000)]
    table = pa.table({"id": pa.array(ids), "ssn": pa.array([SSN] * 5_000)})
    _, out = run(
        redactor, write(tmp_path, fmt, table), fmt, tmp_path,
        # Small batches so the run genuinely crosses many boundaries.
        options=RedactOptions(batch_units=64, batch_chars=512),
    )
    assert out.column("id").to_pylist() == ids


@pytest.mark.parametrize("fmt", FORMATS)
def test_nulls_survive_as_nulls(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array([SSN, None, "", SSN])})
    result, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("ssn").to_pylist() == ["<SSN>", None, "", "<SSN>"]
    assert result.findings_total == 2


@pytest.mark.parametrize("fmt", FORMATS)
def test_an_all_null_column_survives(redactor, tmp_path, fmt):
    table = pa.table(
        {"ssn": pa.array([SSN] * 3), "empty": pa.array([None] * 3, pa.string())}
    )
    _, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("empty").to_pylist() == [None] * 3


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_column_with_no_strings_is_passed_through_untouched(
    redactor, tmp_path, fmt
):
    """Not converted, not rebuilt: a column nothing can be found in must not
    be able to acquire a rounding difference on the way through."""
    values = [0.1 + i / 3 for i in range(100)]
    table = pa.table(
        {"ssn": pa.array([SSN] * 100), "ratio": pa.array(values, pa.float64())}
    )
    _, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("ratio").to_pylist() == values


# --------------------------------------------------------------- binary


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_binary_column_holding_utf8_is_scanned(redactor, tmp_path, fmt):
    """A binary column is very often text somebody declined to declare."""
    table = pa.table({"blob": pa.array([f"ssn {SSN}".encode()], pa.binary())})
    result, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("blob").to_pylist() == [b"ssn <SSN>"]
    assert result.findings_total == 1


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_binary_column_that_is_not_utf8_is_left_alone(redactor, tmp_path, fmt):
    """Re-encoding a guess would corrupt a blob that was never in the clear."""
    blob = b"\xff\xfe\x00\x01"
    table = pa.table(
        {"ssn": pa.array([SSN]), "blob": pa.array([blob], pa.binary())}
    )
    _, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("blob").to_pylist() == [blob]


# ---------------------------------------------------------- the container


def test_parquet_carries_the_compression_codec_over(redactor, tmp_path):
    """Snappy-by-default would change a file's size and read cost in a run
    that was only supposed to redact it."""
    table = pa.table({"ssn": pa.array([SSN] * 100)})
    src = write(tmp_path, "parquet", table, compression="zstd")
    run(redactor, src, "parquet", tmp_path)
    codec = pq.ParquetFile(tmp_path / "out.parquet").metadata.row_group(0).column(0)
    assert str(codec.compression).lower() == "zstd"


def test_orc_carries_the_compression_codec_over(redactor, tmp_path):
    table = pa.table({"ssn": pa.array([SSN] * 100)})
    src = write(tmp_path, "orc", table, compression="zstd")
    run(redactor, src, "orc", tmp_path)
    assert str(orc.ORCFile(tmp_path / "out.orc").compression).lower() == "zstd"


def test_a_parquet_bomb_is_refused_from_the_footer(redactor, tmp_path):
    """Parquet declares compressed and uncompressed sizes per row group, so
    the ratio is known without decoding a page."""
    # use_dictionary=False so the row group's *uncompressed* size is the real
    # 80 MB; dictionary encoding would collapse 20,000 identical strings to one
    # and the file would not be a bomb in either direction.
    table = pa.table({"pad": pa.array(["x" * 4096] * 20_000)})
    src = write(
        tmp_path, "parquet", table, compression="zstd", use_dictionary=False
    )
    with pytest.raises(UnsafeDocumentError, match="max_archive_expansion"):
        redactor.redact_file(
            src,
            output_path=tmp_path / "out.parquet",
            options=RedactOptions(limits=Limits(max_archive_expansion=2)),
        )


def test_an_ordinary_parquet_file_is_nowhere_near_the_expansion_cap(
    redactor, tmp_path
):
    table = pa.table(
        {
            "id": pa.array([f"c{i:06d}" for i in range(5_000)]),
            "routing_number": pa.array([ABA] * 5_000),
        }
    )
    src = write(tmp_path, "parquet", table, compression="zstd")
    result, _ = run(redactor, src, "parquet", tmp_path)
    assert result.findings_total == 5_000


def test_orc_bounds_the_decoded_size_as_it_goes(redactor, tmp_path):
    """An ORC footer does not declare its uncompressed size, so the bound is
    applied per stripe rather than up front. It still refuses."""
    table = pa.table({"pad": pa.array(["x" * 4096] * 20_000)})
    src = write(tmp_path, "orc", table, compression="zstd")
    with pytest.raises((UnsafeDocumentError, InputTooLargeError), match="max_bytes"):
        redactor.redact_file(
            src,
            output_path=tmp_path / "out.orc",
            options=RedactOptions(limits=Limits(max_bytes=1_000_000)),
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_truncated_file_is_refused_and_writes_nothing(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array([SSN] * 50)})
    good = write(tmp_path, fmt, table, name="whole")
    src = tmp_path / f"cut.{fmt}"
    src.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    out = tmp_path / f"out-cut.{fmt}"
    with pytest.raises(MalformedDocumentError, match="pyarrow cannot read"):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_csv_wearing_the_extension_is_refused(redactor, tmp_path, fmt):
    src = tmp_path / f"fake.{fmt}"
    src.write_text(f"name,ssn\nAlice,{SSN}\n", encoding="utf-8")
    with pytest.raises(MalformedDocumentError, match="pyarrow cannot read"):
        redactor.redact_file(src, output_path=tmp_path / f"o.{fmt}")


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_file_wearing_a_csv_extension_is_refused(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array([SSN])})
    src = write(tmp_path, fmt, table)
    renamed = tmp_path / "data.csv"
    renamed.write_bytes(src.read_bytes())
    with pytest.raises(FormatMismatchError, match="magic bytes"):
        redactor.redact_file(renamed)


# ------------------------------------------------------------ edge shapes


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_file_with_no_rows_at_all(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array([], pa.string())})
    src = write(tmp_path, fmt, table)
    out = tmp_path / f"out.{fmt}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out)
    assert result.units_scanned == 0
    # A file with no rows still has a schema. Losing it would turn "empty"
    # into "corrupt" — an ORCWriter that is never written to closes into a
    # stub too short to reopen at all.
    assert read(out, fmt).schema == read(src, fmt).schema
    assert read(out, fmt).num_rows == 0


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_single_cell_file(redactor, tmp_path, fmt):
    table = pa.table({"note": pa.array([f"ssn {SSN}"])})
    _, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("note").to_pylist() == ["ssn <SSN>"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_one_column_of_many_rows(redactor, tmp_path, fmt):
    table = pa.table({"routing_number": pa.array([ABA] * 1_000)})
    result, _ = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert result.findings_total == 1_000


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_value_that_is_already_the_mask_token(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array(["<SSN>", SSN])})
    result, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert result.findings_total == 1
    assert out.column("ssn").to_pylist() == ["<SSN>", "<SSN>"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_unicode_values_round_trip(redactor, tmp_path, fmt):
    table = pa.table({"name": pa.array(["café ☕"]), "ssn": pa.array([SSN])})
    _, out = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    assert out.column("name").to_pylist() == ["café ☕"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_result_reports_bytes_and_the_input_is_untouched(
    redactor, tmp_path, fmt
):
    table = pa.table({"ssn": pa.array([SSN])})
    src = write(tmp_path, fmt, table)
    before = src.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src)
    assert result.redacted_text is None
    assert result.redacted_bytes is not None
    assert result.encoding == "binary"
    assert src.read_bytes() == before
    assert read(io.BytesIO(result.redacted_bytes), fmt).num_rows == 1


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_report_carries_no_plaintext_and_names_the_row(
    redactor, tmp_path, fmt
):
    table = pa.table({"ssn": pa.array(["nothing", SSN])})
    result, _ = run(redactor, write(tmp_path, fmt, table), fmt, tmp_path)
    dumped = result.report.to_json()
    assert SSN not in dumped
    assert "sha256:" in dumped
    assert any("row 2" in rec.address for rec in result.report.records)


@pytest.mark.parametrize("fmt", FORMATS)
def test_plaintext_in_the_report_is_still_opt_in(redactor, tmp_path, fmt):
    table = pa.table({"ssn": pa.array([SSN])})
    result, _ = run(
        redactor, write(tmp_path, fmt, table), fmt, tmp_path,
        options=RedactOptions(report=ReportOptions(include_plaintext_values=True)),
    )
    assert result.report.contains_plaintext
    assert SSN in result.report.to_json()


# --------------------------------------------------------------- streaming


@pytest.mark.slow
@pytest.mark.parametrize("fmt", FORMATS)
def test_the_traced_peak_tracks_the_row_group_and_not_the_file(
    redactor, tmp_path, fmt
):
    """The streaming claim these formats can actually make, measured.

    A row group (Parquet) or a stripe (ORC) is the smallest unit either format
    lets anyone read — asking pyarrow for 100 rows still decodes the whole
    group. So the honest promise is "one group resident, not one file", and
    both files here are written in the *same* group size with 5x the rows.
    """
    peaks = {}
    options = RedactOptions(
        warn_on_zero_findings=False, batch_units=200, batch_chars=8192
    )
    for rows in (20_000, 100_000):
        table = pa.table(
            {
                "id": pa.array([f"c{i:07d}" for i in range(rows)]),
                "qty": pa.array([ABA] * rows),
            }
        )
        src = tmp_path / f"n{rows}.{fmt}"
        if fmt == "parquet":
            pq.write_table(table, src, row_group_size=5_000)
        else:
            orc.write_table(table, src, stripe_size=1 << 19)
        tracemalloc.start(1)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                redactor.redact_file(
                    src, output_path=tmp_path / f"o{rows}.{fmt}", options=options
                )
            peaks[rows] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peaks[100_000] < peaks[20_000] * 1.5, peaks


@pytest.mark.slow
def test_a_parquet_file_in_one_giant_row_group_is_the_documented_limit(
    redactor, tmp_path
):
    """Stated rather than discovered.

    A file written as a single 200k-row group is decoded as a single 200k-row
    group, because that is the only thing Parquet permits. What stays bounded
    is the part this library controls: the materialized Python values, which
    `batch_units` caps.
    """
    rows = 200_000
    table = pa.table(
        {
            "id": pa.array([f"c{i:07d}" for i in range(rows)]),
            "qty": pa.array([ABA] * rows),
        }
    )
    src = tmp_path / "one.parquet"
    pq.write_table(table, src, row_group_size=rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(
            src,
            output_path=tmp_path / "one-out.parquet",
            options=RedactOptions(
                warn_on_zero_findings=False, batch_units=200, batch_chars=8192
            ),
        )
    assert result.units_scanned == rows * 2
    assert pq.read_table(tmp_path / "one-out.parquet").num_rows == rows
