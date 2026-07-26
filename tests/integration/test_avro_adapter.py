"""Avro: field names are declared context, and two types both arrive as bytes.

The trap specific to this format is that `bytes` and `fixed` are the same
Python object. One can hold a mask and the other cannot — writing a 5-character
mask into a `fixed(16)` makes the file unwritable — so the schema has to be
walked alongside the data rather than inferred from it. And a named record is
spelled out once and referred to by name afterwards, so the *second* use of one
is where a schema-blind walk quietly stops scanning.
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
    MalformedDocumentError,
    UnsafeDocumentError,
)

fastavro = pytest.importorskip("fastavro", reason="the avro extra is not installed")

ABA = "021000021"
SSN = "123-45-6789"


def record_schema(*fields, name="R"):
    return {"type": "record", "name": name, "fields": list(fields)}


def optional(name):
    return {"name": name, "type": ["null", "string"], "default": None}


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def write(tmp_path, schema, records, name="in.avro", **kw):
    path = tmp_path / name
    with open(path, "wb") as fo:
        fastavro.writer(fo, schema, records, **kw)
    return path


def read(path):
    """``(records, writer_schema, codec)`` from a path or an in-memory file."""
    if isinstance(path, io.BytesIO):
        reader = fastavro.reader(path)
        return list(reader), reader.writer_schema, reader.codec
    with open(path, "rb") as fo:
        reader = fastavro.reader(fo)
        return list(reader), reader.writer_schema, reader.codec


def run(redactor, src, tmp_path, **kw):
    out = tmp_path / "out.avro"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out, **kw)
    return result, read(out)


# -------------------------------------------------------------- field names


def test_the_field_name_is_what_makes_a_value_recognisable(redactor, tmp_path):
    schema = record_schema(optional("routing_number"))
    src = write(tmp_path, schema, [{"routing_number": ABA}])
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records == [{"routing_number": "<BANK_ACCOUNT_NUMBER>"}]
    assert result.findings_total == 1


def test_the_same_digits_under_qty_are_left_alone(redactor, tmp_path):
    schema = record_schema(optional("qty"))
    src = write(tmp_path, schema, [{"qty": ABA}])
    result, (records, _s, _c) = run(
        redactor, src, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert records == [{"qty": ABA}]
    assert result.findings_total == 0


def test_a_nested_record_field_path_reaches_the_leaf(redactor, tmp_path):
    schema = record_schema(
        {
            "name": "customer",
            "type": record_schema(optional("routing_number"), name="C"),
        }
    )
    src = write(tmp_path, schema, [{"customer": {"routing_number": ABA}}])
    _, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records == [{"customer": {"routing_number": "<BANK_ACCOUNT_NUMBER>"}}]


def test_a_named_type_referred_to_a_second_time_is_still_scanned(
    redactor, tmp_path
):
    """The failure a schema-blind walk has: the schema spells `C` out once and
    says `"C"` afterwards, so every later use loses its types."""
    schema = record_schema(
        {"name": "primary", "type": record_schema(optional("ssn"), name="C")},
        {"name": "others", "type": {"type": "array", "items": "C"}},
    )
    src = write(
        tmp_path, schema,
        [{"primary": {"ssn": SSN}, "others": [{"ssn": SSN}, {"ssn": SSN}]}],
    )
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert result.findings_total == 3
    assert records[0]["others"] == [{"ssn": "<SSN>"}, {"ssn": "<SSN>"}]


def test_a_map_of_strings_is_scanned_by_its_keys(redactor, tmp_path):
    schema = record_schema(
        {"name": "attrs", "type": {"type": "map", "values": "string"}}
    )
    src = write(tmp_path, schema, [{"attrs": {"routing_number": ABA, "qty": ABA}}])
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records[0]["attrs"]["routing_number"] == "<BANK_ACCOUNT_NUMBER>"
    assert records[0]["attrs"]["qty"] == ABA
    assert result.findings_total == 1


def test_an_array_of_strings_is_scanned_element_by_element(redactor, tmp_path):
    schema = record_schema(
        {"name": "ssn", "type": {"type": "array", "items": "string"}}
    )
    src = write(tmp_path, schema, [{"ssn": [SSN, "nothing", SSN]}])
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records == [{"ssn": ["<SSN>", "nothing", "<SSN>"]}]
    assert result.findings_total == 2


def test_five_hundred_records_all_redact(redactor, tmp_path):
    schema = record_schema({"name": "id", "type": "string"}, optional("routing_number"))
    records = [{"id": f"c{i:05d}", "routing_number": ABA} for i in range(500)]
    result, (out, _s, _c) = run(redactor, write(tmp_path, schema, records), tmp_path)
    assert result.findings_total == 500
    assert {r["routing_number"] for r in out} == {"<BANK_ACCOUNT_NUMBER>"}


def test_five_hundred_records_under_qty_redact_in_none_of_them(redactor, tmp_path):
    schema = record_schema({"name": "id", "type": "string"}, optional("qty"))
    records = [{"id": f"c{i:05d}", "qty": ABA} for i in range(500)]
    result, (out, _s, _c) = run(
        redactor, write(tmp_path, schema, records), tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert result.findings_total == 0
    assert {r["qty"] for r in out} == {ABA}


# -------------------------------------------------------- bytes versus fixed


def test_a_bytes_field_holding_utf8_is_scanned(redactor, tmp_path):
    schema = record_schema({"name": "blob", "type": "bytes"})
    src = write(tmp_path, schema, [{"blob": f"ssn {SSN}".encode()}])
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records == [{"blob": b"ssn <SSN>"}]
    assert result.findings_total == 1


def test_a_bytes_field_that_is_not_utf8_is_left_alone(redactor, tmp_path):
    schema = record_schema(optional("ssn"), {"name": "blob", "type": "bytes"})
    src = write(tmp_path, schema, [{"ssn": SSN, "blob": b"\xff\xfe\x00"}])
    _, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records[0]["blob"] == b"\xff\xfe\x00"


def test_a_fixed_field_is_skipped_because_a_mask_would_not_fit(
    redactor, tmp_path
):
    """`fixed` is a declared width. A 5-character mask in a fixed(11) makes the
    file unwritable, so the field is skipped and the skip is documented."""
    schema = record_schema(
        optional("note"),
        {"name": "tag", "type": {"type": "fixed", "name": "Tag", "size": 11}},
    )
    src = write(
        tmp_path, schema, [{"note": f"ssn {SSN}", "tag": SSN.encode()}]
    )
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records[0]["tag"] == SSN.encode()
    assert records[0]["note"] == "ssn <SSN>"
    assert result.findings_total == 1


# ---------------------------------------------------------- schema and codec


def test_the_schema_comes_back_identical(redactor, tmp_path):
    schema = record_schema(
        {"name": "id", "type": "string"},
        {"name": "count", "type": "long"},
        {"name": "ratio", "type": "double"},
        {"name": "flag", "type": "boolean"},
        optional("ssn"),
        {"name": "nested", "type": record_schema(optional("note"), name="N")},
    )
    src = write(
        tmp_path, schema,
        [{"id": "c1", "count": 1000, "ratio": 3.5, "flag": True,
          "ssn": SSN, "nested": {"note": "hello"}}],
    )
    _before, written, _codec = read(src)
    _, (records, after, _c) = run(redactor, src, tmp_path)
    assert after == written
    assert records[0]["count"] == 1000
    assert records[0]["ratio"] == 3.5
    assert records[0]["flag"] is True


@pytest.mark.parametrize("codec", ["null", "deflate"])
def test_the_codec_is_carried_over(redactor, tmp_path, codec):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [{"ssn": SSN}] * 50, codec=codec)
    _, (_records, _schema, out_codec) = run(redactor, src, tmp_path)
    assert out_codec == codec


def test_user_metadata_survives(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(
        tmp_path, schema, [{"ssn": SSN}], metadata={"origin": "batch-42"}
    )
    run(redactor, src, tmp_path)
    with open(tmp_path / "out.avro", "rb") as fo:
        reader = fastavro.reader(fo)
        assert dict(reader.metadata).get("origin") == "batch-42"


def test_record_order_is_preserved_across_many_blocks(redactor, tmp_path):
    schema = record_schema({"name": "id", "type": "string"}, optional("ssn"))
    ids = [f"c{i:06d}" for i in range(3_000)]
    records = [{"id": i, "ssn": SSN} for i in ids]
    src = write(tmp_path, schema, records, sync_interval=1_000)
    _, (out, _s, _c) = run(
        redactor, src, tmp_path,
        options=RedactOptions(batch_units=64, batch_chars=512),
    )
    assert [r["id"] for r in out] == ids


# ------------------------------------------------------------- edge shapes


def test_a_file_with_no_records_at_all(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [])
    out = tmp_path / "out.avro"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out)
    assert result.units_scanned == 0
    records, written, _c = read(out)
    assert records == []
    assert written == read(src)[1]


def test_a_single_field_record(redactor, tmp_path):
    schema = record_schema({"name": "note", "type": "string"})
    src = write(tmp_path, schema, [{"note": f"ssn {SSN}"}])
    _, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records == [{"note": "ssn <SSN>"}]


def test_null_and_empty_values_survive(redactor, tmp_path):
    schema = record_schema(optional("ssn"), optional("empty"))
    src = write(
        tmp_path, schema,
        [{"ssn": SSN, "empty": None}, {"ssn": "", "empty": None}],
    )
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records == [
        {"ssn": "<SSN>", "empty": None},
        {"ssn": "", "empty": None},
    ]
    assert result.findings_total == 1


def test_a_value_that_is_already_the_mask_token(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [{"ssn": "<SSN>"}, {"ssn": SSN}])
    result, (records, _s, _c) = run(redactor, src, tmp_path)
    assert result.findings_total == 1
    assert [r["ssn"] for r in records] == ["<SSN>", "<SSN>"]


def test_unicode_values_round_trip(redactor, tmp_path):
    schema = record_schema({"name": "name", "type": "string"}, optional("ssn"))
    src = write(tmp_path, schema, [{"name": "café ☕", "ssn": SSN}])
    _, (records, _s, _c) = run(redactor, src, tmp_path)
    assert records[0]["name"] == "café ☕"


# --------------------------------------------------------------- refusals


def test_a_truncated_file_is_refused_and_writes_nothing(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    good = write(tmp_path, schema, [{"ssn": SSN}] * 200, name="whole.avro")
    src = tmp_path / "cut.avro"
    src.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    out = tmp_path / "out-cut.avro"
    with pytest.raises(MalformedDocumentError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_a_header_that_is_not_avro_is_refused(redactor, tmp_path):
    src = tmp_path / "fake.avro"
    src.write_text(f"name,ssn\nAlice,{SSN}\n", encoding="utf-8")
    with pytest.raises(MalformedDocumentError, match="fastavro cannot read"):
        redactor.redact_file(src, output_path=tmp_path / "o.avro")


def test_an_avro_wearing_a_csv_extension_is_refused(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [{"ssn": SSN}])
    renamed = tmp_path / "data.csv"
    renamed.write_bytes(src.read_bytes())
    with pytest.raises(FormatMismatchError, match="magic bytes"):
        redactor.redact_file(renamed)


def test_a_block_that_expands_too_far_is_refused(redactor, tmp_path):
    """Each block declares its compressed size and yields its decompressed
    buffer, so the ratio is known as the file is read."""
    schema = record_schema({"name": "pad", "type": "string"})
    src = write(
        tmp_path, schema, [{"pad": "x" * 4096}] * 2_000,
        codec="deflate", sync_interval=1 << 20,
    )
    with pytest.raises(UnsafeDocumentError, match="max_archive_expansion"):
        redactor.redact_file(
            src,
            output_path=tmp_path / "o.avro",
            options=RedactOptions(limits=Limits(max_archive_expansion=2)),
        )


def test_an_ordinary_file_is_nowhere_near_the_expansion_cap(redactor, tmp_path):
    schema = record_schema({"name": "id", "type": "string"}, optional("routing_number"))
    records = [{"id": f"c{i:06d}", "routing_number": ABA} for i in range(2_000)]
    src = write(tmp_path, schema, records, codec="deflate")
    result, _ = run(redactor, src, tmp_path)
    assert result.findings_total == 2_000


# ------------------------------------------------------------ result shape


def test_the_result_reports_bytes_and_the_input_is_untouched(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [{"ssn": SSN}])
    before = src.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src)
    assert result.redacted_text is None
    assert result.encoding == "binary"
    assert src.read_bytes() == before
    assert read(io.BytesIO(result.redacted_bytes))[0] == [{"ssn": "<SSN>"}]


def test_the_report_carries_no_plaintext_and_names_the_record(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [{"ssn": "nothing"}, {"ssn": SSN}])
    result, _ = run(redactor, src, tmp_path)
    dumped = result.report.to_json()
    assert SSN not in dumped
    assert "sha256:" in dumped
    assert any("record 2" in rec.address for rec in result.report.records)


def test_plaintext_in_the_report_is_still_opt_in(redactor, tmp_path):
    schema = record_schema(optional("ssn"))
    src = write(tmp_path, schema, [{"ssn": SSN}])
    result, _ = run(
        redactor, src, tmp_path,
        options=RedactOptions(report=ReportOptions(include_plaintext_values=True)),
    )
    assert result.report.contains_plaintext
    assert SSN in result.report.to_json()


# --------------------------------------------------------------- streaming


@pytest.mark.slow
def test_the_traced_peak_does_not_track_the_record_count(redactor, tmp_path):
    """Blocks stream: 5x the records at the same block size, the same peak."""
    schema = record_schema({"name": "id", "type": "string"}, optional("qty"))
    peaks = {}
    options = RedactOptions(
        warn_on_zero_findings=False, batch_units=200, batch_chars=8192
    )
    for count in (20_000, 100_000):
        records = [{"id": f"c{i:07d}", "qty": ABA} for i in range(count)]
        src = write(
            tmp_path, schema, records, name=f"n{count}.avro", sync_interval=1 << 14
        )
        tracemalloc.start(1)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                redactor.redact_file(
                    src, output_path=tmp_path / f"o{count}.avro", options=options
                )
            peaks[count] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peaks[100_000] < peaks[20_000] * 1.5, peaks
