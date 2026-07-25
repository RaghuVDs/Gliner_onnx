"""CSV and TSV: the header has to reach the last row, and the file has to survive.

The first test in this file is the regression the whole ambient-context
mechanism exists for. Everything after it is the fidelity claim `AdapterSpec`
makes for these formats — same dialect, same rows, same columns, same values —
and the ways real CSV breaks a parser that assumes otherwise.
"""
from __future__ import annotations

import csv
import io
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import MalformedDocumentError

ABA = "021000021"
SSN = "123-45-6789"
PAN = "4111111111111111"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def write(tmp_path, name, text, encoding="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
    return p


def redact(redactor, path, tmp_path, **kw):
    out = tmp_path / f"out-{path.name}"
    result = redactor.redact_file(path, output_path=out, **kw)
    return result, out.read_text(encoding="utf-8")


# ----------------------------------------------------- the ambient regression


def test_five_hundred_rows_under_a_routing_number_header_are_all_redacted(
    redactor, tmp_path
):
    """The failure this exists to prevent: row 1 redacted, row 500 in the clear."""
    rows = ["customer_id,routing_number"] + [f"c{i:04d},{ABA}" for i in range(500)]
    src = write(tmp_path, "bank.csv", "\n".join(rows) + "\n")
    result, text = redact(redactor, src, tmp_path)
    assert text.count("<BANK_ACCOUNT_NUMBER>") == 500
    assert ABA not in text.split("\n", 1)[1]  # header still says routing_number
    assert result.findings_total == 500


def test_the_same_digits_under_a_qty_header_are_left_alone(redactor, tmp_path):
    """The precision direction. An unrelated column name must not redact."""
    rows = ["customer_id,qty"] + [f"c{i:04d},{ABA}" for i in range(500)]
    src = write(tmp_path, "qty.csv", "\n".join(rows) + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, text = redact(redactor, src, tmp_path)
    assert text.count(ABA) == 500
    assert "<BANK_ACCOUNT_NUMBER>" not in text
    assert result.findings_total == 0


def test_camel_case_headers_work_too(redactor, tmp_path):
    rows = ["id,routingNumber"] + [f"c{i},{ABA}" for i in range(20)]
    src = write(tmp_path, "camel.csv", "\n".join(rows) + "\n")
    _, text = redact(redactor, src, tmp_path)
    assert text.count("<BANK_ACCOUNT_NUMBER>") == 20


def test_report_addresses_name_the_row_and_column(redactor, tmp_path):
    src = write(tmp_path, "a.csv", f"name,ssn\nAlice,{SSN}\n")
    result, _ = redact(redactor, src, tmp_path)
    record = result.report.records[0]
    assert record.address == "row 2, column ssn"
    assert result.report.by_column == {"ssn": 1}


def test_report_carries_no_plaintext_by_default(redactor, tmp_path):
    src = write(tmp_path, "a.csv", f"name,ssn\nAlice,{SSN}\n")
    result, _ = redact(redactor, src, tmp_path)
    assert SSN not in result.report.to_json()


# ----------------------------------------------------------------- fidelity


def test_round_trip_preserves_rows_columns_and_untouched_values(redactor, tmp_path):
    rows = [
        ["id", "name", "note"],
        ["1", "Alice", "nothing here"],
        ["2", "Bob", "still nothing"],
        ["3", "Carol", "12.50"],
    ]
    src = tmp_path / "plain.csv"
    with open(src, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, text = redact(redactor, src, tmp_path)
    assert list(csv.reader(text.splitlines())) == rows


def test_quoted_fields_with_newlines_quotes_and_separators_survive(redactor, tmp_path):
    rows = [
        ["id", "ssn", "note"],
        ["1", SSN, 'he said "hi", then\nleft'],
        ["2", "", "a,b,c"],
    ]
    src = tmp_path / "quoted.csv"
    with open(src, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    _, text = redact(redactor, src, tmp_path)
    got = list(csv.reader(io.StringIO(text)))  # not splitlines: a field has a newline
    assert got[1][2] == 'he said "hi", then\nleft'
    assert got[2][2] == "a,b,c"
    assert got[1][1] == "<SSN>"


def test_the_delimiter_is_sniffed_and_preserved(redactor, tmp_path):
    src = write(tmp_path, "semi.csv", f"id;ssn\n1;{SSN}\n2;{SSN}\n")
    _, text = redact(redactor, src, tmp_path)
    assert text.splitlines()[1] == "1;<SSN>"


def test_the_caller_can_override_the_delimiter(redactor, tmp_path):
    src = write(tmp_path, "pipe.csv", f"id|ssn\n1|{SSN}\n")
    _, text = redact(
        redactor, src, tmp_path, options=RedactOptions(csv_delimiter="|")
    )
    assert text.splitlines()[1] == "1|<SSN>"


def test_tsv_never_sniffs_its_delimiter(redactor, tmp_path):
    """A TSV full of commas is still tab-separated; the name says so."""
    src = write(tmp_path, "a.tsv", f"id\tssn\n1,2,3\t{SSN}\n")
    result, text = redact(redactor, src, tmp_path)
    assert result.format == "tsv"
    assert text.splitlines()[1] == "1,2,3\t<SSN>"


def test_line_endings_follow_the_file_not_the_csv_module_default(redactor, tmp_path):
    """csv.writer defaults to CRLF; rewriting every line of an LF file is a diff."""
    src = write(tmp_path, "lf.csv", f"id,ssn\n1,{SSN}\n")
    _, text = redact(redactor, src, tmp_path)
    assert "\r\n" not in text

    src_crlf = write(tmp_path, "crlf.csv", f"id,ssn\r\n1,{SSN}\r\n")
    out = tmp_path / "crlf-out.csv"
    redactor.redact_file(src_crlf, output_path=out)
    assert b"\r\n" in out.read_bytes()


def test_newline_policy_overrides_the_detected_ending(redactor, tmp_path):
    src = write(tmp_path, "lf2.csv", f"id,ssn\n1,{SSN}\n")
    out = tmp_path / "out.csv"
    redactor.redact_file(
        src, output_path=out, options=RedactOptions(newline="crlf")  # type: ignore[arg-type]
    )
    assert out.read_bytes() == b"id,ssn\r\n1,<SSN>\r\n"


# ------------------------------------------------------------------- headers


def test_a_header_row_is_scanned_too(redactor, tmp_path):
    """Header detection is a guess. The safe wrong answer redacts a header;
    the unsafe one writes row 1 through untouched."""
    src = write(tmp_path, "h.csv", f"{SSN},name\n1,Alice\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, text = redact(redactor, src, tmp_path)
    assert SSN not in text


def test_headerless_files_still_redact_every_row(redactor, tmp_path):
    src = write(tmp_path, "noheader.csv", f"1,{SSN}\n2,{SSN}\n3,{SSN}\n")
    _, text = redact(redactor, src, tmp_path, options=RedactOptions(csv_has_header=False))
    assert text.count("<SSN>") == 3


def test_has_header_can_be_forced(redactor, tmp_path):
    src = write(tmp_path, "forced.csv", f"routing_number\n{ABA}\n{ABA}\n")
    _, text = redact(
        redactor, src, tmp_path, options=RedactOptions(csv_has_header=True)
    )
    assert text.count("<BANK_ACCOUNT_NUMBER>") == 2


def test_rows_longer_than_the_header_do_not_crash(redactor, tmp_path):
    src = write(tmp_path, "ragged.csv", f"id,ssn\n1,{SSN},extra,{SSN}\n")
    _, text = redact(redactor, src, tmp_path)
    assert text.count("<SSN>") == 2


# --------------------------------------------------------------- degenerate


def test_empty_file(redactor, tmp_path):
    src = write(tmp_path, "empty.csv", "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, text = redact(redactor, src, tmp_path)
    assert text == ""
    assert result.units_scanned == 0


def test_header_only_file(redactor, tmp_path):
    src = write(tmp_path, "hdr.csv", "id,ssn,routing_number\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, text = redact(redactor, src, tmp_path)
    assert text.strip() == "id,ssn,routing_number"


def test_single_cell(redactor, tmp_path):
    src = write(tmp_path, "one.csv", f"{SSN}\n")
    _, text = redact(redactor, src, tmp_path)
    assert text.strip() == "<SSN>"


def test_one_column_many_rows(redactor, tmp_path):
    src = write(tmp_path, "col.csv", "ssn\n" + f"{SSN}\n" * 10)
    _, text = redact(redactor, src, tmp_path)
    assert text.count("<SSN>") == 10


def test_blank_lines_are_preserved_as_empty_rows(redactor, tmp_path):
    src = write(tmp_path, "blank.csv", f"id,ssn\n\n1,{SSN}\n")
    _, text = redact(redactor, src, tmp_path)
    assert list(csv.reader(text.splitlines())) == [["id", "ssn"], [], ["1", "<SSN>"]]


def test_a_cell_that_is_already_a_mask_token_passes_through(redactor, tmp_path):
    """`<SSN>` as literal input must not be mistaken for our own output."""
    src = write(tmp_path, "mask.csv", f"id,ssn\n1,<SSN>\n2,{SSN}\n")
    result, text = redact(redactor, src, tmp_path)
    assert text.count("<SSN>") == 2
    assert result.findings_total == 1  # only the real one


# ------------------------------------------------------------------ hostile


def test_a_field_larger_than_the_csv_limit_is_reported_not_swallowed(
    redactor, tmp_path
):
    src = write(tmp_path, "huge.csv", 'id,note\n1,"' + "x" * 200 + "\n")
    old = csv.field_size_limit(64)
    try:
        with pytest.raises(MalformedDocumentError, match="malformed CSV at row"):
            redact(redactor, src, tmp_path)
    finally:
        csv.field_size_limit(old)


def test_a_truncated_quoted_field_reads_to_end_of_file(redactor, tmp_path):
    """csv's documented behaviour; the point is that it does not lose data."""
    src = write(tmp_path, "trunc.csv", f'id,ssn\n1,"{SSN}\n')
    _, text = redact(redactor, src, tmp_path)
    assert "<SSN>" in text


def test_utf16_csv_is_decoded_from_its_bom(redactor, tmp_path):
    src = write(tmp_path, "u16.csv", f"id,ssn\n1,{SSN}\n", encoding="utf-16")
    result = redactor.redact_file(src)
    assert result.encoding == "utf-16"
    assert "<SSN>" in (result.redacted_text or "")


def test_latin1_csv_needs_an_explicit_encoding_and_says_so(redactor, tmp_path):
    from amex_pii_redactor.errors import DecodeError

    src = write(tmp_path, "l1.csv", f"id,ssn,note\n1,{SSN},caf\xe9\n", encoding="latin-1")
    with pytest.raises(DecodeError, match="could not decode"):
        redactor.redact_file(src)
    result = redactor.redact_file(src, encoding="latin-1")
    assert "café" in (result.redacted_text or "")
    assert "<SSN>" in (result.redacted_text or "")


# --------------------------------------------------------------- invariants


@pytest.mark.parametrize("batch_chars", [16, 128, 4096, 1_000_000])
def test_batch_size_does_not_change_the_output(redactor, tmp_path, batch_chars):
    """`batch_chars` is a memory knob. If it moved a finding it would be a
    correctness knob nobody knew they were turning."""
    rows = ["id,routing_number,note"] + [
        f"{i},{ABA},row {i} has nothing else" for i in range(60)
    ]
    src = write(tmp_path, f"b{batch_chars}.csv", "\n".join(rows) + "\n")
    out = tmp_path / f"o{batch_chars}.csv"
    redactor.redact_file(
        src, output_path=out, options=RedactOptions(batch_chars=batch_chars)
    )
    assert out.read_bytes() == _reference(redactor, tmp_path, rows)


def _reference(redactor, tmp_path, rows):
    src = tmp_path / "reference.csv"
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out = tmp_path / "reference-out.csv"
    redactor.redact_file(src, output_path=out)
    return out.read_bytes()


def test_input_file_is_never_modified(redactor, tmp_path):
    src = write(tmp_path, "src.csv", f"id,ssn\n1,{SSN}\n")
    before = src.read_bytes()
    redact(redactor, src, tmp_path)
    assert src.read_bytes() == before


def test_findings_are_not_claimed_as_document_absolute(redactor, tmp_path):
    """A re-serializing format has no stable document offsets, and must not
    hand out plausible-looking ones."""
    src = write(tmp_path, "abs.csv", f"id,ssn\n1,{SSN}\n")
    result, _ = redact(redactor, src, tmp_path)
    assert not result.document_findings
    assert result.findings == ()
    assert result.findings_total == 1
