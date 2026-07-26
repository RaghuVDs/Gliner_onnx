"""Legacy .xls: read and report, or convert out. Never a file that lies.

xlrd 2.x cannot write, so this adapter's whole design question is what happens
when someone asks for output. Both of the quiet answers are worse than an
error: writing an `.xls`-named file that is not an `.xls` breaks a pipeline
downstream, and writing an empty one leaves a leak nobody notices.

Fixtures are built with `xlwt` (the `dev` extra) because the library under test
has no writer to build them with.
"""
from __future__ import annotations

import io
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import (
    FormatMismatchError,
    MalformedDocumentError,
    ReadOnlyFormatError,
)

xlrd = pytest.importorskip("xlrd", reason="the xls extra is not installed")
xlwt = pytest.importorskip("xlwt", reason="xlwt (dev extra) builds the fixtures")
openpyxl = pytest.importorskip("openpyxl", reason="the xlsx extra is not installed")

ABA = "021000021"
SSN = "123-45-6789"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def book(tmp_path, name="in.xls", sheets=(("Sheet1", ()),)):
    """Write an .xls. ``sheets`` is ((title, rows), ...)."""
    wb = xlwt.Workbook()
    for title, rows in sheets:
        ws = wb.add_sheet(title)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                if value is not None:
                    ws.write(r, c, value)
    path = tmp_path / name
    wb.save(str(path))
    return path


def analyze(redactor, src, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return redactor.redact_file(src, **kw)


def convert(redactor, src, out, target, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return redactor.redact_file(
            src, output_path=out, options=RedactOptions(convert_to=target, **kw)
        )


# ----------------------------------------------------------- analyze only


def test_reading_an_xls_reports_without_writing_anything(redactor, tmp_path):
    src = book(
        tmp_path,
        sheets=(("Accounts", [("name", "routing_number"), ("Alice", ABA)]),),
    )
    result = analyze(redactor, src)
    assert result.format == "xls"
    assert result.findings_total == 1
    assert result.report.by_sde.get("SDE_02") == 1


def test_analyze_returns_no_document_in_either_width(redactor, tmp_path):
    """An empty string would read as "the document was empty", and that is the
    one answer a redaction result must never be able to guess."""
    src = book(tmp_path, sheets=(("S", [("ssn",), (SSN,)]),))
    result = analyze(redactor, src)
    assert result.redacted_text is None
    assert result.redacted_bytes is None


def test_asking_for_output_without_a_conversion_is_refused(redactor, tmp_path):
    src = book(tmp_path, sheets=(("S", [("ssn",), (SSN,)]),))
    out = tmp_path / "out.xls"
    with pytest.raises(ReadOnlyFormatError, match="convert_to"):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_the_refusal_names_both_conversions_it_will_do(redactor, tmp_path):
    src = book(tmp_path, sheets=(("S", [("ssn",), (SSN,)]),))
    with pytest.raises(ReadOnlyFormatError) as caught:
        redactor.redact_file(src, output_path=tmp_path / "out.xls")
    assert "xlsx" in str(caught.value) and "csv" in str(caught.value)


def test_an_unsupported_conversion_target_is_refused(redactor, tmp_path):
    src = book(tmp_path, sheets=(("S", [("ssn",), (SSN,)]),))
    with pytest.raises(ReadOnlyFormatError, match="convert_to must be one of"):
        convert(redactor, src, tmp_path / "out.xml", "xml")


# -------------------------------------------------------- convert to xlsx


def test_converting_to_xlsx_writes_the_redacted_workbook(redactor, tmp_path):
    src = book(
        tmp_path,
        sheets=(("Accounts", [("name", "routing_number", "qty"),
                              ("Alice", ABA, ABA)]),),
    )
    out = tmp_path / "out.xlsx"
    result = convert(redactor, src, out, "xlsx")
    assert result.findings_total == 1
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["Accounts"]
    assert [c.value for c in wb["Accounts"][2]] == ["Alice", "<BANK_ACCOUNT_NUMBER>", ABA]


def test_every_sheet_survives_the_conversion_in_order(redactor, tmp_path):
    src = book(
        tmp_path,
        sheets=(
            ("first", [("routing_number",), (ABA,)]),
            ("second", [("qty",), (ABA,)]),
            ("third", [("note",), ("nothing",)]),
        ),
    )
    out = tmp_path / "multi.xlsx"
    convert(redactor, src, out, "xlsx")
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["first", "second", "third"]
    assert wb["first"]["A2"].value == "<BANK_ACCOUNT_NUMBER>"
    assert wb["second"]["A2"].value == ABA


def test_cell_types_survive_the_conversion(redactor, tmp_path):
    import datetime as dt

    wb = xlwt.Workbook()
    ws = wb.add_sheet("S")
    for c, name in enumerate(["ssn", "count", "flag", "when"]):
        ws.write(0, c, name)
    ws.write(1, 0, SSN)
    ws.write(1, 1, 1000)
    ws.write(1, 2, True)
    style = xlwt.easyxf(num_format_str="YYYY-MM-DD")
    ws.write(1, 3, dt.datetime(2024, 1, 15), style)  # noqa: DTZ001
    src = tmp_path / "types.xls"
    wb.save(str(src))

    out = tmp_path / "types.xlsx"
    convert(redactor, src, out, "xlsx")
    row = list(openpyxl.load_workbook(out)["S"].iter_rows())[1]
    # BIFF stores every scalar as a double, so an unconverted copy turns the
    # TRUE column into a column of ones and the count column into decimals.
    assert row[0].value == "<SSN>"
    assert row[1].value == 1000 and isinstance(row[1].value, int)
    assert row[2].value is True
    assert row[3].value == dt.datetime(2024, 1, 15)  # noqa: DTZ001
    assert row[3].number_format == "yyyy-mm-dd hh:mm:ss"


def test_the_converted_file_reports_bytes(redactor, tmp_path):
    src = book(tmp_path, sheets=(("S", [("ssn",), (SSN,)]),))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(
            src, options=RedactOptions(convert_to="xlsx")
        )
    assert result.redacted_text is None
    assert openpyxl.load_workbook(io.BytesIO(result.redacted_bytes))


# --------------------------------------------------------- convert to csv


def test_converting_a_single_sheet_to_csv(redactor, tmp_path):
    src = book(
        tmp_path,
        sheets=(("S", [("name", "routing_number"), ("Alice", ABA)]),),
    )
    out = tmp_path / "out.csv"
    convert(redactor, src, out, "csv")
    assert out.read_text(encoding="utf-8") == (
        "name,routing_number\nAlice,<BANK_ACCOUNT_NUMBER>\n"
    )


def test_a_whole_number_does_not_gain_a_decimal_point(redactor, tmp_path):
    """Every integer in a BIFF file is a float. `1000.0` in a column of counts
    is a change to the data as far as anything reading the CSV is concerned."""
    src = book(tmp_path, sheets=(("S", [("ssn", "count"), (SSN, 1000)]),))
    out = tmp_path / "n.csv"
    convert(redactor, src, out, "csv")
    assert out.read_text(encoding="utf-8").splitlines()[1] == "<SSN>,1000"


def test_a_multi_sheet_workbook_is_not_flattened_into_one_csv(
    redactor, tmp_path
):
    src = book(
        tmp_path,
        sheets=(("a", [("ssn",), (SSN,)]), ("b", [("ssn",), (SSN,)])),
    )
    out = tmp_path / "flat.csv"
    with pytest.raises(ReadOnlyFormatError, match="2-sheet workbook"):
        convert(redactor, src, out, "csv")
    assert not out.exists()


def test_the_csv_conversion_writes_utf8_whatever_the_workbook_held(
    redactor, tmp_path
):
    """A binary input has no encoding to carry over; "binary" is not a codec."""
    src = book(tmp_path, sheets=(("S", [("name", "ssn"), ("café ☕", SSN)]),))
    out = tmp_path / "u.csv"
    convert(redactor, src, out, "csv")
    assert "café ☕" in out.read_text(encoding="utf-8")


# ------------------------------------------------------------- as context


def test_the_header_row_and_sheet_name_are_both_context(redactor, tmp_path):
    src = book(tmp_path, sheets=(("Routing Numbers", [("value",), (ABA,)]),))
    out = tmp_path / "ctx.xlsx"
    result = convert(redactor, src, out, "xlsx")
    assert result.findings_total == 1
    assert openpyxl.load_workbook(out)["Routing Numbers"]["A2"].value == (
        "<BANK_ACCOUNT_NUMBER>"
    )


def test_five_hundred_rows_all_redact(redactor, tmp_path):
    rows = [("id", "routing_number")] + [(f"c{i:05d}", ABA) for i in range(500)]
    src = book(tmp_path, name="many.xls", sheets=(("S", rows),))
    result = analyze(redactor, src)
    assert result.findings_total == 500


def test_five_hundred_rows_under_qty_redact_in_none_of_them(redactor, tmp_path):
    rows = [("id", "qty")] + [(f"c{i:05d}", ABA) for i in range(500)]
    src = book(tmp_path, name="manyq.xls", sheets=(("S", rows),))
    result = analyze(
        redactor, src, options=RedactOptions(warn_on_zero_findings=False)
    )
    assert result.findings_total == 0


# ------------------------------------------------------------ edge shapes


def test_an_empty_workbook_scans_nothing(redactor, tmp_path):
    src = book(tmp_path, name="empty.xls", sheets=(("S", []),))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src)
    assert result.units_scanned == 0
    assert result.findings_total == 0


def test_a_single_cell_workbook(redactor, tmp_path):
    src = book(tmp_path, name="one.xls", sheets=(("S", [(f"ssn {SSN}",)]),))
    out = tmp_path / "one.csv"
    convert(redactor, src, out, "csv")
    assert out.read_text(encoding="utf-8") == "ssn <SSN>\n"


def test_one_column_of_five_hundred(redactor, tmp_path):
    rows = [("routing_number",)] + [(ABA,)] * 500
    src = book(tmp_path, name="col.xls", sheets=(("S", rows),))
    assert analyze(redactor, src).findings_total == 500


def test_an_all_empty_column_survives(redactor, tmp_path):
    rows = [("ssn", "empty")] + [(SSN, None)] * 5
    src = book(tmp_path, name="nulls.xls", sheets=(("S", rows),))
    out = tmp_path / "nulls.csv"
    result = convert(redactor, src, out, "csv")
    assert result.findings_total == 5
    assert all(
        line.endswith(",") for line in out.read_text(encoding="utf-8").splitlines()[1:]
    )


def test_a_cell_that_already_holds_the_mask_token(redactor, tmp_path):
    src = book(
        tmp_path, name="mask.xls", sheets=(("S", [("ssn",), ("<SSN>",), (SSN,)]),)
    )
    assert analyze(redactor, src).findings_total == 1


# --------------------------------------------------------------- refusals


def test_a_truncated_workbook_is_refused_and_writes_nothing(redactor, tmp_path):
    good = book(tmp_path, name="whole.xls", sheets=(("S", [("ssn",), (SSN,)]),))
    src = tmp_path / "cut.xls"
    src.write_bytes(good.read_bytes()[: good.stat().st_size // 3])
    out = tmp_path / "cut.xlsx"
    with pytest.raises(MalformedDocumentError, match="xlrd cannot read"):
        convert(redactor, src, out, "xlsx")
    assert not out.exists()


def test_a_csv_wearing_an_xls_extension_is_refused(redactor, tmp_path):
    src = tmp_path / "fake.xls"
    src.write_text(f"name,ssn\nAlice,{SSN}\n", encoding="utf-8")
    with pytest.raises(MalformedDocumentError, match="xlrd cannot read"):
        redactor.redact_file(src)


def test_an_xls_wearing_a_csv_extension_is_refused(redactor, tmp_path):
    src = book(tmp_path, name="book.xls", sheets=(("S", [("ssn",), (SSN,)]),))
    renamed = tmp_path / "book.csv"
    renamed.write_bytes(src.read_bytes())
    with pytest.raises(FormatMismatchError, match="magic bytes"):
        redactor.redact_file(renamed)


def test_an_xlsx_wearing_an_xls_extension_is_refused(redactor, tmp_path):
    """The OLE2 magic and the zip magic disagree, and dispatch says so first."""
    wb = openpyxl.Workbook()
    wb.active.append([SSN])
    renamed = tmp_path / "modern.xls"
    wb.save(renamed)
    with pytest.raises(FormatMismatchError, match="magic bytes say 'xlsx'"):
        redactor.redact_file(renamed)


def test_the_input_workbook_is_never_modified(redactor, tmp_path):
    src = book(tmp_path, name="src.xls", sheets=(("S", [("ssn",), (SSN,)]),))
    before = src.read_bytes()
    convert(redactor, src, tmp_path / "src.xlsx", "xlsx")
    assert src.read_bytes() == before


def test_the_report_carries_no_plaintext(redactor, tmp_path):
    src = book(tmp_path, name="rep.xls", sheets=(("S", [("ssn",), (SSN,)]),))
    result = analyze(redactor, src)
    dumped = result.report.to_json()
    assert SSN not in dumped
    assert "sha256:" in dumped
