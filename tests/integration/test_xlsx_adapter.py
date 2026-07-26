"""Excel: string cells are data, formulas are code, and types are not ours.

Three failure modes are specific to a workbook. Retyping a numeric cell into a
string breaks every formula that reads it. Splicing a mask into a formula cell
produces a file Excel refuses to open — and `cell.value` hands you the formula
source as a plain `str`, so the naive loop does exactly that. And the file is a
zip, so it can be a bomb.
"""
from __future__ import annotations

import datetime as dt
import io
import warnings
import zipfile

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

openpyxl = pytest.importorskip("openpyxl", reason="the xlsx extra is not installed")

ABA = "021000021"
SSN = "123-45-6789"

#: Excel dates are naive by definition -- an OOXML serial date carries no
#: timezone, and openpyxl refuses a tz-aware datetime outright. DTZ001 is
#: about wall-clock bugs in application code, not about a format fixture.
WHEN = dt.datetime(2024, 1, 15)  # noqa: DTZ001


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def book(tmp_path, name="in.xlsx", rows=(), title="Sheet1"):
    path = tmp_path / name
    wb = openpyxl.Workbook()
    wb.active.title = title
    for row in rows:
        wb.active.append(list(row))
    wb.save(path)
    wb.close()
    return path


def run(redactor, src, tmp_path, **kw):
    out = tmp_path / f"out-{src.name}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out, **kw)
    return result, openpyxl.load_workbook(out)


def values(sheet):
    return [[cell.value for cell in row] for row in sheet.iter_rows()]


# ------------------------------------------------------- header as context


def test_the_header_row_is_what_makes_a_column_recognisable(redactor, tmp_path):
    src = book(tmp_path, rows=[("name", "routing_number"), ("Alice", ABA)])
    _, wb = run(redactor, src, tmp_path)
    assert values(wb["Sheet1"])[1] == ["Alice", "<BANK_ACCOUNT_NUMBER>"]


def test_the_same_digits_under_qty_are_left_alone(redactor, tmp_path):
    src = book(tmp_path, rows=[("name", "qty"), ("Alice", ABA)])
    result, wb = run(
        redactor, src, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert values(wb["Sheet1"])[1] == ["Alice", ABA]
    assert result.findings_total == 0


def test_the_sheet_name_is_context_too(redactor, tmp_path):
    """A tab called "Routing Numbers" says what its column holds when the
    header row only says "value"."""
    src = book(tmp_path, title="Routing Numbers", rows=[("value",), (ABA,)])
    _, wb = run(redactor, src, tmp_path)
    assert values(wb["Routing Numbers"])[1] == ["<BANK_ACCOUNT_NUMBER>"]


def test_five_hundred_rows_all_redact_however_far_from_the_header(
    redactor, tmp_path
):
    rows = [("id", "routing_number")] + [(f"c{i:05d}", ABA) for i in range(500)]
    src = book(tmp_path, rows=rows)
    result, wb = run(redactor, src, tmp_path)
    body = values(wb["Sheet1"])[1:]
    assert len(body) == 500
    assert all(row[1] == "<BANK_ACCOUNT_NUMBER>" for row in body)
    assert result.findings_total == 500


def test_five_hundred_rows_under_qty_redact_in_none_of_them(redactor, tmp_path):
    rows = [("id", "qty")] + [(f"c{i:05d}", ABA) for i in range(500)]
    src = book(tmp_path, name="q.xlsx", rows=rows)
    result, wb = run(
        redactor, src, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert result.findings_total == 0
    assert all(row[1] == ABA for row in values(wb["Sheet1"])[1:])


def test_each_sheet_keeps_its_own_header(redactor, tmp_path):
    src = tmp_path / "multi.xlsx"
    wb = openpyxl.Workbook()
    wb.active.title = "A"
    wb.active.append(["routing_number"])
    wb.active.append([ABA])
    second = wb.create_sheet("B")
    second.append(["qty"])
    second.append([ABA])
    wb.save(src)
    _, out = run(redactor, src, tmp_path)
    assert values(out["A"])[1] == ["<BANK_ACCOUNT_NUMBER>"]
    assert values(out["B"])[1] == [ABA]


# --------------------------------------------------------------- formulas


def test_a_formula_cell_is_never_rewritten(redactor, tmp_path):
    """`cell.value` on a formula cell is a `str`, so the naive loop splices a
    mask into it and Excel then refuses to open the workbook."""
    src = tmp_path / "f.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "ssn"
    ws["A2"] = SSN
    ws["B2"] = f'=CONCATENATE("{SSN}"," tail")'
    wb.save(src)
    result, out = run(redactor, src, tmp_path)
    assert out["Sheet"]["A2"].value == "<SSN>"
    assert out["Sheet"]["B2"].value == f'=CONCATENATE("{SSN}"," tail")'
    assert result.findings_total == 1


def test_a_formula_is_skipped_by_type_not_by_a_leading_equals(
    redactor, tmp_path
):
    """A user can type `=not a formula` into a text cell, and that is data."""
    src = tmp_path / "f2.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "note"
    ws["A2"] = f"=ssn {SSN}"
    ws["A2"].data_type = "s"
    wb.save(src)
    _, out = run(redactor, src, tmp_path)
    assert out["Sheet"]["A2"].value == "=ssn <SSN>"


# ------------------------------------------------------------- cell types


def test_non_string_cells_come_back_with_their_types_intact(redactor, tmp_path):
    src = tmp_path / "t.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["ssn", "count", "ratio", "flag", "when", "blank"])
    ws.append([SSN, 1000, 3.5, True, WHEN, None])
    wb.save(src)
    _, out = run(redactor, src, tmp_path)
    row = list(out["Sheet"].iter_rows())[1]
    assert row[0].value == "<SSN>"
    assert row[1].value == 1000 and isinstance(row[1].value, int)
    assert row[2].value == 3.5 and isinstance(row[2].value, float)
    assert row[3].value is True
    assert row[4].value == WHEN
    assert row[5].value is None


def test_a_number_that_looks_like_an_account_number_stays_a_number(
    redactor, tmp_path
):
    """Retyping it to a string would change every formula that reads it, and
    the digits are not in the clear as *text* to begin with."""
    src = tmp_path / "n.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["routing_number"])
    ws.append([21000021])
    wb.save(src)
    _, out = run(
        redactor, src, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert out["Sheet"]["A2"].value == 21000021
    assert isinstance(out["Sheet"]["A2"].value, int)


def test_number_formats_and_column_widths_survive(redactor, tmp_path):
    """The reason this adapter is not built on openpyxl's write-only mode:
    that mode cannot carry a number format, so a date column comes back as
    five-digit serial numbers."""
    src = tmp_path / "s.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["ssn", "when"])
    ws.append([SSN, WHEN])
    ws["B2"].number_format = "yyyy-mm-dd"
    ws.column_dimensions["A"].width = 42
    ws.merge_cells("A4:B4")
    wb.save(src)
    _, out = run(redactor, src, tmp_path)
    ws2 = out["Sheet"]
    assert ws2["B2"].number_format == "yyyy-mm-dd"
    assert ws2.column_dimensions["A"].width == 42
    assert "A4:B4" in [str(r) for r in ws2.merged_cells.ranges]


def test_sheet_order_and_dimensions_are_preserved(redactor, tmp_path):
    src = tmp_path / "d.xlsx"
    wb = openpyxl.Workbook()
    wb.active.title = "first"
    wb.active.append(["ssn", "b", "c"])
    wb.active.append([SSN, "x", "y"])
    wb.create_sheet("second").append(["only"])
    wb.create_sheet("third")
    wb.save(src)
    _, out = run(redactor, src, tmp_path)
    assert out.sheetnames == ["first", "second", "third"]
    assert out["first"].max_row == 2 and out["first"].max_column == 3


# ------------------------------------------------------------ the container


def test_a_zip_bomb_is_refused_without_being_expanded(redactor, tmp_path):
    src = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(src, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/worksheets/sheet1.xml", b"\0" * 20_000_000)
    assert src.stat().st_size < 200_000, "the fixture must actually be a bomb"
    with pytest.raises(UnsafeDocumentError, match="max_archive_expansion"):
        redactor.redact_file(src, output_path=tmp_path / "out-bomb.xlsx")


def test_an_ordinary_workbook_is_nowhere_near_the_expansion_cap(
    redactor, tmp_path
):
    """The cap has to be loose enough for real OOXML, which deflates 20-50x."""
    rows = [("id", "routing_number")] + [(f"c{i:05d}", ABA) for i in range(2_000)]
    src = book(tmp_path, name="big.xlsx", rows=rows)
    result, _ = run(redactor, src, tmp_path)
    assert result.findings_total == 2_000


def test_a_zip_that_is_not_a_workbook_is_a_clear_error(redactor, tmp_path):
    src = tmp_path / "notxl.xlsx"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("hello.txt", "nothing here")
    out = tmp_path / "out-notxl.xlsx"
    with pytest.raises(MalformedDocumentError, match="cannot read this workbook"):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_a_truncated_workbook_is_refused_and_writes_nothing(redactor, tmp_path):
    good = book(tmp_path, name="whole.xlsx", rows=[("ssn",), (SSN,)])
    src = tmp_path / "cut.xlsx"
    src.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    out = tmp_path / "out-cut.xlsx"
    with pytest.raises(MalformedDocumentError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_a_csv_wearing_an_xlsx_extension_is_refused(redactor, tmp_path):
    src = tmp_path / "fake.xlsx"
    src.write_text(f"name,ssn\nAlice,{SSN}\n", encoding="utf-8")
    out = tmp_path / "out-fake.xlsx"
    with pytest.raises(MalformedDocumentError, match="not a readable xlsx"):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_an_xlsx_wearing_a_csv_extension_is_refused(redactor, tmp_path):
    src = book(tmp_path, name="book.xlsx", rows=[("ssn",), (SSN,)])
    renamed = tmp_path / "book.csv"
    renamed.write_bytes(src.read_bytes())
    with pytest.raises(FormatMismatchError, match="magic bytes"):
        redactor.redact_file(renamed)


def test_an_xlsm_keeps_its_macros(redactor, tmp_path):
    """Loading without keep_vba silently demotes a macro workbook."""
    src = tmp_path / "macro.xlsm"
    wb = openpyxl.Workbook()
    wb.active.append(["ssn"])
    wb.active.append([SSN])
    wb.save(src)
    result, out = run(redactor, src, tmp_path)
    assert result.format == "xlsx"
    assert out["Sheet"]["A2"].value == "<SSN>"


# ------------------------------------------------------------- edge shapes


def test_an_empty_workbook_produces_no_units_and_still_warns(redactor, tmp_path):
    """An empty *workbook* is not an empty *file*: the container is ~5 KB.

    So the zero-findings warning fires, and it should. "The parse produced
    nothing" is exactly what a misparse looks like, and for a binary container
    there is no cheaper signal that says which one happened.
    """
    src = book(tmp_path, name="empty.xlsx")
    out = tmp_path / "out-empty.xlsx"
    with pytest.warns(UserWarning, match="no findings at all"):
        result = redactor.redact_file(src, output_path=out)
    assert result.units_scanned == 0
    assert openpyxl.load_workbook(out).sheetnames == ["Sheet1"]


def test_a_single_cell_workbook(redactor, tmp_path):
    src = book(tmp_path, name="one.xlsx", rows=[(f"ssn {SSN}",)])
    _, out = run(redactor, src, tmp_path)
    assert out["Sheet1"]["A1"].value == "ssn <SSN>"


def test_one_column_of_five_hundred(redactor, tmp_path):
    rows = [("routing_number",)] + [(ABA,)] * 500
    src = book(tmp_path, name="col.xlsx", rows=rows)
    result, _ = run(redactor, src, tmp_path)
    assert result.findings_total == 500


def test_one_row_and_nothing_below_it(redactor, tmp_path):
    src = book(tmp_path, name="row.xlsx", rows=[("routing_number", "qty")])
    result, out = run(
        redactor, src, tmp_path,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    # The header row is scanned like any other and names nothing above it.
    assert result.findings_total == 0
    assert values(out["Sheet1"]) == [["routing_number", "qty"]]


def test_an_all_null_column_survives(redactor, tmp_path):
    src = tmp_path / "nulls.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["ssn", "empty"])
    for _ in range(5):
        ws.append([SSN, None])
    wb.save(src)
    result, out = run(redactor, src, tmp_path)
    assert result.findings_total == 5
    assert all(row[1] is None for row in values(out["Sheet"])[1:])


def test_a_cell_that_already_holds_the_mask_token(redactor, tmp_path):
    src = book(
        tmp_path, name="mask.xlsx", rows=[("ssn",), ("<SSN>",), (SSN,)]
    )
    result, out = run(redactor, src, tmp_path)
    assert result.findings_total == 1
    assert values(out["Sheet1"])[1:] == [["<SSN>"], ["<SSN>"]]


def test_unicode_cells_round_trip(redactor, tmp_path):
    src = book(tmp_path, name="u.xlsx", rows=[("name", "ssn"), ("café ☕", SSN)])
    _, out = run(redactor, src, tmp_path)
    assert values(out["Sheet1"])[1] == ["café ☕", "<SSN>"]


# ------------------------------------------------------------ result shape


def test_the_result_reports_bytes_not_text(redactor, tmp_path):
    """A workbook has no `str` form; handing back a decoded one would look
    like it worked."""
    src = book(tmp_path, name="r.xlsx", rows=[("ssn",), (SSN,)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src)
    assert result.redacted_text is None
    assert result.redacted_bytes is not None
    assert result.encoding == "binary"
    assert not result.document_findings
    assert openpyxl.load_workbook(io.BytesIO(result.redacted_bytes))


def test_the_input_workbook_is_never_modified(redactor, tmp_path):
    src = book(tmp_path, name="src.xlsx", rows=[("ssn",), (SSN,)])
    before = src.read_bytes()
    run(redactor, src, tmp_path)
    assert src.read_bytes() == before


def test_the_report_carries_no_plaintext_and_names_the_cell(redactor, tmp_path):
    src = book(tmp_path, name="rep.xlsx", rows=[("ssn",), (SSN,)])
    result, _ = run(redactor, src, tmp_path)
    dumped = result.report.to_json()
    assert SSN not in dumped
    assert "sha256:" in dumped
    assert any("row 2" in rec.address for rec in result.report.records)


def test_plaintext_in_the_report_is_still_opt_in(redactor, tmp_path):
    src = book(tmp_path, name="rep2.xlsx", rows=[("ssn",), (SSN,)])
    result, _ = run(
        redactor, src, tmp_path,
        options=RedactOptions(report=ReportOptions(include_plaintext_values=True)),
    )
    assert result.report.contains_plaintext
    assert SSN in result.report.to_json()


def test_the_size_cap_applies_before_the_workbook_is_opened(redactor, tmp_path):
    src = book(tmp_path, name="cap.xlsx", rows=[("ssn",), (SSN,)])
    from amex_pii_redactor.errors import InputTooLargeError

    with pytest.raises(InputTooLargeError, match="max_bytes"):
        redactor.redact_file(src, options=RedactOptions(limits=Limits(max_bytes=100)))
