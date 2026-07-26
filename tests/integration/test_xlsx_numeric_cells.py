"""A cell type is not a hiding place.

Nine digits typed into Excel become a *number*, not text. An exported SSN or
account number therefore arrives as a numeric cell far more often than as a
string one, and an adapter that only scans strings misses the common case
silently and systematically — the worst shape a redaction miss can take.

Scanning costs nothing. Rewriting is what costs something: a redacted number
becomes a string, which changes what a formula reading it sees. That price is
paid only where there is a finding; a cell with nothing in it keeps its type,
its value and its number format exactly.
"""
from __future__ import annotations

import datetime
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

openpyxl = pytest.importorskip("openpyxl")


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def roundtrip(redactor, tmp_path, header, row, name="book.xlsx"):
    src, dst = tmp_path / name, tmp_path / f"out-{name}"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(header)
    sheet.append(row)
    book.save(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=dst)
    out = openpyxl.load_workbook(dst).active
    return result, list(out.iter_rows(values_only=True))[1]


# ------------------------------------------------------------------ recall


def test_a_numeric_ssn_is_redacted(redactor, tmp_path):
    """The leak this closes. Nine digits are a number to Excel."""
    _, row = roundtrip(redactor, tmp_path, ["id", "ssn"], [1, 123456789])
    assert row[1] == "<SSN>"


def test_a_date_cell_under_a_dob_header_is_redacted(redactor, tmp_path):
    """A real date cell, not a string that looks like one.

    `str()` on it would append `00:00:00`, which no date pattern matches, so a
    date of birth would be invisible for the sake of a time nobody entered.
    """
    _, row = roundtrip(
        redactor, tmp_path, ["id", "dob"], [1, datetime.date(1985, 4, 17)]
    )
    assert row[1] == "<DATE_OF_BIRTH>"


def test_a_string_and_a_numeric_form_of_the_same_value_agree(redactor, tmp_path):
    """Whether the operator typed it as text or as a number cannot matter."""
    _, numeric = roundtrip(redactor, tmp_path, ["ssn"], [123456789], "n.xlsx")
    _, text = roundtrip(redactor, tmp_path, ["ssn"], ["123456789"], "t.xlsx")
    assert numeric[0] == text[0] == "<SSN>"


# --------------------------------------------------------------- precision


def test_the_same_digits_under_an_unrelated_header_are_untouched(redactor, tmp_path):
    """Context still decides, exactly as it does for text cells.

    This is what makes scanning numbers safe: the column name gates the weak
    recognizers, so an SSN-shaped quantity stays a quantity.
    """
    _, row = roundtrip(redactor, tmp_path, ["qty"], [123456789])
    assert row[0] == 123456789
    assert isinstance(row[0], int)


@pytest.mark.parametrize(
    ("header", "value"),
    [("amount", 811.35), ("count", 42), ("ratio", 0.5), ("year", 2026)],
)
def test_ordinary_numbers_keep_their_type(redactor, tmp_path, header, value):
    """An untouched cell must come back as the number it was, not its text."""
    _, row = roundtrip(redactor, tmp_path, [header], [value])
    assert row[0] == value
    assert type(row[0]) is type(value)


def test_a_boolean_is_never_scanned(redactor, tmp_path):
    """`TRUE` carries nothing, and scanning it only invites a false positive
    on a column called `name`."""
    _, row = roundtrip(redactor, tmp_path, ["name"], [True])
    assert row[0] is True


def test_a_formula_cell_is_still_skipped(redactor, tmp_path):
    """Splicing a mask into a formula produces a file Excel refuses to open."""
    src, dst = tmp_path / "f.xlsx", tmp_path / "f-out.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet["A1"], sheet["B1"] = "ssn", "calc"
    sheet["A2"], sheet["B2"] = 123456789, "=A2*2"
    book.save(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        redactor.redact_file(src, output_path=dst)
    out = openpyxl.load_workbook(dst).active
    assert out["A2"].value == "<SSN>"
    assert out["B2"].value == "=A2*2"


def test_an_empty_cell_stays_empty(redactor, tmp_path):
    """An empty cell beside a redacted one must not acquire a value."""
    _, row = roundtrip(redactor, tmp_path, ["ssn", "note"], [123456789, None])
    assert row == ("<SSN>", None)
