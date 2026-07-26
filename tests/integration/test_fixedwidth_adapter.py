"""Fixed-width text: the sniff is the feature, and refusing is half of it.

A fixed-width table and a block of aligned prose are the same bytes. Guessing
wrong does not merely fail to help — it attributes one column's name to another
column's values, which is how a `qty` column gets redacted as a routing number
and a routing number under `qty` gets left alone. So most of this file is about
what the sniffer must *not* accept.
"""
from __future__ import annotations

import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.fixedwidth import sniff
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor

ABA = "021000021"
SSN = "123-45-6789"

TABLE = (
    "routing_number        BALANCE\n"
    "021000021             6233.88\n"
    "021000021             6520.91\n"
    "021000021             8050.78\n"
    "021000021             4534.48\n"
)

QTY_TABLE = TABLE.replace("routing_number", "qty           ")


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def run(redactor, tmp_path, name, text, **kw):
    src = tmp_path / name
    src.write_text(text, encoding="utf-8")
    out = tmp_path / f"out-{name}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out, **kw)
    return result, out.read_text(encoding="utf-8")


# ------------------------------------------------------------- the sniffer


def test_a_table_is_recognised_and_its_columns_named():
    layout = sniff(TABLE)
    assert layout is not None
    assert layout.names == ("routing_number", "BALANCE")
    assert len(layout) == 2


def test_the_header_name_runs_to_the_next_field_not_to_this_one_s_end():
    """A data field is only as wide as its widest value. Slicing the header
    there truncates the name, and the truncated word is the one the recognizer
    needs: `primary_account_` instead of `primary_account_number`."""
    text = (
        "primary_account_numberBALANCE\n"
        "4939193091026345      3460.24\n"
        "4617895142020940      5107.09\n"
        "4389068874064223      7243.09\n"
    )
    layout = sniff(text)
    assert layout is not None
    assert layout.names == ("primary_account_number", "BALANCE")


@pytest.mark.parametrize(
    ("why", "text"),
    [
        ("too few lines", "a     b\n1     2\n2     3\n"),
        ("one field", "value\n021000021\n021000021\n021000021\n"),
        (
            "a blank line inside the body",
            "a     b\n1     2\n\n3     4\n5     6\n",
        ),
        (
            "no gutter that holds for every line",
            (
                "email                 BALANCE\n"
                "john.smith19@mail.example.org 5791.10\n"
                "info.desk29@example.com 9249.21\n"
                "a.chen14@aexp-test.net 2620.98\n"
            ),
        ),
        (
            "a single space between columns",
            "a b\n1 2\n3 4\n5 6\n",
        ),
        (
            "a column that is usually empty",
            "a     b\n1      \n3      \n5     6\n",
        ),
        (
            "a header field with no name",
            "a      \n1     2\n3     4\n5     6\n",
        ),
        (
            "prose that happens to line up",
            (
                "The quick brown fox\njumps over the lazy\n"
                "dog and then runs\naway into the woods\n"
            ),
        ),
        (
            "a log line, whose second column is a date and not a name",
            (
                "INFO  2024-01-01 started\nWARN  2024-01-02 slow\n"
                "INFO  2024-01-03 ok\nINFO  2024-01-04 done\n"
            ),
        ),
        ("an empty document", ""),
        ("one line", "a     b\n"),
    ],
)
def test_the_sniffer_refuses_everything_it_is_not_sure_about(why, text):
    assert sniff(text) is None, why


def test_a_value_crossing_a_boundary_in_one_row_out_of_many_refuses_the_lot():
    """"Every line", not "most". A boundary that holds for 95% of rows splits a
    value in the other 5%, and half a routing number matches nothing at all."""
    good = "acct        BALANCE\n" + "021000021   6233.88\n" * 20
    assert sniff(good) is not None
    straddling = good + "02100002100 6233.88\n"
    assert sniff(straddling) is None


# ------------------------------------------------- dispatch and the context


def test_a_txt_file_that_is_a_table_dispatches_to_the_fixedwidth_adapter(
    redactor, tmp_path
):
    result, _ = run(redactor, tmp_path, "a.txt", TABLE)
    assert result.format == "fixedwidth"


def test_a_txt_file_that_is_prose_stays_prose(redactor, tmp_path):
    result, text = run(
        redactor, tmp_path, "b.txt", f"contact record\nssn {SSN}\nend\n"
    )
    assert result.format == "text"
    assert text == "contact record\nssn <SSN>\nend\n"


def test_the_header_is_what_makes_the_column_recognisable(redactor, tmp_path):
    """The gap this adapter closed: as prose, the header reached the first few
    rows through the ordinary context window and nothing after that."""
    result, text = run(redactor, tmp_path, "c.txt", TABLE)
    assert result.findings_total == 4
    assert ABA not in text
    assert text.count("<BANK_ACCOUNT_NUMBER>") == 4


def test_the_same_digits_under_qty_are_left_alone(redactor, tmp_path):
    result, text = run(
        redactor, tmp_path, "d.txt", QTY_TABLE,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert result.format == "fixedwidth"
    assert result.findings_total == 0
    assert text == QTY_TABLE


def test_five_hundred_rows_all_redact_however_far_from_the_header(
    redactor, tmp_path
):
    body = "routing_number        BALANCE\n" + (
        f"{ABA}             6233.88\n" * 500
    )
    result, text = run(redactor, tmp_path, "e.txt", body)
    assert result.findings_total == 500
    assert ABA not in text


def test_five_hundred_rows_under_qty_redact_in_none_of_them(redactor, tmp_path):
    body = "qty                   BALANCE\n" + (
        f"{ABA}             6233.88\n" * 500
    )
    result, text = run(
        redactor, tmp_path, "f.txt", body,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert result.findings_total == 0
    assert text == body


def test_the_header_row_is_scanned_like_any_other(redactor, tmp_path):
    """It names nothing above itself, so it gets no ambient context — and the
    safe direction of a wrong header guess is "redact a header"."""
    body = (
        "note                  BALANCE\n"
        f"ssn {SSN}       6233.88\n"
        "nothing               6520.91\n"
        "nothing               8050.78\n"
    )
    _, text = run(redactor, tmp_path, "g.txt", body)
    assert "<SSN>" in text


# ------------------------------------------------------------- explicit use


def test_format_fixedwidth_forces_the_adapter_on_an_unsure_document(
    redactor, tmp_path
):
    """The documented escape hatch: the caller knows what the bytes do not say."""
    body = (
        "routing_number  BALANCE\n"
        f"{ABA} 6233.88\n"
        f"{ABA} 6520.91\n"
        f"{ABA} 8050.78\n"
    )
    assert sniff(body) is None, "the fixture must be one the sniff refuses"
    result, _ = run(
        redactor, tmp_path, "h.txt", body,
        options=RedactOptions(format="fixedwidth"),
    )
    assert result.format == "fixedwidth"


def test_forcing_it_on_something_that_is_not_a_table_scans_the_whole_document(
    redactor, tmp_path
):
    """Not split on invented boundaries. The caller asserted a layout the
    bytes do not show; the safe reading of that is "scan it all"."""
    body = f"contact record\nssn {SSN}\nend\n"
    result, text = run(
        redactor, tmp_path, "i.txt", body,
        options=RedactOptions(format="fixedwidth"),
    )
    assert result.findings_total == 1
    assert text == "contact record\nssn <SSN>\nend\n"


def test_format_text_keeps_a_table_as_prose(redactor, tmp_path):
    """An explicit format is the caller's decision and is not second-guessed."""
    result, _ = run(
        redactor, tmp_path, "j.txt", TABLE, options=RedactOptions(format="text")
    )
    assert result.format == "text"


# ------------------------------------------------------------------ output


def test_a_redacted_field_is_padded_so_the_next_column_does_not_move(
    redactor, tmp_path
):
    """Padding to the *next field's start*, not to this field's own width.

    The account field is only nine columns wide — as wide as its widest value
    — and `<BANK_ACCOUNT_NUMBER>` is twenty-one. Padding to nine would shove
    the balance twelve columns right on every row. Padding to the twenty-two
    columns before the balance starts leaves the table aligned.
    """
    _, text = run(redactor, tmp_path, "k.txt", TABLE)
    lines = text.splitlines()
    assert lines[0] == "routing_number        BALANCE"
    starts = {line.index("BALANCE") if "BALANCE" in line else line.rindex(" ") + 1
              for line in lines}
    assert starts == {22}, text


def test_untouched_columns_are_copied_character_for_character(
    redactor, tmp_path
):
    body = (
        "routing_number        BALANCE\n"
        f"{ABA}             6233.88\n"
        f"{ABA}             12345.67\n"
        f"{ABA}             1.00\n"
        f"{ABA}             99999.99\n"
    )
    _, text = run(redactor, tmp_path, "l.txt", body)
    for original, produced in zip(body.splitlines()[1:], text.splitlines()[1:]):
        assert produced.endswith(original.split()[-1])


def test_a_document_with_no_findings_is_returned_unchanged(redactor, tmp_path):
    _, text = run(
        redactor, tmp_path, "m.txt", QTY_TABLE,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert text == QTY_TABLE


def test_crlf_line_endings_survive(redactor, tmp_path):
    src = tmp_path / "n.txt"
    src.write_bytes(TABLE.replace("\n", "\r\n").encode())
    out = tmp_path / "out-n.txt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        redactor.redact_file(src, output_path=out)
    data = out.read_bytes()
    assert b"\r\n" in data
    assert ABA.encode() not in data


def test_a_file_with_no_trailing_newline_does_not_gain_one(redactor, tmp_path):
    body = TABLE.rstrip("\n")
    _, text = run(redactor, tmp_path, "o.txt", body)
    assert not text.endswith("\n")


def test_trailing_whitespace_on_a_line_is_preserved(redactor, tmp_path):
    body = (
        "routing_number        BALANCE\n"
        f"{ABA}             6233.88  \n"
        f"{ABA}             6520.91\n"
        f"{ABA}             8050.78\n"
    )
    _, text = run(redactor, tmp_path, "p.txt", body)
    assert text.splitlines()[1].endswith("6233.88  ")


def test_the_report_addresses_a_row_and_a_column(redactor, tmp_path):
    result, _ = run(redactor, tmp_path, "q.txt", TABLE)
    addresses = [rec.address for rec in result.report.records]
    assert any("row 2, column routing_number" == a for a in addresses)
    assert SSN not in result.report.to_json()


def test_document_offsets_index_the_original_text(redactor, tmp_path):
    """The library-wide contract: `original[f.start:f.end] == f.matched_text`."""
    src = tmp_path / "r.txt"
    src.write_text(TABLE, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src)
    assert result.document_findings
    assert result.findings
    for finding in result.findings:
        assert TABLE[finding.start : finding.end] == finding.matched_text


def test_unicode_columns_line_up_by_character_not_by_byte(redactor, tmp_path):
    body = (
        "name                  routing_number\n"
        f"café                  {ABA}\n"
        f"naïve                 {ABA}\n"
        f"señor                 {ABA}\n"
    )
    result, text = run(redactor, tmp_path, "s.txt", body)
    assert result.findings_total == 3
    assert "café" in text and "señor" in text


def test_a_cell_that_already_holds_the_mask_token(redactor, tmp_path):
    """`<BANK_ACCOUNT_NUMBER>` arriving as data is data, not our own output.

    Written so the account field is wide enough to hold the literal mask;
    otherwise the rows are not aligned and the sniffer rightly refuses the
    document, which would make this a test of the sniffer instead.
    """
    body = (
        "routing_number        note\n"
        "<BANK_ACCOUNT_NUMBER>  alpha\n"
        f"{ABA}              bravo\n"
        f"{ABA}              delta\n"
        f"{ABA}              gamma\n"
    )
    result, _ = run(redactor, tmp_path, "t.txt", body)
    assert result.format == "fixedwidth"
    assert result.findings_total == 3
