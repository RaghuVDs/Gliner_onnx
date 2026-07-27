"""A DataFrame in, a redacted DataFrame out — fidelity and accuracy.

Two halves, and they pull against each other, which is why both are here.

**Fidelity** is what a caller loses by running a redaction: shape, column
order, labels, index, dtypes and every value nothing was found in must come
back exactly as they went in. A redaction run that also silently changes a
dtype is a data-corruption bug wearing a compliance hat.

**Accuracy** is the reason to run one at all, and for tabular data it is
almost entirely the column name: `113496287779` is unrecognisable and the same
digits under `ACCOUNT-NUMBER` are not. The precision half — the identical
digits under `qty` staying put — is what makes scanning every column safe.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import EmptyInputError, UnsupportedInputError

pd = pytest.importorskip("pandas")

ACCOUNT = "113496287779"
ABA = "021000021"
SSN = "123-45-6789"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def redact(redactor, frame, **kwargs):
    """Redact a frame with the zero-findings warning silenced.

    Several tests here are deliberately about a frame with nothing in it to
    find, and the warning that fires on those is asserted in its own test
    rather than tolerated in every other one.
    """
    options = kwargs.pop("options", None) or RedactOptions(
        warn_on_zero_findings=False, **kwargs
    )
    return redactor.redact_dataframe(frame, options=options)


# ------------------------------------------------------------------ accuracy


def test_every_row_of_an_account_number_column_is_redacted(redactor):
    """The whole point. Row 1 and row 500 must be answered the same way.

    A distance-based context window redacts the top of a frame and leaves the
    bottom in the clear; the column name is attached to every value as ambient
    context, which is what makes the answer independent of the row.
    """
    frame = pd.DataFrame({"ACCOUNT-NUMBER": [ACCOUNT] * 500, "qty": [7] * 500})
    result = redact(redactor, frame)
    out = result.redacted_frame
    assert list(out["ACCOUNT-NUMBER"].unique()) == ["<BANK_ACCOUNT_NUMBER>"]
    assert result.findings_total == 500


@pytest.mark.parametrize(
    "header",
    [
        "ACCOUNT-NUMBER",
        "acctNo",
        "acct.no",
        "ROUTING-NUMBER",
        "routing_number",
        "bank account number",
        "customerRoutingId",
    ],
)
def test_the_header_spellings_fieldctx_normalises_all_supply_context(redactor, header):
    """One spelling working is not the feature; every spelling is.

    These are the shapes a column name actually takes once data leaves prose,
    and a context miss on a `context_required` recognizer is a silent
    non-detection rather than a visible error.
    """
    frame = pd.DataFrame({header: [ABA]})
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == "<BANK_ACCOUNT_NUMBER>", header


def test_socialsecuritynumber_column_is_recognised(redactor):
    frame = pd.DataFrame({"socialSecurityNumber": [SSN, SSN]})
    out = redact(redactor, frame).redacted_frame
    assert list(out["socialSecurityNumber"]) == ["<SSN>", "<SSN>"]


@pytest.mark.parametrize("header", ["qty", "quantityShipped", "lineItemCount", "batchId"])
def test_the_same_digits_under_an_unrelated_header_are_untouched(redactor, header):
    """The precision half, and the reason scanning every column is safe."""
    frame = pd.DataFrame({header: [ABA, ABA]})
    out = redact(redactor, frame).redacted_frame
    assert list(out[header]) == [ABA, ABA]


def test_two_columns_of_identical_digits_get_opposite_answers(redactor):
    """Same value, same row, same frame — only the column name differs.

    This is the single measurement that says ambient context reached the
    values rather than merely being attached to them.
    """
    frame = pd.DataFrame({"routing_number": [ABA], "qty": [ABA]})
    out = redact(redactor, frame).redacted_frame
    assert out.loc[0, "routing_number"] == "<BANK_ACCOUNT_NUMBER>"
    assert out.loc[0, "qty"] == ABA


def test_a_row_is_never_labelled_by_the_row_below_it(redactor):
    """Rows are separate groups; one row's values must not lend context down.

    Without the group separator the header-less second column of row 1 would
    sit within a context window of row 2's `routing_number` cell.
    """
    frame = pd.DataFrame(
        {"routing_number": ["not a number", ABA], "note": [ABA, "plain"]}
    )
    out = redact(redactor, frame).redacted_frame
    assert out.loc[0, "note"] == ABA
    assert out.loc[1, "routing_number"] == "<BANK_ACCOUNT_NUMBER>"


def test_the_batch_size_does_not_change_the_answer(redactor):
    """`batch_units` is a memory knob, not an accuracy knob.

    A frame scanned one row at a time and the same frame scanned whole must
    produce identical output, or the memory setting is silently a detection
    setting.
    """
    frame = pd.DataFrame({"routing_number": [ABA] * 40, "qty": [ABA] * 40})
    whole = redact(redactor, frame, batch_units=20_000).redacted_frame
    trickle = redact(redactor, frame, batch_units=1).redacted_frame
    assert whole.equals(trickle)


# ------------------------------------------------------------------ fidelity


def test_the_input_frame_is_never_modified(redactor):
    """The promise every file adapter makes about the input file."""
    frame = pd.DataFrame({"ssn": [SSN, "clean"], "qty": [1, 2]})
    before = frame.copy(deep=True)
    redact(redactor, frame)
    assert frame.equals(before)
    assert list(frame.dtypes) == list(before.dtypes)


def test_shape_column_order_and_labels_survive(redactor):
    frame = pd.DataFrame(
        {"z": [1], "ssn": [SSN], "a": ["x"]}, columns=["z", "ssn", "a"]
    )
    out = redact(redactor, frame).redacted_frame
    assert out.shape == frame.shape
    assert list(out.columns) == ["z", "ssn", "a"]


def test_untouched_columns_keep_their_dtype_exactly(redactor):
    """And they keep it by construction: an untouched column is handed back as
    the same array, so there is no code path that could convert it."""
    frame = pd.DataFrame(
        {
            "ssn": [SSN],
            "count": [42],
            "ratio": [0.5],
            "when": pd.to_datetime(["2024-01-02"]),
            "flag": [True],
        }
    )
    out = redact(redactor, frame).redacted_frame
    assert out["count"].dtype == frame["count"].dtype
    assert out["ratio"].dtype == frame["ratio"].dtype
    assert out["when"].dtype == frame["when"].dtype
    assert out["flag"].dtype == frame["flag"].dtype
    assert out.loc[0, "ssn"] == "<SSN>"


def test_a_custom_index_survives_when_it_holds_nothing(redactor):
    frame = pd.DataFrame({"ssn": [SSN, "clean"]}, index=["first", "second"])
    out = redact(redactor, frame).redacted_frame
    assert list(out.index) == ["first", "second"]
    assert out.index.name == frame.index.name


def test_a_non_default_index_is_scanned(redactor):
    """`set_index` moves a *column of data* into the index.

    Skipping it would leak exactly the values a caller took the trouble to key
    on, and nothing in the run would say so.
    """
    frame = pd.DataFrame({"amount": [10, 20]}).set_index(
        pd.Index([ABA, "111000025"], name="routing_number")
    )
    result = redact(redactor, frame)
    assert list(result.redacted_frame.index) == ["<BANK_ACCOUNT_NUMBER>"] * 2
    assert result.redacted_frame.index.name == "routing_number"
    assert list(result.redacted_frame["amount"]) == [10, 20]


def test_a_range_index_is_not_scanned(redactor):
    """It is 0..n-1 and pandas generated it; scanning it can only cost a pass
    over every row and manufacture false positives."""
    frame = pd.DataFrame({"note": ["a", "b", "c"]})
    result = redact(redactor, frame)
    assert result.units_scanned == 3
    assert isinstance(result.redacted_frame.index, pd.RangeIndex)


def test_index_scanning_can_be_forced_off_and_on(redactor):
    frame = pd.DataFrame({"amount": [1]}, index=pd.Index([ABA], name="routing_number"))
    off = redact(redactor, frame, frame_scan_index=False)
    assert list(off.redacted_frame.index) == [ABA]
    ranged = pd.DataFrame({"routing_number": [1]})
    on = redact(redactor, ranged, frame_scan_index=True)
    assert on.units_scanned == 2  # the RangeIndex label plus the cell


def test_a_multiindex_is_scanned_level_by_level(redactor):
    index = pd.MultiIndex.from_tuples(
        [("north", ABA), ("south", "111000025")], names=["region", "routing_number"]
    )
    frame = pd.DataFrame({"amount": [1, 2]}, index=index)
    out = redact(redactor, frame).redacted_frame
    assert out.index.names == ["region", "routing_number"]
    assert [t[0] for t in out.index] == ["north", "south"]
    assert [t[1] for t in out.index] == ["<BANK_ACCOUNT_NUMBER>"] * 2


def test_nan_and_the_empty_string_stay_apart(redactor):
    """Different values. A redaction that swapped one for the other would be
    corrupting data in the name of cleaning it."""
    frame = pd.DataFrame({"note": [None, "", "x"], "ssn": [SSN, SSN, SSN]})
    out = redact(redactor, frame).redacted_frame
    assert out["note"].isna().tolist() == [True, False, False]
    assert out.loc[1, "note"] == ""
    assert list(out["ssn"]) == ["<SSN>"] * 3


def test_a_missing_value_is_never_scanned_or_written(redactor):
    frame = pd.DataFrame({"ssn": [SSN, None]})
    result = redact(redactor, frame)
    assert result.units_scanned == 1
    assert result.redacted_frame["ssn"].isna().tolist() == [False, True]


def test_unicode_survives_intact(redactor):
    frame = pd.DataFrame(
        {"名前": ["Émilie Dupré", "田中太郎"], "ssn": [SSN, "clean"]}
    )
    out = redact(redactor, frame).redacted_frame
    assert list(out["名前"]) == ["Émilie Dupré", "田中太郎"]
    assert list(out.columns) == ["名前", "ssn"]


def test_duplicate_column_names_are_both_scanned_and_both_written(redactor):
    """pandas allows them, so the adapter has to address columns by position.

    Addressing by name would scan one of the two and write the answer to
    whichever `df[name]` happened to return — a leak in exactly half the
    frames that have this shape.
    """
    frame = pd.DataFrame([[SSN, SSN]], columns=["ssn", "ssn"])
    result = redact(redactor, frame)
    out = result.redacted_frame
    assert out.iloc[0, 0] == "<SSN>"
    assert out.iloc[0, 1] == "<SSN>"
    assert list(out.columns) == ["ssn", "ssn"]
    # ...and they are two columns to an auditor, not one.
    assert sorted(result.report.by_column) == ["ssn[0]", "ssn[1]"]


def test_a_single_cell_frame(redactor):
    frame = pd.DataFrame({"ssn": [SSN]})
    out = redact(redactor, frame).redacted_frame
    assert out.shape == (1, 1)
    assert out.iloc[0, 0] == "<SSN>"


def test_a_frame_with_columns_but_no_rows_is_refused(redactor):
    """Zero cells scan flawlessly and report nothing, which is what a clean
    frame also does — so the two are told apart at the door."""
    with pytest.raises(EmptyInputError, match="no cells"):
        redactor.redact_dataframe(pd.DataFrame({"ssn": []}))


def test_an_empty_frame_is_accepted_when_the_caller_says_so(redactor):
    result = redactor.redact_dataframe(
        pd.DataFrame({"ssn": []}),
        options=RedactOptions(allow_empty_input=True, warn_on_zero_findings=False),
    )
    assert result.findings_total == 0
    assert result.redacted_frame.shape == (0, 1)


def test_a_frame_with_no_columns_at_all_is_refused(redactor):
    with pytest.raises(EmptyInputError):
        redactor.redact_dataframe(pd.DataFrame(index=[0, 1, 2]))


def test_non_string_column_labels_are_handled(redactor):
    """`pd.DataFrame([[...]])` labels its columns 0, 1, 2.

    A bare integer names nothing, so it must supply no context — the same rule
    `fieldctx` applies to a JSON array index.
    """
    frame = pd.DataFrame([[ABA, SSN]])
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == ABA            # no context: not a routing number
    assert out.iloc[0, 1] == "<SSN>"        # shape alone is enough


def test_bytes_in_an_object_column_are_scanned_as_utf8(redactor):
    frame = pd.DataFrame({"ssn": [SSN.encode()]}, dtype=object)
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == "<SSN>"


def test_undecodable_bytes_are_left_alone(redactor):
    """Not text. Re-encoding a guess would corrupt a blob that was never in
    the clear to begin with."""
    blob = b"\xff\xfe\x00binary"
    frame = pd.DataFrame({"ssn": [blob]}, dtype=object)
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == blob


def test_a_list_valued_cell_does_not_crash_the_missing_check(redactor):
    """`pd.isna` on a list answers element-wise, which is a truth-value error
    rather than an answer."""
    frame = pd.DataFrame({"tags": [[1, 2]], "ssn": [SSN]})
    out = redact(redactor, frame).redacted_frame
    assert out.loc[0, "tags"] == [1, 2]
    assert out.loc[0, "ssn"] == "<SSN>"


# -------------------------------------------------------------------- report


def test_the_report_is_the_same_shape_every_adapter_produces(redactor):
    frame = pd.DataFrame({"ssn": [SSN], "qty": [1]})
    report = redact(redactor, frame).report
    assert report.format == "dataframe"
    assert report.fidelity == "semantic"
    assert report.encoding == "objects"
    assert report.source == "<dataframe>"
    assert report.by_sde == {"SDE_11": 1}
    assert report.by_column == {"ssn": 1}
    assert report.records[0].address == "row 1, column ssn"
    assert SSN not in report.to_json()   # digested, like every other report


def test_a_frame_with_nothing_in_it_warns(redactor):
    """A misread frame and a clean frame look identical from the outside."""
    frame = pd.DataFrame({"note": ["nothing sensitive at all"]})
    with pytest.warns(UserWarning, match="no findings at all"):
        redactor.redact_dataframe(frame)


def test_the_result_carries_no_text_or_bytes(redactor):
    """A frame has no `str` form worth returning, and a truncated `repr` that
    reads as a complete document is the failure this library is arranged to
    avoid."""
    result = redact(redactor, pd.DataFrame({"ssn": [SSN]}))
    assert result.redacted_text is None
    assert result.redacted_bytes is None
    assert result.redacted_frame is not None
    assert not result.document_findings   # no stable document coordinates


# ------------------------------------------------------------- other frames


def test_a_non_pandas_frame_is_refused_by_name(redactor):
    """Refuse rather than claim support that has never been measured."""

    class FakeFrame:
        columns = ("ssn",)
        shape = (1, 1)
        index = (0,)

    FakeFrame.__module__ = "polars"
    FakeFrame.__qualname__ = "DataFrame"
    with pytest.raises(UnsupportedInputError, match="polars.DataFrame"):
        redactor.redact_dataframe(FakeFrame())


def test_the_refusal_names_the_conversion(redactor):
    with pytest.raises(UnsupportedInputError, match=r"to_pandas"):
        redactor.redact_dataframe(object())
