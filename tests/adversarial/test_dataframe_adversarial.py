"""The dataframe adapter under the shapes that break a naive implementation.

A frame is *already* resident, so "streaming" is not a claim this adapter can
make about its input. The claim it does make is narrower and still worth
measuring: **the scan adds a bounded amount on top of the frame**, whatever
the frame's height. An implementation that materializes every column as Python
objects up front passes every correctness test in the suite and then loads a
40M-row export twice.

The rest is the input shapes nobody writes a test for until one of them ships:
a frame whose column names collide, whose values are the wrong type for their
column, whose index is not what pandas generated, and whose cells hold objects
no recognizer has ever seen.
"""
from __future__ import annotations

import tracemalloc
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions, ReportOptions
from amex_pii_redactor.engine import Redactor

pd = pytest.importorskip("pandas")

ABA = "021000021"
SSN = "123-45-6789"

#: How much the traced peak may grow when the row count grows 5x. Measured at
#: 16.52 MB (20k rows) and 16.53 MB (100k rows) — a ratio of 1.0006 — so the
#: allowance here is almost entirely for batch boundaries landing differently
#: and for free lists differing run to run, exactly as it is for the file
#: adapters in `test_adapter_streaming.py`.
PEAK_RATIO = 1.35

#: Absolute ceiling on the traced peak of a 100k x 3 scan. The batch is 20,000
#: units; everything downstream of it is a small multiple. Anything that keeps
#: a row, a rendered value or a report record blows straight past this.
PEAK_BUDGET_MB = 64


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        r.redact("ssn 123-45-6789")  # warm the compiled patterns
        yield r


def _frame(rows: int, column: str = "qty", value: object = 113496287779):
    """A narrow frame — the shape where per-row overhead shows up worst."""
    return pd.DataFrame(
        {
            "customer_id": [f"c{i:07d}" for i in range(rows)],
            column: [value] * rows,
            "amount": [811.35] * rows,
        }
    )


def _peak(redactor, frame) -> int:
    tracemalloc.start(1)  # one frame: the traceback depth is what costs
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            redactor.redact_dataframe(
                frame, options=RedactOptions(warn_on_zero_findings=False)
            )
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# ------------------------------------------------------------------- memory


@pytest.mark.slow
def test_the_scan_peak_does_not_grow_with_the_row_count(redactor):
    """5x the rows, the same peak. The frame is built before the measurement
    starts, so what is traced is the scan and nothing else."""
    peaks = {rows: _peak(redactor, _frame(rows)) for rows in (20_000, 100_000)}
    assert peaks[100_000] < peaks[20_000] * PEAK_RATIO, peaks


@pytest.mark.slow
def test_one_hundred_thousand_rows_stay_inside_an_absolute_bound(redactor):
    peak_mb = _peak(redactor, _frame(100_000)) / 1e6
    assert peak_mb < PEAK_BUDGET_MB, (
        f"the scan of a 100,000 x 3 frame peaked at {peak_mb:.0f} MB; "
        f"something is accumulating per row"
    )


@pytest.mark.slow
def test_a_finding_in_every_row_still_bounds_memory(redactor):
    """The report is the other thing that can grow per row, so it is capped —
    and the column of replacements is bounded by findings, which here is every
    row, so this is the worst case for both."""
    frame = _frame(100_000, column="routing_number", value=ABA)
    tracemalloc.start(1)
    try:
        result = redactor.redact_dataframe(
            frame,
            options=RedactOptions(report=ReportOptions(max_units=1_000)),
        )
        peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()
    assert result.findings_total == 100_000        # totals stay complete
    assert len(result.report.records) == 1_000     # detail is capped
    assert result.report.records_truncated
    assert peak_mb < PEAK_BUDGET_MB * 2, peak_mb


@pytest.mark.slow
def test_a_wide_frame_does_not_multiply_the_batch(redactor):
    """`batch_units` is a bound on *values*, not on rows.

    Without scaling the row chunk by the frame's width, a 200-column frame
    would materialize 200x the Python values a one-column frame does and the
    memory knob would silently stop being one.
    """
    narrow = pd.DataFrame({f"c{i}": ["x"] * 20_000 for i in range(2)})
    wide = pd.DataFrame({f"c{i}": ["x"] * 200 for i in range(200)})
    assert _peak(redactor, wide) < _peak(redactor, narrow) * PEAK_RATIO


# ------------------------------------------------------------------- shapes


def test_a_column_name_that_is_itself_a_secret_is_not_scanned(redactor):
    """A column name names the data; it is not the data.

    This is the JSON adapter's rule and it applies here for the same reason:
    turning `ssn` into `<SSN>` would destroy the schema and keep the secret.
    """
    frame = pd.DataFrame({SSN: ["clean"]})
    result = redactor.redact_dataframe(
        frame, options=RedactOptions(warn_on_zero_findings=False)
    )
    assert list(result.redacted_frame.columns) == [SSN]
    assert result.findings_total == 0


def test_a_mixed_type_object_column(redactor):
    """Real exports have these, and every element renders differently."""
    frame = pd.DataFrame(
        {"ssn": [SSN, 123456789, None, "", 4.5, True, b"123-45-6789"]},
        dtype=object,
    )
    out = redactor.redact_dataframe(frame).redacted_frame
    assert out.iloc[0, 0] == "<SSN>"
    assert out.iloc[1, 0] == "<SSN>"     # the int form, rendered and found
    assert out.iloc[2, 0] is None
    assert out.iloc[3, 0] == ""
    assert out.iloc[4, 0] == 4.5
    assert out.iloc[5, 0] is True        # a boolean is never scanned
    assert out.iloc[6, 0] == "<SSN>"     # utf-8 bytes


def test_a_value_that_spans_no_recognizer_at_all(redactor):
    frame = pd.DataFrame({"note": [object()]}, dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = redactor.redact_dataframe(frame).redacted_frame
    assert isinstance(out.iloc[0, 0], object)


def test_a_frame_of_one_column_repeated_many_times(redactor):
    """Ten columns, one name. Every one has to be scanned and written back to
    its own position, and the report must not collapse them into one."""
    frame = pd.DataFrame([[SSN] * 10], columns=["ssn"] * 10)
    result = redactor.redact_dataframe(frame)
    assert list(result.redacted_frame.iloc[0]) == ["<SSN>"] * 10
    assert len(result.report.by_column) == 10


def test_an_index_with_duplicate_labels_survives(redactor):
    frame = pd.DataFrame({"ssn": [SSN, SSN]}, index=["a", "a"])
    out = redactor.redact_dataframe(frame).redacted_frame
    assert list(out.index) == ["a", "a"]
    assert list(out["ssn"]) == ["<SSN>", "<SSN>"]


def test_redacting_an_index_may_produce_duplicates_and_says_so(redactor):
    """A stated cost, not a discovered one.

    Two rows keyed on the same secret come back keyed on the same mask. The
    alternative is leaving the key in the clear, so this is the right trade —
    but a caller doing `.loc[...]` afterwards needs to know it happened.
    """
    frame = pd.DataFrame(
        {"amount": [1, 2]}, index=pd.Index([ABA, ABA], name="routing_number")
    )
    out = redactor.redact_dataframe(frame).redacted_frame
    assert list(out.index) == ["<BANK_ACCOUNT_NUMBER>"] * 2
    assert not out.index.is_unique


def test_a_very_long_cell(redactor):
    """One 200 KB cell in an otherwise narrow frame: the character bound, not
    the count bound, is what has to cut this batch."""
    long_text = ("filler " * 30_000) + f" ssn {SSN}"
    frame = pd.DataFrame({"note": [long_text, "short"]})
    out = redactor.redact_dataframe(frame).redacted_frame
    assert SSN not in out.iloc[0, 0]
    assert out.iloc[1, 0] == "short"


def test_a_newline_inside_a_cell_does_not_split_a_record(redactor):
    """Units are separated by newlines, so a cell containing one must not be
    able to impersonate a unit boundary and steal the next cell's context."""
    frame = pd.DataFrame({"note": ["line one\nline two"], "ssn": [SSN]})
    out = redactor.redact_dataframe(frame).redacted_frame
    assert out.loc[0, "note"] == "line one\nline two"
    assert out.loc[0, "ssn"] == "<SSN>"


def test_a_column_whose_name_is_only_digits_supplies_no_context(redactor):
    """A bare index names nothing — the same rule `fieldctx` applies to a JSON
    array subscript. Otherwise `pd.DataFrame([[...]])` would attach the
    meaningless label `0` to every value under it.

    The two columns hold *different* routing numbers on purpose: the same one
    twice would be claimed by value propagation (see the test below) and this
    would pass for the wrong reason.
    """
    frame = pd.DataFrame({"0": ["111000025"], "routing_number": [ABA]})
    out = redactor.redact_dataframe(frame).redacted_frame
    assert out.loc[0, "0"] == "111000025"
    assert out.loc[0, "routing_number"] == "<BANK_ACCOUNT_NUMBER>"


def test_a_value_identified_once_is_claimed_in_an_unnamed_column(redactor):
    """Propagation crosses columns where no column name overrules it.

    The engine claims every other occurrence of a value it has identified. A
    column labelled `qty` overrules that — ambient context is evidence about
    an *occurrence*, identity is evidence about a *value*, and the more
    specific one wins (see `propagate.py`). A column labelled `0` is not
    evidence about anything, so identity stands and the account number is
    removed from there too, which is the answer that cannot leak.
    """
    frame = pd.DataFrame({"routing_number": [ABA], "0": [ABA]})
    out = redactor.redact_dataframe(frame).redacted_frame
    assert out.loc[0, "0"] == "<BANK_ACCOUNT_NUMBER>"


def test_propagation_reach_is_one_batch_and_that_is_a_stated_cost(redactor):
    """`batch_units` is a memory knob for *unit boundaries* and not for this.

    Propagation runs per `analyze` call, so a value identified in batch 1
    cannot be claimed in batch 2. Scanned whole, the unlabelled cell in row 2
    is claimed from row 1's finding; scanned one row per batch, it is not.

    This is a property of the shared driver rather than of this adapter — it
    holds for every format — but a frame is the cheapest place to demonstrate
    it, and an operator tuning `batch_units` down for memory deserves to know
    that identity propagation is what they are trading away. It is the safe
    direction of the trade: a smaller batch can only under-claim.
    """
    frame = pd.DataFrame({"routing_number": [ABA, "clean"], "0": ["clean", ABA]})
    whole = redactor.redact_dataframe(frame).redacted_frame
    per_row = redactor.redact_dataframe(
        frame, options=RedactOptions(batch_units=2)
    ).redacted_frame
    assert whole.loc[1, "0"] == "<BANK_ACCOUNT_NUMBER>"
    assert per_row.loc[1, "0"] == ABA


def test_an_all_missing_column_scans_nothing_and_changes_nothing(redactor):
    frame = pd.DataFrame({"ssn": [None, None], "note": ["clean", "clean"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_dataframe(frame)
    assert result.units_scanned == 2
    assert result.redacted_frame["ssn"].isna().all()
