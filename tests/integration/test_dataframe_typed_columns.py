"""A dtype is not a hiding place, and the write-back policy is a decision.

`read_csv` turns a column of nine-digit strings into `int64` without being
asked, so the commonest way an account number reaches a dataframe is as a
number. An adapter that scans `object` columns only misses that case silently
and systematically.

Scanning costs nothing. Writing back is where the price is, because a mask is
not an `int64`, and `tests/integration/test_columnar_numeric_gap.py` names the
three options: retype the column, null the value, refuse to write. This module
pins all three, and pins the measurement that decided the default —

    nulling one cell of a numpy int64 column upcasts the whole column to
    float64.

which is the fact that kills "null preserves the schema" for pandas. The
option that exists to avoid a retype performs one anyway, to a dtype that
rounds every integer past 2^53 on the way through. `retype` at least converts
to `object`, where every untouched value keeps the Python type it had.

The hard constraint, asserted separately below, is that none of the three ever
leaves a found value sitting in the frame.
"""
from __future__ import annotations

import datetime

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import ConfigError, TypedColumnError

pd = pytest.importorskip("pandas")

ACCOUNT = 113496287779
SSN_DIGITS = 123456789


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def redact(redactor, frame, **kwargs):
    kwargs.setdefault("warn_on_zero_findings", False)
    return redactor.redact_dataframe(frame, options=RedactOptions(**kwargs))


# -------------------------------------------------------------------- recall


def test_an_int64_account_number_is_found(redactor):
    """The leak this closes, and the one the columnar formats still have."""
    frame = pd.DataFrame({"ACCOUNT-NUMBER": [ACCOUNT, ACCOUNT + 1]})
    assert frame["ACCOUNT-NUMBER"].dtype == "int64"
    result = redact(redactor, frame)
    assert result.findings_total == 2
    assert list(result.redacted_frame["ACCOUNT-NUMBER"].unique()) == [
        "<BANK_ACCOUNT_NUMBER>"
    ]


def test_an_int64_ssn_is_found(redactor):
    frame = pd.DataFrame({"ssn": [SSN_DIGITS]})
    assert redact(redactor, frame).redacted_frame.iloc[0, 0] == "<SSN>"


def test_the_string_and_the_numeric_form_agree(redactor):
    """Whether `read_csv` inferred int64 or object cannot decide the answer."""
    numeric = redact(redactor, pd.DataFrame({"ssn": [SSN_DIGITS]}))
    text = redact(redactor, pd.DataFrame({"ssn": [str(SSN_DIGITS)]}))
    assert numeric.redacted_frame.iloc[0, 0] == text.redacted_frame.iloc[0, 0]


def test_a_datetime_column_under_a_dob_header_is_found(redactor):
    """A real datetime, not a string that looks like one.

    `str()` on it appends `00:00:00`, which no date pattern matches, so a date
    of birth would be invisible for the sake of a time nobody entered.
    """
    frame = pd.DataFrame({"dob": pd.to_datetime(["1985-04-17"])})
    assert redact(redactor, frame).redacted_frame.iloc[0, 0] == "<DATE_OF_BIRTH>"


def test_a_python_date_object_is_found(redactor):
    frame = pd.DataFrame({"dob": [datetime.date(1985, 4, 17)]}, dtype=object)
    assert redact(redactor, frame).redacted_frame.iloc[0, 0] == "<DATE_OF_BIRTH>"


def test_a_categorical_column_is_scanned(redactor):
    frame = pd.DataFrame({"ssn": pd.Categorical(["123-45-6789", "clean"])})
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == "<SSN>"


def test_a_nullable_int_column_is_scanned(redactor):
    frame = pd.DataFrame({"ssn": pd.array([SSN_DIGITS], dtype="Int64")})
    assert redact(redactor, frame).redacted_frame.iloc[0, 0] == "<SSN>"


# ----------------------------------------------------------------- precision


def test_the_same_digits_under_qty_stay_numeric(redactor):
    """What makes scanning every column safe: the column name gates the weak
    recognizers, so an account-shaped quantity stays a quantity."""
    frame = pd.DataFrame({"qty": [ACCOUNT]})
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == ACCOUNT
    assert out["qty"].dtype == "int64"


@pytest.mark.parametrize(
    ("header", "value"), [("amount", 811.35), ("count", 42), ("year", 2026)]
)
def test_ordinary_numbers_keep_their_dtype(redactor, header, value):
    """The dtype, not `type(cell)`: pandas hands back a `numpy.int64` from a
    numpy-backed column whatever anyone does to it, so asserting on the cell's
    Python class would be a test of pandas rather than of this adapter."""
    frame = pd.DataFrame({header: [value]})
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == value
    assert out[header].dtype == frame[header].dtype


def test_a_boolean_is_never_scanned(redactor):
    """`TRUE` carries nothing, and scanning it only invites a false positive
    under a column called `name`."""
    frame = pd.DataFrame({"name": [True, False]})
    result = redact(redactor, frame)
    assert result.units_scanned == 0
    assert result.redacted_frame["name"].dtype == "bool"


def test_an_untouched_column_beside_a_redacted_one_shares_its_memory(redactor):
    """The fidelity claim at its strongest: not "equal", the *same buffer*.

    A dtype preserved because every conversion path was audited is a dtype
    that stays preserved until someone adds a path. A dtype preserved because
    the column was never copied cannot regress without the copy showing up
    here.
    """
    import numpy as np

    frame = pd.DataFrame({"ssn": [SSN_DIGITS], "amount": [811.35, ][:1]})
    out = redact(redactor, frame).redacted_frame
    assert out["amount"].dtype == "float64"
    assert out.loc[0, "amount"] == 811.35
    assert np.shares_memory(frame["amount"].to_numpy(), out["amount"].to_numpy())
    assert not np.shares_memory(
        frame["ssn"].to_numpy(), out["ssn"].to_numpy()
    )  # the redacted one is necessarily new


# ------------------------------------------------------------------ policies


def test_retype_is_the_default_and_keeps_untouched_values_as_they_were(redactor):
    frame = pd.DataFrame({"ssn": [SSN_DIGITS, 42]})
    out = redact(redactor, frame).redacted_frame
    assert out.iloc[0, 0] == "<SSN>"
    assert out.iloc[1, 0] == 42
    assert type(out.iloc[1, 0]) is int      # not "42", not 42.0
    assert out["ssn"].dtype == object


def test_null_removes_the_value_without_writing_a_mask(redactor):
    frame = pd.DataFrame({"ssn": [SSN_DIGITS, 42]})
    out = redact(redactor, frame, frame_typed_writeback="null").redacted_frame
    assert out["ssn"].isna().tolist() == [True, False]
    assert SSN_DIGITS not in out["ssn"].dropna().tolist()


def test_null_does_not_preserve_a_numpy_int64_dtype(redactor):
    """The measurement that decided the default, pinned so it cannot be
    forgotten the next time someone reasons about pandas from Arrow.

    `null` is the option that exists to *avoid* a retype. On a numpy-backed
    `int64` it performs one anyway — to `float64`, which has silently rounded
    every integer past 2^53 on the way through. It is not wrong, it is just
    not the thing it is usually chosen for.
    """
    frame = pd.DataFrame({"ssn": [SSN_DIGITS, 42]})
    out = redact(redactor, frame, frame_typed_writeback="null").redacted_frame
    assert frame["ssn"].dtype == "int64"
    assert out["ssn"].dtype == "float64"


def test_null_does_preserve_a_nullable_extension_dtype(redactor):
    """Where pandas has a real missing value, `null` keeps the dtype — which
    is the case Arrow always has and numpy never does."""
    frame = pd.DataFrame({"ssn": pd.array([SSN_DIGITS, 42], dtype="Int64")})
    out = redact(redactor, frame, frame_typed_writeback="null").redacted_frame
    assert out["ssn"].dtype == "Int64"
    assert out["ssn"].isna().tolist() == [True, False]


def test_null_preserves_a_datetime_dtype(redactor):
    frame = pd.DataFrame({"dob": pd.to_datetime(["1985-04-17"])})
    out = redact(redactor, frame, frame_typed_writeback="null").redacted_frame
    assert out["dob"].dtype == frame["dob"].dtype
    assert out["dob"].isna().tolist() == [True]


def test_refuse_raises_and_names_the_column(redactor):
    frame = pd.DataFrame({"ACCOUNT-NUMBER": [ACCOUNT]})
    with pytest.raises(TypedColumnError) as caught:
        redact(redactor, frame, frame_typed_writeback="refuse")
    message = str(caught.value)
    assert "'ACCOUNT-NUMBER'" in message
    assert "int64" in message
    assert "retype" in message and "null" in message


def test_refuse_does_not_fire_when_the_column_can_hold_a_mask(redactor):
    """The policy is about dtypes that cannot hold a mask, not about findings.

    An `object` or `str` column takes one without changing anything, so
    `refuse` must let it through — otherwise the strictest policy would be
    unusable on the ordinary case it has no quarrel with.
    """
    frame = pd.DataFrame({"ssn": ["123-45-6789"]})
    out = redact(redactor, frame, frame_typed_writeback="refuse").redacted_frame
    assert out.iloc[0, 0] == "<SSN>"


def test_refuse_leaves_no_half_redacted_frame_behind(redactor):
    """It raises before anything is published, so there is no partial answer
    for a caller to mistake for a complete one."""
    frame = pd.DataFrame({"note": ["123-45-6789"], "ssn": [SSN_DIGITS]})
    with pytest.raises(TypedColumnError):
        redact(redactor, frame, frame_typed_writeback="refuse")
    assert frame.loc[0, "note"] == "123-45-6789"


@pytest.mark.parametrize("policy", ["retype", "null"])
def test_no_policy_ever_leaves_the_found_value_in_the_frame(redactor, policy):
    """The hard constraint, stated once over every policy that writes at all.

    Two of the three remove the value and the third raises. None of them
    completes quietly leaving an account number where it was, which is the
    only outcome that would be indefensible.
    """
    frame = pd.DataFrame({"ACCOUNT-NUMBER": [ACCOUNT] * 20})
    out = redact(redactor, frame, frame_typed_writeback=policy).redacted_frame
    assert ACCOUNT not in out["ACCOUNT-NUMBER"].tolist()
    assert str(ACCOUNT) not in str(out["ACCOUNT-NUMBER"].tolist())


def test_an_unknown_policy_is_a_config_error():
    with pytest.raises(ConfigError, match="frame_typed_writeback"):
        RedactOptions(frame_typed_writeback="skip")


def test_the_policy_accepts_the_enum_as_well_as_the_string():
    from amex_pii_redactor import TypedWriteBack

    assert (
        RedactOptions(frame_typed_writeback=TypedWriteBack.NULL).frame_typed_writeback
        is TypedWriteBack.NULL
    )
    assert (
        RedactOptions(frame_typed_writeback="null").frame_typed_writeback
        is TypedWriteBack.NULL
    )


def test_the_policy_only_touches_the_column_that_had_a_finding(redactor):
    """The price is paid where there is a finding and nowhere else."""
    frame = pd.DataFrame(
        {"ssn": [SSN_DIGITS], "qty": [SSN_DIGITS], "amount": [1.5]}
    )
    out = redact(redactor, frame).redacted_frame
    assert out["ssn"].dtype == object
    assert out["qty"].dtype == "int64"
    assert out["amount"].dtype == "float64"
