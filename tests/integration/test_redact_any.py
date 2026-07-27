"""`redact_any` routes anything, and refuses where routing would be a guess.

Most of this file is about one string. `redact_any(r, "customer_data.csv")`
and `redact_any(r, "Call Sarah on 555-0100")` are the same type, and the two
wrong answers are not the same size:

* a filename read as text scans twenty-one characters, reports zero findings
  and returns cleanly — while the file it names ships unredacted, and nothing
  downstream can tell that apart from a file that was genuinely clean;
* text read as a filename raises.

So the ambiguous case refuses, the unambiguous cases route, and both
directions have a one-keyword override. The tests below are ordered by how bad
the failure they prevent is.
"""
from __future__ import annotations

import io
import warnings
import zipfile

import pytest

from amex_pii_redactor import RedactorConfig, redact_any
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.adapters.route import (
    AmbiguousInputWarning,
    InputKind,
    classify,
    looks_like_path,
)
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import (
    AmbiguousInputError,
    EmptyInputError,
    FormatMismatchError,
    UnsupportedInputError,
)

SSN = "123-45-6789"
CSV = f"name,ssn\nSarah,{SSN}\n"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def quiet(**kwargs):
    kwargs.setdefault("warn_on_zero_findings", False)
    return RedactOptions(**kwargs)


# ------------------------------------------------------- the ambiguous `str`


def test_a_missing_filename_is_refused_not_scanned_as_text(redactor):
    """The failure this function exists to prevent.

    Reading it as text would produce a green run with zero findings over 17
    characters, while the CSV somebody meant sits unredacted. Nothing later in
    the pipeline can distinguish that from a clean file.
    """
    with pytest.raises(AmbiguousInputError) as caught:
        redact_any(redactor, "customer_data.csv")
    message = str(caught.value)
    assert "kind='text'" in message
    assert "kind='path'" in message


def test_ordinary_text_is_scanned_as_text(redactor):
    """The other direction. Raising here would make the function unusable for
    its commonest input."""
    result = redact_any(redactor, f"Call Sarah on 555-0100, ssn {SSN}")
    assert result.format == "text"
    assert result.redacted_text == "Call Sarah on 555-0100, ssn <SSN>"


def test_an_existing_file_named_by_a_string_is_read_as_a_file(redactor, tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(CSV, encoding="utf-8")
    result = redact_any(redactor, str(path))
    assert result.format == "csv"
    assert SSN not in result.redacted_text


def test_kind_text_scans_a_string_that_names_a_real_file(redactor, tmp_path):
    """The override in the direction the default does not take."""
    path = tmp_path / "customers.csv"
    path.write_text(CSV, encoding="utf-8")
    result = redact_any(redactor, str(path), kind="text", options=quiet())
    assert result.format == "text"
    assert result.redacted_text == str(path)


def test_kind_path_turns_a_missing_file_into_a_filenotfounderror(redactor):
    with pytest.raises(FileNotFoundError, match="no such file"):
        redact_any(redactor, "definitely_not_here_92831.csv", kind="path")


def test_text_that_happens_to_name_a_file_warns(redactor, tmp_path, monkeypatch):
    """Prose-shaped, but a file of that exact name is right there.

    Routed as the file, because that is the reading that cannot leak — and
    warned about, because it is the reading the caller may not have meant.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cvv").write_text(f"ssn {SSN}", encoding="utf-8")
    with pytest.warns(AmbiguousInputWarning, match="kind='text'"):
        result = redact_any(redactor, "cvv")
    assert result.format == "text"
    assert result.redacted_text == "ssn <SSN>"


def test_an_explicit_kind_path_does_not_warn(redactor, tmp_path, monkeypatch):
    """The caller already answered the question the warning asks.

    Warning them anyway is how a warning stops being read, which costs it the
    one case it exists for.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cvv").write_text(f"ssn {SSN}", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", AmbiguousInputWarning)
        assert redact_any(redactor, "cvv", kind="path").redacted_text == "ssn <SSN>"


@pytest.mark.parametrize(
    "text",
    [
        "Call Sarah on 555-0100",
        "the ratio was 1.5",
        "See /var/data/customers.csv for the export",
        "ssn 123-45-6789\nssn 987-65-4321",
        "  leading whitespace.csv",
        "customers.csv trailing words",
        "x" * 2000 + ".csv",
        "no extension at all",
        "Version 2.7 shipped",
    ],
)
def test_prose_is_never_mistaken_for_a_path(text):
    """A refusal that fires on ordinary text is a broken front door.

    Each of these is a shape that a naive "has a dot" or "has a slash" rule
    would refuse, and every one of them is prose.
    """
    assert classify(text) is InputKind.TEXT
    assert not looks_like_path(text)


@pytest.mark.parametrize(
    "text",
    [
        "customer_data.csv",
        "export.parquet",
        "/var/data/customers",
        "reports/2024/q1.json",
        "book.xlsx",
    ],
)
def test_filename_shapes_are_recognised(text):
    assert looks_like_path(text)


def test_a_directory_is_refused_with_the_reason(redactor, tmp_path):
    """Which files, how deep, and what about symlinks are policies, and a
    guessed traversal skips files nobody would notice were skipped."""
    with pytest.raises(AmbiguousInputError, match="directory"):
        redact_any(redactor, str(tmp_path))


def test_an_extension_no_adapter_claims_is_prose():
    """`.5` is not a format, so "the ratio was 1.5" is a sentence."""
    assert not looks_like_path("1.5")
    assert looks_like_path("a.csv")


# ------------------------------------------------------------- every input


def test_a_path_object(redactor, tmp_path):
    path = tmp_path / "c.csv"
    path.write_text(CSV, encoding="utf-8")
    result = redact_any(redactor, path)
    assert result.format == "csv"
    assert result.report.format == "csv"


def test_raw_bytes_with_a_filename_hint(redactor):
    result = redact_any(redactor, CSV.encode(), filename="customers.csv")
    assert result.format == "csv"
    assert SSN not in result.redacted_text


def test_raw_bytes_with_no_hint_are_scanned_as_text(redactor):
    """Bytes carry no extension. `text` is the one adapter that cannot be
    wrong about what it was given, so it is the fallback."""
    result = redact_any(redactor, f"ssn {SSN}".encode())
    assert result.format == "text"
    assert result.redacted_text == "ssn <SSN>"


def test_json_bytes_are_sniffed_from_their_content(redactor):
    result = redact_any(redactor, b'{"ssn": "123-45-6789"}')
    assert result.format == "json"
    assert SSN not in result.redacted_text


@pytest.mark.parametrize(
    "text",
    [
        f"[2024-01-01 10:00:00] INFO ssn {SSN}",
        f"{{not json}} ssn {SSN}",
        f"[REDACTED BY HAND] ssn {SSN}",
    ],
)
def test_a_bare_string_is_prose_and_is_never_content_sniffed(redactor, text):
    """A leading `[` or `{` sniffs as JSON, and a log line starts with one.

    Sniffed, these fail to parse and raise MalformedDocumentError on input
    that was never malformed. Bytes keep the sniff — they came from a file or
    a socket and their format really is unknown. A `str` came from a variable.
    """
    result = redact_any(redactor, text)
    assert result.format == "text"
    assert SSN not in result.redacted_text


def test_a_json_string_gets_json_semantics_when_the_caller_says_so(redactor):
    """The one keyword that buys back the key paths as field context."""
    payload = '{"customer": {"routingNumber": "021000021"}}'
    by_name = redact_any(redactor, payload, filename="payload.json")
    assert by_name.format == "json"
    assert "021000021" not in by_name.redacted_text
    by_format = redact_any(
        redactor, payload, options=RedactOptions(format="json")
    )
    assert by_format.format == "json"


def test_a_bytes_stream(redactor):
    stream = io.BytesIO(CSV.encode())
    stream.name = "customers.csv"
    result = redact_any(redactor, stream)
    assert result.format == "csv"
    assert SSN not in result.redacted_text


def test_a_text_stream(redactor):
    result = redact_any(redactor, io.StringIO(f"ssn {SSN}"))
    assert result.format == "text"
    assert result.redacted_text == "ssn <SSN>"


def test_an_open_file_carries_its_name(redactor, tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(CSV, encoding="utf-8")
    with open(path, "rb") as fh:
        result = redact_any(redactor, fh)
    assert result.format == "csv"


def test_a_dataframe(redactor):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"ssn": [SSN]})
    result = redact_any(redactor, frame)
    assert result.format == "dataframe"
    assert result.redacted_frame.iloc[0, 0] == "<SSN>"
    assert result.redacted_text is None


def test_every_input_returns_the_same_result_type(redactor, tmp_path):
    """One result shape, one report shape. A second reporting shape is a
    second thing an auditor's tooling has to know about."""
    from amex_pii_redactor.adapters.driver import FileRedactionResult

    path = tmp_path / "c.csv"
    path.write_text(CSV, encoding="utf-8")
    inputs = [path, str(path), CSV.encode(), io.StringIO(f"ssn {SSN}"), f"ssn {SSN}"]
    pd = pytest.importorskip("pandas")
    inputs.append(pd.DataFrame({"ssn": [SSN]}))
    for source in inputs:
        result = redact_any(redactor, source)
        assert isinstance(result, FileRedactionResult), source
        assert result.report.findings_total >= 1, source


# ------------------------------------------------------------------ refusals


def test_wrong_extension_content_still_raises(redactor, tmp_path):
    """The front door must not become the way around `registry.resolve`.

    An `.xlsx` renamed `.csv` parses fine as CSV, finds nothing and ships. The
    refusal is the same whether the bytes came from a path or from memory.
    """
    path = tmp_path / "book.csv"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", "<sheetData/>")
    with pytest.raises(FormatMismatchError):
        redact_any(redactor, path)
    with pytest.raises(FormatMismatchError):
        redact_any(redactor, path.read_bytes(), filename="book.csv")


def test_a_zero_byte_file_is_refused(redactor, tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(EmptyInputError, match="zero bytes"):
        redact_any(redactor, path)


def test_a_zero_byte_file_is_accepted_when_the_caller_says_so(redactor, tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    result = redact_any(redactor, path, options=quiet(allow_empty_input=True))
    assert result.findings_total == 0


def test_redact_file_keeps_its_old_behaviour_on_a_zero_byte_file(redactor, tmp_path):
    """The stricter bar belongs to the door that had to guess.

    `redact_file` was handed a path and asked to read it; it knows what the
    caller meant. Changing it would move an existing behaviour for no gain.
    """
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")
    assert redactor.redact_file(path).redacted_text == ""


def test_empty_bytes_are_refused(redactor):
    with pytest.raises(EmptyInputError):
        redact_any(redactor, b"")


def test_an_empty_string_is_refused(redactor):
    with pytest.raises(EmptyInputError):
        redact_any(redactor, "")


def test_a_stream_already_at_eof_is_refused(redactor):
    """The commonest version of this is a stream nobody rewound, and it
    produces a flawless zero-finding run."""
    stream = io.StringIO(f"ssn {SSN}")
    stream.read()
    with pytest.raises(EmptyInputError, match="EOF"):
        redact_any(redactor, stream)


def test_a_path_that_does_not_exist_is_refused(redactor, tmp_path):
    with pytest.raises(FileNotFoundError):
        redact_any(redactor, tmp_path / "nope.csv")


def test_an_empty_dataframe_is_refused(redactor):
    pd = pytest.importorskip("pandas")
    with pytest.raises(EmptyInputError):
        redact_any(redactor, pd.DataFrame({"ssn": []}))


def test_a_non_pandas_dataframe_is_refused_by_name(redactor):
    class FakeFrame:
        columns = ("ssn",)
        shape = (1, 1)
        index = (0,)

    FakeFrame.__module__ = "polars"
    FakeFrame.__qualname__ = "DataFrame"
    with pytest.raises(UnsupportedInputError, match="polars.DataFrame"):
        redact_any(redactor, FakeFrame())


def test_an_object_that_is_nothing_at_all_is_refused(redactor):
    with pytest.raises(UnsupportedInputError, match="kind="):
        redact_any(redactor, 42)


def test_a_stream_that_yields_neither_str_nor_bytes_is_refused(redactor):
    class Weird:
        def read(self):
            return [1, 2, 3]

    with pytest.raises(UnsupportedInputError, match="str or bytes"):
        redact_any(redactor, Weird())


def test_an_unknown_kind_is_a_value_error(redactor):
    with pytest.raises(ValueError):
        redact_any(redactor, "anything", kind="telepathy")


# -------------------------------------------------------------------- output


def test_output_path_works_through_the_front_door(redactor, tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text(CSV, encoding="utf-8")
    redact_any(redactor, src, output_path=dst)
    assert SSN not in dst.read_text(encoding="utf-8")


def test_bytes_can_be_written_to_a_path(redactor, tmp_path):
    dst = tmp_path / "out.csv"
    redact_any(redactor, CSV.encode(), filename="in.csv", output_path=dst)
    assert SSN not in dst.read_text(encoding="utf-8")


def test_an_output_path_for_a_dataframe_is_refused_not_ignored(redactor, tmp_path):
    """Silently dropping it is the failure signature this module exists for.

    The call would return cleanly, the report would look right, and no file
    would appear where the pipeline's next step expects one. There is also no
    format to pick — to_csv, to_parquet and to_feather lose different things.
    """
    pd = pytest.importorskip("pandas")
    with pytest.raises(UnsupportedInputError, match="output_path"):
        redact_any(
            redactor, pd.DataFrame({"ssn": [SSN]}), output_path=tmp_path / "out.csv"
        )
    assert not (tmp_path / "out.csv").exists()


def test_the_zero_findings_warning_still_fires_through_the_front_door(redactor):
    with pytest.warns(UserWarning, match="no findings at all"):
        redact_any(redactor, "nothing sensitive here at all")


def test_classify_is_callable_on_its_own(redactor):
    """Every branch of it is a security decision, and one tested only through
    a redaction is one tested through machinery that could mask it."""
    import pathlib

    assert classify(pathlib.Path("x.csv")) is InputKind.PATH
    assert classify(b"x") is InputKind.BYTES
    assert classify(io.StringIO("x")) is InputKind.STREAM
    assert classify("plain words here") is InputKind.TEXT
