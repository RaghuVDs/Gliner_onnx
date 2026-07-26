"""Cross-format adversarial cases: the same question asked of every adapter.

The per-format files test each format's own hazards. This one asks the
questions that must have the same answer everywhere, because a guarantee that
holds for four formats out of five is not a guarantee — it is a trap for
whoever hands over the fifth.
"""
from __future__ import annotations

import codecs
import json
import warnings
import zipfile
from importlib.util import find_spec

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions, ReportOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import (
    DecodeError,
    FormatError,
    FormatMismatchError,
    InputTooLargeError,
)

ABA = "021000021"
SSN = "123-45-6789"

#: One document per format holding the same secret, so an assertion about
#: "every format" is an assertion about the same input each time.
DOCUMENTS: dict[str, str] = {
    "note.txt": f"contact record\nssn {SSN}\nend\n",
    "data.csv": f"name,ssn\nAlice,{SSN}\nBob,{SSN}\n",
    "data.tsv": f"name\tssn\nAlice\t{SSN}\n",
    "data.json": json.dumps({"customer": {"ssn": SSN}}),
    "data.jsonl": json.dumps({"ssn": SSN}) + "\n" + json.dumps({"ssn": SSN}) + "\n",
    "data.xml": f"<customer><ssn>{SSN}</ssn></customer>",
    "page.html": f"<p>ssn {SSN}</p>",
}

TRUNCATED: dict[str, str] = {
    "data.json": '{"customer": {"ssn": "' + SSN,
    "data.jsonl": '{"ssn": "' + SSN + '"}\n{"ssn": ',
    "data.xml": f"<customer><ssn>{SSN}",
}

#: Clean equivalents, for the "a parse that found nothing still says so" case.
CLEAN: dict[str, str] = {
    "note.txt": "nothing here\n",
    "data.csv": "a,b\n1,2\n",
    "data.tsv": "a\tb\n1\t2\n",
    "data.json": '{"a": "nothing"}',
    "data.jsonl": '{"a": "nothing"}\n',
    "data.xml": "<a><b>nothing</b></a>",
    "page.html": "<p>nothing</p>",
}

#: The same documents with a latin-1-only character in them, so the strict-UTF-8
#: decode genuinely fails for every format rather than for the two that happen
#: to contain a name with an accent.
LATIN1_DOCUMENTS: dict[str, str] = {
    "note.txt": f"caf\xe9 record\nssn {SSN}\nend\n",
    "data.csv": f"name,ssn\ncaf\xe9,{SSN}\n",
    "data.tsv": f"name\tssn\ncaf\xe9\t{SSN}\n",
    "data.json": '{"note": "caf\xe9", "customer": {"ssn": "' + SSN + '"}}',
    "data.jsonl": '{"note": "caf\xe9", "ssn": "' + SSN + '"}\n',
    "data.xml": f"<customer><note>caf\xe9</note><ssn>{SSN}</ssn></customer>",
    "page.html": f"<p>caf\xe9 - ssn {SSN}</p>",
}

#: Formats whose adapter needs an optional extra join the matrix only when the
#: extra is installed. A missing extra is its own tested failure further down;
#: what must not happen is a format quietly sitting out the shared guarantees
#: on a machine where it *can* run.
if find_spec("yaml") is not None:
    DOCUMENTS["data.yaml"] = f"customer:\n  name: Alice\n  ssn: {SSN}\n"
    TRUNCATED["data.yaml"] = f'customer:\n  ssn: "{SSN}\n  note: [1, 2\n'
    CLEAN["data.yaml"] = "a: nothing\n"
    LATIN1_DOCUMENTS["data.yaml"] = f"note: caf\xe9\nssn: {SSN}\n"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def write(tmp_path, name, text, encoding="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
    return p


def redact(redactor, src, tmp_path, **kw):
    out = tmp_path / f"out-{src.name}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = redactor.redact_file(src, output_path=out, **kw)
    return result, out.read_bytes()


# ------------------------------------------------- every format redacts at all


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_format_redacts_the_same_secret(redactor, tmp_path, name):
    src = write(tmp_path, name, DOCUMENTS[name])
    result, data = redact(redactor, src, tmp_path)
    assert SSN.encode() not in data, f"{name}: the secret survived"
    assert result.findings_total >= 1
    assert result.report.by_sde.get("SDE_11", 0) >= 1


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_format_leaves_the_input_untouched(redactor, tmp_path, name):
    src = write(tmp_path, name, DOCUMENTS[name])
    before = src.read_bytes()
    redact(redactor, src, tmp_path)
    assert src.read_bytes() == before


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_no_format_puts_plaintext_in_the_report(redactor, tmp_path, name):
    """The report is the higher-severity asset. Every adapter, no exceptions."""
    src = write(tmp_path, name, DOCUMENTS[name])
    result, _ = redact(redactor, src, tmp_path)
    dumped = result.report.to_json()
    assert SSN not in dumped
    assert not result.report.contains_plaintext
    assert "sha256:" in dumped


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_plaintext_opt_in_works_everywhere_and_is_declared(redactor, tmp_path, name):
    src = write(tmp_path, name, DOCUMENTS[name])
    result, _ = redact(
        redactor, src, tmp_path,
        options=RedactOptions(report=ReportOptions(include_plaintext_values=True)),
    )
    assert result.report.contains_plaintext
    assert SSN in result.report.to_json()


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_format_reports_a_budget_header(redactor, tmp_path, name):
    src = write(tmp_path, name, DOCUMENTS[name])
    result, _ = redact(redactor, src, tmp_path)
    assert "cores=" in result.report.budget


# --------------------------------------------------------------- empty files


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_format_survives_an_empty_file(redactor, tmp_path, name):
    src = write(tmp_path, name, "")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an empty file must not warn either
        result = redactor.redact_file(src, output_path=tmp_path / f"e-{name}")
    assert result.findings_total == 0
    assert result.units_scanned == 0


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_format_warns_when_a_non_empty_file_finds_nothing(
    redactor, tmp_path, name
):
    """The signal that a misparse produces. Every format, or it is not a signal."""
    src = write(tmp_path, name, CLEAN[name])
    with pytest.warns(UserWarning, match="no findings at all"):
        redactor.redact_file(src, output_path=tmp_path / f"c-{name}")


# ------------------------------------------------------------ wrong content


@pytest.mark.parametrize("extension", [".csv", ".json", ".xml", ".txt", ".html"])
def test_a_zip_wearing_any_text_extension_is_refused(redactor, tmp_path, extension):
    """Reading an xlsx as CSV yields garbage units, zero findings and a green
    run. Nothing downstream can detect it, so it has to fail here."""
    src = tmp_path / f"book{extension}"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", f"<c>{SSN}</c>")
    with pytest.raises(FormatMismatchError, match="magic bytes"):
        redactor.redact_file(src)


def test_trust_extension_is_the_documented_escape_hatch(redactor, tmp_path):
    src = tmp_path / "book.txt"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("a.txt", "hello")
    with pytest.raises(DecodeError):
        # Still refuses, one layer further down: zip bytes are not text.
        redactor.redact_file(src, options=RedactOptions(trust_extension=True))


def test_a_pdf_named_csv_names_what_it_actually_is(redactor, tmp_path):
    src = write(tmp_path, "report.csv", "%PDF-1.7\n%garbage\n")
    with pytest.raises(FormatMismatchError, match="'pdf'"):
        redactor.redact_file(src)


def test_an_unimplemented_format_names_its_extra(redactor, tmp_path, monkeypatch):
    from amex_pii_redactor.adapters import registry

    src = write(tmp_path, "data.parquet", "PAR1not-really")
    spec = registry.resolve(path=src, head=src.read_bytes())
    assert spec.name == "parquet"
    # Forced, not observed: this used to skip whenever the extra was installed,
    # which is precisely the environment the adapters are developed in. The
    # message an operator without pyarrow sees was therefore untested.
    monkeypatch.setattr(registry, "have", lambda modules: False)
    with pytest.raises(FormatError, match=r"pip install .*\[arrow\]"):
        redactor.redact_file(src)


# ---------------------------------------------------------------- encodings


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_a_utf8_bom_survives_every_format(redactor, tmp_path, name):
    src = tmp_path / name
    src.write_bytes(codecs.BOM_UTF8 + DOCUMENTS[name].encode())
    _, data = redact(redactor, src, tmp_path)
    assert data.startswith(codecs.BOM_UTF8), f"{name}: the BOM was dropped"
    assert SSN.encode() not in data


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_utf16_is_detected_and_round_tripped(redactor, tmp_path, name):
    src = tmp_path / name
    src.write_bytes(DOCUMENTS[name].encode("utf-16"))
    result, data = redact(redactor, src, tmp_path)
    assert result.encoding == "utf-16"
    assert SSN.encode("utf-16") not in data
    assert data.decode("utf-16")


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_undecodable_bytes_fail_loudly_in_every_format(redactor, tmp_path, name):
    """Never mojibake. A clean-looking zero-finding run is the failure mode."""
    src = tmp_path / name
    src.write_bytes(DOCUMENTS[name].encode() + b"\x81\x8f\x90\x9d")
    with pytest.raises(DecodeError):
        redactor.redact_file(src, output_path=tmp_path / f"m-{name}")


@pytest.mark.parametrize("name", sorted(LATIN1_DOCUMENTS))
def test_latin1_needs_saying_so_and_then_works(redactor, tmp_path, name):
    src = tmp_path / name
    src.write_bytes(LATIN1_DOCUMENTS[name].encode("latin-1"))
    assert b"\xe9" in src.read_bytes(), "the test data must not be pure ASCII"
    with pytest.raises(DecodeError):
        redactor.redact_file(src, output_path=tmp_path / f"l-{name}")
    result = redactor.redact_file(
        src, output_path=tmp_path / f"l2-{name}", encoding="latin-1"
    )
    assert result.findings_total >= 1
    assert "caf\xe9" in (tmp_path / f"l2-{name}").read_text(encoding="latin-1")


def test_a_failed_decode_leaves_no_output_behind(redactor, tmp_path):
    """Atomic sink: a decode failure late in a file must not leave a partial,
    half-redacted document where a complete one is expected."""
    src = tmp_path / "late.csv"
    src.write_bytes(b"name,ssn\n" + f"Alice,{SSN}\n".encode() * 500 + b"bad,\x81\x8f\n")
    out = tmp_path / "late-out.csv"
    with pytest.raises(DecodeError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


# -------------------------------------------------------------- line endings


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_text_preserves_every_line_ending(redactor, tmp_path, eol):
    body = eol.join(["header", f"ssn {SSN}", "footer"]) + eol
    src = write(tmp_path, "a.txt", body)
    _, data = redact(redactor, src, tmp_path)
    assert data == body.replace(SSN, "<SSN>").encode()


def test_text_preserves_a_file_that_mixes_all_three(redactor, tmp_path):
    body = f"a\r\nssn {SSN}\rb\nc"
    src = write(tmp_path, "mixed.txt", body)
    _, data = redact(redactor, src, tmp_path)
    assert data == b"a\r\nssn <SSN>\rb\nc"


@pytest.mark.parametrize("policy", ["lf", "crlf", "cr"])
def test_the_newline_policy_normalizes_a_mixed_file(redactor, tmp_path, policy):
    src = write(tmp_path, "mixed2.txt", f"a\r\nssn {SSN}\rb\nc")
    _, data = redact(
        redactor, src, tmp_path, options=RedactOptions(newline=policy)  # type: ignore[arg-type]
    )
    target = {"lf": b"\n", "crlf": b"\r\n", "cr": b"\r"}[policy]
    assert data == b"a" + target + b"ssn <SSN>" + target + b"b" + target + b"c"


@pytest.mark.parametrize("name", ["data.csv", "data.jsonl", "page.html", "note.txt"])
def test_crlf_input_does_not_break_detection_in_any_format(redactor, tmp_path, name):
    src = write(tmp_path, name, DOCUMENTS[name].replace("\n", "\r\n"))
    result, data = redact(redactor, src, tmp_path)
    assert SSN.encode() not in data
    assert result.findings_total >= 1


# ------------------------------------------------------------ malformed input


@pytest.mark.parametrize("name", sorted(TRUNCATED))
def test_a_truncated_document_is_refused_and_writes_nothing(redactor, tmp_path, name):
    src = write(tmp_path, name, TRUNCATED[name])
    out = tmp_path / f"t-{name}"
    with pytest.raises(FormatError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_the_size_cap_applies_before_anything_is_read(redactor, tmp_path):
    src = write(tmp_path, "big.csv", "a,b\n" + "1,2\n" * 1000)
    from amex_pii_redactor.adapters.io.limits import Limits

    with pytest.raises(InputTooLargeError, match="max_bytes"):
        redactor.redact_file(src, options=RedactOptions(limits=Limits(max_bytes=100)))


# --------------------------------------------------- the mask as literal input


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_an_input_that_already_contains_the_mask_token(redactor, tmp_path, name):
    """`<SSN>` arriving as data must not be mistaken for our own output, and
    must not be double-counted in the report."""
    body = DOCUMENTS[name].replace(SSN, "<SSN>", 1)
    if name in ("data.xml", "page.html"):
        body = DOCUMENTS[name].replace(SSN, "&lt;SSN&gt;", 1)
    src = write(tmp_path, name, body)
    result, _ = redact(redactor, src, tmp_path)
    expected = DOCUMENTS[name].count(SSN) - 1
    assert result.findings_total == expected, name
