"""Tests for the .txt file adapter (v1 file-format seam)."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        yield r


def test_redact_file_returns_result(redactor, tmp_path):
    src = tmp_path / "note.txt"
    src.write_text("ssn 123-45-6789 on file", encoding="utf-8")
    result = redactor.redact_file(src)
    assert result.redacted_text == "ssn <SSN> on file"
    assert result.findings[0].sde_id == "SDE_11"


def test_redact_file_writes_output_path(redactor, tmp_path):
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("email a@b.io thanks", encoding="utf-8")
    redactor.redact_file(src, output_path=dst)
    assert dst.read_text(encoding="utf-8") == "email <EMAIL_ADDRESS> thanks"
    # input file untouched
    assert src.read_text(encoding="utf-8") == "email a@b.io thanks"


def test_redact_file_unicode_content(redactor, tmp_path):
    src = tmp_path / "u.txt"
    src.write_text("café — ssn １２３-45-6789 🎉", encoding="utf-8")
    result = redactor.redact_file(src)
    assert "<SSN>" in result.redacted_text
    assert result.redacted_text.startswith("café — ")


def test_redact_file_encoding_and_errors_kwargs(redactor, tmp_path):
    src = tmp_path / "latin.txt"
    src.write_bytes("ssn 123-45-6789 café".encode("latin-1"))
    result = redactor.redact_file(src, encoding="latin-1")
    assert "<SSN>" in result.redacted_text
    # bad bytes with errors="replace" must not raise
    src.write_bytes(b"ssn 123-45-6789 \xff\xfe")
    result2 = redactor.redact_file(src, encoding="utf-8", errors="replace")
    assert "<SSN>" in result2.redacted_text


def test_redact_file_missing_raises(redactor, tmp_path):
    with pytest.raises(FileNotFoundError):
        redactor.redact_file(tmp_path / "nope.txt")


def test_redact_file_empty(redactor, tmp_path):
    src = tmp_path / "empty.txt"
    src.write_text("", encoding="utf-8")
    result = redactor.redact_file(src)
    assert result.redacted_text == ""
    assert result.findings == ()
