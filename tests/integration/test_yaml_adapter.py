"""YAML: values are scanned, keys are context, and the author's digits survive.

Two hazards are specific to this format and neither exists in JSON. YAML 1.1
types `021000021` as *octal*, so a routing number written the way people write
routing numbers stops being text — nothing scans it, and re-serializing writes
`4456465` into the file. And a YAML stream is a sequence of documents, so
"round-trips" has to mean the whole stream, separators included.
"""
from __future__ import annotations

import tracemalloc
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.io.limits import Limits
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import (
    FormatMismatchError,
    MalformedDocumentError,
    UnsafeDocumentError,
)

yaml = pytest.importorskip("yaml", reason="the yaml extra is not installed")

ABA = "021000021"
SSN = "123-45-6789"
PAN = "4111111111111111"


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


# --------------------------------------------------------------- key paths


def test_the_key_path_is_what_makes_a_value_recognisable(redactor, tmp_path):
    body = f'customer:\n  billing:\n    routingNumber: "{ABA}"\n'
    _, text = run(redactor, tmp_path, "a.yaml", body)
    doc = yaml.safe_load(text)
    assert doc["customer"]["billing"]["routingNumber"] == "<BANK_ACCOUNT_NUMBER>"


def test_the_same_digits_under_an_unrelated_key_are_left_alone(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "b.yaml", f'customer:\n  qty: "{ABA}"\n')
    assert yaml.safe_load(text)["customer"]["qty"] == ABA
    assert result.findings_total == 0


def test_keys_are_never_scanned_or_rewritten(redactor, tmp_path):
    """A key names the data. Redacting it destroys the schema and keeps the
    secret — the exact inverse of the job."""
    body = f'"{SSN}":\n  note: nothing sensitive\n'
    result, text = run(redactor, tmp_path, "c.yaml", body)
    assert SSN in yaml.safe_load(text)
    assert result.findings_total == 0


def test_a_yml_extension_dispatches_the_same_way(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "d.yml", f"ssn: {SSN}\n")
    assert result.format == "yaml"
    assert yaml.safe_load(text)["ssn"] == "<SSN>"


def test_nested_lists_of_records_each_get_their_own_context(redactor, tmp_path):
    body = "accounts:\n" + "".join(
        f'  - routing_number: "{ABA}"\n    qty: "{ABA}"\n' for _ in range(5)
    )
    _, text = run(redactor, tmp_path, "e.yaml", body)
    for row in yaml.safe_load(text)["accounts"]:
        assert row["routing_number"] == "<BANK_ACCOUNT_NUMBER>"
        assert row["qty"] == ABA


# ------------------------------------------------- YAML 1.1 implicit typing


def test_an_unquoted_routing_number_is_not_hidden_by_octal_typing(
    redactor, tmp_path
):
    """The whole reason this adapter does not simply reuse the JSON policy.

    `021000021` is a legal octal literal, so `safe_load` hands back the integer
    4456465. Left at that the value is not text, nothing scans it, and the ABA
    ships in a file that reported zero findings.
    """
    assert yaml.safe_load(f"aba: {ABA}") == {"aba": 4456465}, "PyYAML changed"
    result, text = run(redactor, tmp_path, "f.yaml", f"routing_number: {ABA}\n")
    assert result.findings_total == 1
    assert yaml.safe_load(text)["routing_number"] == "<BANK_ACCOUNT_NUMBER>"


@pytest.mark.parametrize(
    "scalar",
    [
        "021000021",     # octal-looking: re-emitted decimal by a naive dumper
        "0x1f",          # hex
        "0b1011",        # binary
        "1_000_000",     # underscore separators
        "1:30",          # sexagesimal
        "+42",           # signed
        "1.0e3",         # float exponent
        "00042",         # zero-padded identifier
        "2024-01-15",    # timestamp
        "1985-03-14",
    ],
)
def test_a_number_like_scalar_comes_back_exactly_as_written(
    redactor, tmp_path, scalar
):
    """Semantic fidelity has to include "the digits the author typed".

    Every one of these is rewritten by a plain `safe_load`/`safe_dump` round
    trip, and every rewrite silently changes a value in a file the operator
    believes was only redacted.
    """
    body = f"reference: {scalar}\nnote: nothing\n"
    _, text = run(
        redactor, tmp_path, "g.yaml", body,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert f"reference: {scalar}\n" in text
    # ...and it still re-reads as the same typed value it always did.
    assert yaml.safe_load(text)["reference"] == yaml.safe_load(body)["reference"]


def test_a_preserved_scalar_that_is_redacted_becomes_a_plain_string(
    redactor, tmp_path
):
    _, text = run(redactor, tmp_path, "h.yaml", f"routing_number: {ABA}\n")
    assert yaml.safe_load(text) == {"routing_number": "<BANK_ACCOUNT_NUMBER>"}


def test_true_numbers_are_untouched_and_stay_numbers(redactor, tmp_path):
    body = "n: 42\nratio: 3.14\nflag: true\nnothing: null\n"
    _, text = run(
        redactor, tmp_path, "i.yaml", body,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    doc = yaml.safe_load(text)
    assert doc == {"n": 42, "ratio": 3.14, "flag": True, "nothing": None}
    assert isinstance(doc["n"], int) and isinstance(doc["ratio"], float)


def test_a_date_of_birth_is_found_rather_than_typed_away(redactor, tmp_path):
    """`dob: 1985-03-14` loads as a `datetime.date`, which no recognizer sees."""
    result, text = run(redactor, tmp_path, "j.yaml", "dob: 1985-03-14\n")
    assert result.findings_total == 1
    assert yaml.safe_load(text)["dob"] == "<DATE_OF_BIRTH>"


# --------------------------------------------------------- document streams


def test_a_multi_document_stream_round_trips(redactor, tmp_path):
    body = f"---\na: 1\n---\nssn: {SSN}\n---\nb: 2\n"
    _, text = run(redactor, tmp_path, "k.yaml", body)
    docs = list(yaml.safe_load_all(text))
    assert docs == [{"a": 1}, {"ssn": "<SSN>"}, {"b": 2}]


def test_a_stream_without_a_leading_marker_keeps_one_document_unmarked(
    redactor, tmp_path
):
    """A file that did not open with `---` must not acquire one."""
    _, text = run(redactor, tmp_path, "l.yaml", f"ssn: {SSN}\n")
    assert not text.startswith("---")


def test_a_stream_that_opened_with_a_marker_keeps_it(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "m.yaml", f"---\nssn: {SSN}\n")
    assert text.startswith("---")


def test_a_second_document_gets_its_separator_even_without_a_leading_one(
    redactor, tmp_path
):
    body = f"a: 1\n---\nssn: {SSN}\n"
    _, text = run(redactor, tmp_path, "n.yaml", body)
    assert list(yaml.safe_load_all(text)) == [{"a": 1}, {"ssn": "<SSN>"}]


def test_an_empty_document_in_a_stream_survives(redactor, tmp_path):
    body = f"---\n---\nssn: {SSN}\n"
    _, text = run(redactor, tmp_path, "o.yaml", body)
    docs = list(yaml.safe_load_all(text))
    assert docs == [None, {"ssn": "<SSN>"}]


# ----------------------------------------------------- anchors and aliases


def test_an_alias_is_expanded_and_each_site_gets_its_own_answer(
    redactor, tmp_path
):
    """The documented decision, and the reason for it.

    Two sites of one anchored scalar sit under different key paths, so ambient
    context can legitimately answer differently for each. Re-aliasing would
    force one site's answer onto the other, and the direction that goes wrong
    is a value left in the clear.
    """
    body = f'routing_number: &n "{ABA}"\nqty: *n\n'
    result, text = run(redactor, tmp_path, "p.yaml", body)
    doc = yaml.safe_load(text)
    assert doc["routing_number"] == "<BANK_ACCOUNT_NUMBER>"
    assert doc["qty"] == ABA
    assert "*n" not in text and "&n" not in text
    assert result.findings_total == 1


def test_merge_keys_are_expanded_and_the_values_still_redact(redactor, tmp_path):
    """`<<` is flattened by the parser before this adapter sees a thing."""
    body = f"defaults: &d\n  ssn: {SSN}\nrecord:\n  <<: *d\n  name: Alice\n"
    _, text = run(redactor, tmp_path, "q.yaml", body)
    doc = yaml.safe_load(text)
    assert doc["record"]["ssn"] == "<SSN>"
    assert doc["defaults"]["ssn"] == "<SSN>"
    assert "<<" not in text


# ------------------------------------------------------------ safety gates


def test_the_loader_refuses_arbitrary_python_construction(redactor, tmp_path):
    """`yaml.load` on an untrusted file is remote code execution. Never it."""
    body = "!!python/object/apply:os.system ['echo pwned']\n"
    src = tmp_path / "evil.yaml"
    src.write_text(body, encoding="utf-8")
    with pytest.raises(MalformedDocumentError, match="not valid YAML"):
        redactor.redact_file(src, output_path=tmp_path / "out-evil.yaml")


def test_the_loader_is_a_safe_loader_subclass():
    """Structural, not behavioural: a future edit cannot widen it by accident."""
    from amex_pii_redactor.adapters.yaml import _loader

    assert issubclass(_loader(yaml), yaml.SafeLoader)


@pytest.mark.parametrize(
    ("tag", "body"),
    [
        ("!!set", f"s: !!set {{{SSN}: null}}"),
        ("!!omap", f"o: !!omap [{{ssn: {SSN}}}]"),
        ("!!pairs", f"p: !!pairs [{{ssn: {SSN}}}]"),
    ],
)
def test_containers_a_redaction_cannot_be_written_into_are_refused(
    redactor, tmp_path, tag, body
):
    """Walking past them would report a clean run over unscanned values."""
    src = tmp_path / "s.yaml"
    src.write_text(body + "\n", encoding="utf-8")
    with pytest.raises(UnsafeDocumentError, match=tag.replace("!", r"\!")):
        redactor.redact_file(src, output_path=tmp_path / "out-s.yaml")


def test_a_duplicate_key_is_refused_rather_than_silently_dropped(
    redactor, tmp_path
):
    """PyYAML keeps the last and says nothing; the earlier value just vanishes."""
    body = f"ssn: {SSN}\nname: Alice\nssn: 999-99-9999\n"
    src = tmp_path / "dup.yaml"
    src.write_text(body, encoding="utf-8")
    with pytest.raises(MalformedDocumentError, match="duplicate key 'ssn'"):
        redactor.redact_file(src, output_path=tmp_path / "out-dup.yaml")


def test_a_merge_key_overridden_explicitly_is_not_a_duplicate(redactor, tmp_path):
    """That is a merge working, and refusing it would break ordinary YAML."""
    body = f"d: &d\n  ssn: 111-11-1111\nr:\n  <<: *d\n  ssn: {SSN}\n"
    _, text = run(redactor, tmp_path, "t.yaml", body)
    assert yaml.safe_load(text)["r"]["ssn"] == "<SSN>"


def test_nesting_deeper_than_the_cap_is_refused(redactor, tmp_path):
    body = "".join(f"{' ' * (2 * i)}k{i}:\n" for i in range(30)) + " " * 60 + "v: x\n"
    src = tmp_path / "deep.yaml"
    src.write_text(body, encoding="utf-8")
    with pytest.raises(UnsafeDocumentError, match="max_depth"):
        redactor.redact_file(
            src,
            output_path=tmp_path / "out-deep.yaml",
            options=RedactOptions(limits=Limits(max_depth=5)),
        )


# ------------------------------------------------------- malformed and edge


def test_a_truncated_document_is_refused_and_writes_nothing(redactor, tmp_path):
    src = tmp_path / "bad.yaml"
    src.write_text('a: "unterminated\nb: [1, 2\n', encoding="utf-8")
    out = tmp_path / "out-bad.yaml"
    with pytest.raises(MalformedDocumentError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


def test_a_zip_wearing_a_yaml_extension_is_refused(redactor, tmp_path):
    import zipfile

    src = tmp_path / "book.yaml"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("a.txt", SSN)
    with pytest.raises(FormatMismatchError, match="magic bytes"):
        redactor.redact_file(src)


def test_an_empty_file_is_empty_output_and_no_warning(redactor, tmp_path):
    src = tmp_path / "empty.yaml"
    src.write_text("", encoding="utf-8")
    out = tmp_path / "out-empty.yaml"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = redactor.redact_file(src, output_path=out)
    assert result.units_scanned == 0
    assert out.read_text(encoding="utf-8") == ""


def test_a_comments_only_file_produces_no_documents(redactor, tmp_path):
    src = tmp_path / "comments.yaml"
    src.write_text("# just a note\n# and another\n", encoding="utf-8")
    out = tmp_path / "out-comments.yaml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        redactor.redact_file(src, output_path=out)
    assert list(yaml.safe_load_all(out.read_text(encoding="utf-8"))) == []


def test_a_bare_scalar_document_is_scanned(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "bare.yaml", f"ssn {SSN}\n")
    assert yaml.safe_load(text) == "ssn <SSN>"


def test_a_single_key_document(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "one.yaml", f"ssn: {SSN}\n")
    assert yaml.safe_load(text) == {"ssn": "<SSN>"}


def test_an_all_null_mapping_survives(redactor, tmp_path):
    body = "a: null\nb: ~\nc:\n"
    _, text = run(
        redactor, tmp_path, "nulls.yaml", body,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert yaml.safe_load(text) == {"a": None, "b": None, "c": None}


def test_an_empty_string_value_survives(redactor, tmp_path):
    _, text = run(
        redactor, tmp_path, "es.yaml", 'a: ""\nb: x\n',
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert yaml.safe_load(text) == {"a": "", "b": "x"}


def test_comments_do_not_survive_a_semantic_round_trip(redactor, tmp_path):
    """Stated rather than discovered: PyYAML's emitter has no comments."""
    _, text = run(redactor, tmp_path, "cm.yaml", f"# a note\nssn: {SSN}\n")
    assert "# a note" not in text
    assert yaml.safe_load(text) == {"ssn": "<SSN>"}


def test_a_value_that_is_already_the_mask_token(redactor, tmp_path):
    """`<SSN>` arriving as data is data, not our own output."""
    result, text = run(
        redactor, tmp_path, "mask.yaml", f"a: <SSN>\nb: {SSN}\n"
    )
    assert result.findings_total == 1
    assert yaml.safe_load(text) == {"a": "<SSN>", "b": "<SSN>"}


def test_multiline_block_scalars_are_scanned_and_re_emitted(redactor, tmp_path):
    body = f"note: |\n  first line\n  ssn {SSN}\n  last line\n"
    _, text = run(redactor, tmp_path, "blk.yaml", body)
    assert yaml.safe_load(text)["note"] == "first line\nssn <SSN>\nlast line\n"


def test_unicode_is_written_through_rather_than_escaped(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "u.yaml", f"name: café ☕\nssn: {SSN}\n")
    assert "café ☕" in text


def test_crlf_input_keeps_crlf_output(redactor, tmp_path):
    """Read as bytes: `Path.read_text` would translate the answer away."""
    src = tmp_path / "crlf.yaml"
    src.write_bytes(f"ssn: {SSN}\r\nb: 2\r\n".encode())
    out = tmp_path / "out-crlf.yaml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        redactor.redact_file(src, output_path=out)
    assert out.read_bytes() == b"ssn: <SSN>\r\nb: 2\r\n"


def test_key_order_is_preserved(redactor, tmp_path):
    body = "z: 1\na: 2\nm: 3\n"
    _, text = run(
        redactor, tmp_path, "order.yaml", body,
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert list(yaml.safe_load(text)) == ["z", "a", "m"]


# ------------------------------------------------------------ the 500 rows


def _rows(column: str, n: int = 500) -> str:
    return "records:\n" + "".join(
        f"  - id: c{i:05d}\n    {column}: {ABA}\n" for i in range(n)
    )


def test_five_hundred_rows_under_a_routing_number_key_all_redact(
    redactor, tmp_path
):
    """The header is thousands of characters from the last row. `fieldctx` is
    what makes row 500 behave like row 1."""
    _, text = run(redactor, tmp_path, "many.yaml", _rows("routing_number"))
    records = yaml.safe_load(text)["records"]
    assert len(records) == 500
    assert all(r["routing_number"] == "<BANK_ACCOUNT_NUMBER>" for r in records)


def test_the_same_digits_under_qty_redact_in_none_of_them(redactor, tmp_path):
    result, text = run(
        redactor, tmp_path, "manyq.yaml", _rows("qty"),
        options=RedactOptions(warn_on_zero_findings=False),
    )
    assert result.findings_total == 0
    # Asserted on the text, not the reload: `021000021` is octal, so a reload
    # answers 4456465 for an untouched value just as it did on the way in.
    assert text.count(f"qty: {ABA}") == 500


# --------------------------------------------------------------- streaming


@pytest.mark.slow
def test_a_long_document_stream_does_not_accumulate(redactor, tmp_path):
    """Documents stream; the traced peak must not track the document count.

    `batch_units` is set low so that both runs cross many batch boundaries —
    at the default a 10,000-document stream fits inside a single batch and the
    measurement would only prove that the batch bound exists.
    """
    peaks = {}
    options = RedactOptions(
        warn_on_zero_findings=False, batch_units=200, batch_chars=4096
    )
    for count in (2_000, 10_000):
        src = tmp_path / f"stream{count}.yaml"
        src.write_text(
            "".join(f"---\nid: c{i:07d}\nqty: {ABA}\n" for i in range(count)),
            encoding="utf-8",
        )
        tracemalloc.start(1)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                redactor.redact_file(
                    src,
                    output_path=tmp_path / f"out{count}.yaml",
                    options=options,
                )
            peaks[count] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peaks[10_000] < peaks[2_000] * 1.35, peaks
