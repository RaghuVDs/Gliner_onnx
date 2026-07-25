"""JSON and JSON Lines: values are scanned, keys are context, keys are never data.

The two failure modes this guards are opposite in shape. Redacting a *key*
destroys the schema and leaves the value in the clear. Ignoring the key path
throws away the only thing in the document that says what the value is — and
in an export, nothing near the value says it.
"""
from __future__ import annotations

import json
import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.io.limits import Limits
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import MalformedDocumentError, UnsafeDocumentError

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


# ------------------------------------------------------------- key paths


def test_the_key_path_is_what_makes_a_value_recognisable(redactor, tmp_path):
    doc = {"customer": {"billing": {"routingNumber": ABA}}}
    _, text = run(redactor, tmp_path, "a.json", json.dumps(doc))
    assert json.loads(text)["customer"]["billing"]["routingNumber"] == (
        "<BANK_ACCOUNT_NUMBER>"
    )


def test_the_same_digits_under_an_unrelated_key_are_left_alone(redactor, tmp_path):
    doc = {"customer": {"qty": ABA}}
    result, text = run(redactor, tmp_path, "b.json", json.dumps(doc))
    assert json.loads(text)["customer"]["qty"] == ABA
    assert result.findings_total == 0


def test_keys_are_never_scanned_or_rewritten(redactor, tmp_path):
    """Redacting a key would destroy the schema and keep the secret."""
    doc = {SSN: "harmless", "note": "also harmless"}
    result, text = run(redactor, tmp_path, "keys.json", json.dumps(doc))
    assert SSN in json.loads(text)
    assert result.findings_total == 0


def test_array_indices_do_not_pollute_the_context(redactor, tmp_path):
    doc = {"accounts": [{"routing_number": ABA} for _ in range(5)]}
    result, text = run(redactor, tmp_path, "arr.json", json.dumps(doc))
    assert text.count("<BANK_ACCOUNT_NUMBER>") == 5
    assert result.report.by_column == {"accounts[].routing_number": 5}


def test_numbers_as_strings_are_scanned(redactor, tmp_path):
    """The common export shape: everything quoted to keep leading zeros."""
    doc = {"ssn": SSN, "card": PAN}
    _, text = run(redactor, tmp_path, "nums.json", json.dumps(doc))
    got = json.loads(text)
    assert got["ssn"] == "<SSN>"
    assert got["card"].startswith("<")


def test_real_json_numbers_are_left_as_numbers(redactor, tmp_path):
    """Retyping a number into a string changes the document's schema."""
    doc = {"ssn": 123456789, "amount": 12.5}
    result, text = run(redactor, tmp_path, "typed.json", json.dumps(doc))
    got = json.loads(text)
    assert isinstance(got["ssn"], int)
    assert isinstance(got["amount"], float)
    assert result.findings_total == 0


def test_booleans_and_nulls_survive(redactor, tmp_path):
    doc = {"active": True, "closed": None, "ssn": SSN}
    _, text = run(redactor, tmp_path, "bool.json", json.dumps(doc))
    got = json.loads(text)
    assert got["active"] is True
    assert got["closed"] is None


# ------------------------------------------------------------- fidelity


def test_round_trip_preserves_structure_and_untouched_values(redactor, tmp_path):
    doc = {
        "id": 7,
        "tags": ["a", "b"],
        "nested": {"deep": {"deeper": "still nothing"}},
        "unicode": "café — naïve 🎉",
        "escaped": 'quote " backslash \\ tab \t',
    }
    _, text = run(redactor, tmp_path, "rt.json", json.dumps(doc))
    got = json.loads(text)
    assert got == doc


def test_unicode_escapes_decode_and_are_written_back_readably(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "u.json", '{"note": "caf\\u00e9"}')
    assert json.loads(text)["note"] == "café"


def test_indentation_is_inferred_from_the_input(redactor, tmp_path):
    doc = {"a": {"ssn": SSN}}
    _, pretty = run(redactor, tmp_path, "p.json", json.dumps(doc, indent=2))
    assert "\n  " in pretty
    _, compact = run(redactor, tmp_path, "c.json", json.dumps(doc))
    assert "\n" not in compact.strip()


def test_a_bare_string_document_is_still_scanned(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "bare.json", json.dumps(f"ssn {SSN}"))
    assert json.loads(text) == "ssn <SSN>"


def test_a_top_level_array_works(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "top.json", json.dumps([{"ssn": SSN}]))
    assert json.loads(text)[0]["ssn"] == "<SSN>"


def test_empty_containers_and_strings(redactor, tmp_path):
    doc = {"empty_obj": {}, "empty_list": [], "empty_str": "", "ssn": SSN}
    _, text = run(redactor, tmp_path, "empty.json", json.dumps(doc))
    assert json.loads(text) == {**doc, "ssn": "<SSN>"}


def test_empty_file(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "nothing.json", "")
    assert text == ""
    assert result.units_scanned == 0


def test_a_value_that_is_already_a_mask_token_passes_through(redactor, tmp_path):
    doc = {"a": "<SSN>", "b": SSN}
    result, text = run(redactor, tmp_path, "mask.json", json.dumps(doc))
    got = json.loads(text)
    assert got["a"] == "<SSN>"
    assert got["b"] == "<SSN>"
    assert result.findings_total == 1


# ------------------------------------------------------------- hostile


def test_malformed_json_names_the_position(redactor, tmp_path):
    with pytest.raises(MalformedDocumentError, match="not valid JSON at line"):
        run(redactor, tmp_path, "bad.json", '{"a": ')


def test_truncated_json_is_refused_not_partially_written(redactor, tmp_path):
    src = tmp_path / "trunc.json"
    src.write_text('{"ssn": "' + SSN, encoding="utf-8")
    out = tmp_path / "trunc-out.json"
    with pytest.raises(MalformedDocumentError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists(), "a failed run must leave no output behind"


def test_deep_nesting_is_capped_before_it_exhausts_the_stack(redactor, tmp_path):
    doc = "[" * 60 + "]" * 60
    with pytest.raises(UnsafeDocumentError, match="max_depth"):
        run(
            redactor,
            tmp_path,
            "deep.json",
            doc,
            options=RedactOptions(limits=Limits(max_depth=20)),
        )


def test_very_deep_nesting_becomes_a_document_error_not_a_recursion_error(
    redactor, tmp_path
):
    with pytest.raises(MalformedDocumentError, match="nested too deeply"):
        run(redactor, tmp_path, "verydeep.json", "[" * 20_000 + "]" * 20_000)


def test_deeply_nested_but_legal_json_is_processed(redactor, tmp_path):
    doc: object = {"ssn": SSN}
    for _ in range(40):
        doc = {"wrap": doc}
    _, text = run(redactor, tmp_path, "nest.json", json.dumps(doc))
    assert "<SSN>" in text


# ------------------------------------------------------------- json lines


def test_jsonl_redacts_every_line(redactor, tmp_path):
    lines = [json.dumps({"id": i, "routing_number": ABA}) for i in range(200)]
    result, text = run(redactor, tmp_path, "a.jsonl", "\n".join(lines) + "\n")
    assert result.format == "jsonl"
    assert text.count("<BANK_ACCOUNT_NUMBER>") == 200


def test_jsonl_untouched_lines_are_byte_identical(redactor, tmp_path):
    """A handful of redactions must not become a whole-file diff."""
    raw = (
        '{"id":1,   "note":"nothing"}\n'
        '{"id":2,"ssn":"' + SSN + '"}\n'
        '{"id":3,   "note":"still nothing"}\n'
    )
    _, text = run(redactor, tmp_path, "mixed.jsonl", raw)
    out_lines = text.splitlines(keepends=True)
    assert out_lines[0] == '{"id":1,   "note":"nothing"}\n'
    assert out_lines[2] == '{"id":3,   "note":"still nothing"}\n'
    assert json.loads(out_lines[1])["ssn"] == "<SSN>"


def test_jsonl_preserves_each_line_ending(redactor, tmp_path):
    src = tmp_path / "eol.jsonl"
    src.write_bytes(
        b'{"ssn":"' + SSN.encode() + b'"}\r\n{"note":"x"}\n{"note":"y"}'
    )
    out = tmp_path / "eol-out.jsonl"
    redactor.redact_file(src, output_path=out)
    data = out.read_bytes()
    assert data.count(b"\r\n") == 1
    assert data.endswith(b'{"note":"y"}')


def test_jsonl_blank_lines_survive(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "blank.jsonl", '{"ssn":"' + SSN + '"}\n\n{"a":1}\n')
    assert text.splitlines() == ['{"ssn": "<SSN>"}', "", '{"a":1}']


def test_jsonl_a_bad_line_names_the_line(redactor, tmp_path):
    with pytest.raises(MalformedDocumentError, match="line 2"):
        run(redactor, tmp_path, "bad.jsonl", '{"a":1}\nnot json\n')


@pytest.mark.parametrize("batch_chars", [1, 64, 4096, 1_000_000])
def test_jsonl_batch_size_does_not_change_the_output(redactor, tmp_path, batch_chars):
    lines = [
        json.dumps({"id": i, "routing_number": ABA, "note": "filler text here"})
        for i in range(40)
    ]
    raw = "\n".join(lines) + "\n"
    src = tmp_path / f"b{batch_chars}.jsonl"
    src.write_text(raw, encoding="utf-8")
    out = tmp_path / f"o{batch_chars}.jsonl"
    redactor.redact_file(
        src, output_path=out, options=RedactOptions(batch_chars=batch_chars)
    )
    reference = tmp_path / "ref.jsonl"
    reference.write_text(raw, encoding="utf-8")
    ref_out = tmp_path / "ref-out.jsonl"
    redactor.redact_file(reference, output_path=ref_out)
    assert out.read_bytes() == ref_out.read_bytes()


def test_jsonl_report_addresses_name_the_line_and_the_path(redactor, tmp_path):
    result, _ = run(
        redactor, tmp_path, "addr.jsonl", '{"a":1}\n{"customer":{"ssn":"' + SSN + '"}}\n'
    )
    assert result.report.records[0].address == "line 2, customer.ssn"


def test_ndjson_extension_maps_to_the_same_adapter(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "a.ndjson", '{"ssn":"' + SSN + '"}\n')
    assert result.format == "jsonl"
    assert "<SSN>" in text
