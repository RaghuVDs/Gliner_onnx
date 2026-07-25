"""XML: the ancestor chain is context, and expansion bombs are refused.

The first section is the refusal, because it is the one that matters most:
`xml.etree.ElementTree` expands internal entities inside the C parser, so a
document that gets as far as being parsed has already done the damage.
"""
from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.io.limits import Limits
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import MalformedDocumentError, UnsafeDocumentError

ABA = "021000021"
SSN = "123-45-6789"

BILLION_LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE lolz [
 <!ENTITY lol "lol">
 <!ENTITY lol1 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
 <!ENTITY lol2 "&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;">
 <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
 <!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">
]>
<lolz>&lol4;</lolz>"""

XXE = """<?xml version="1.0"?>
<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<foo>&xxe;</foo>"""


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


# ------------------------------------------------------------- the refusal


def test_the_expansion_the_refusal_prevents_is_real():
    """If ElementTree ever stops expanding these, the guard can be revisited —
    but it must be this test that says so, not an assumption."""
    root = ET.fromstring(BILLION_LAUGHS)
    assert len(root.text or "") == 30_000, "400 bytes in, 30,000 characters out"


def test_billion_laughs_is_refused(redactor, tmp_path):
    with pytest.raises(UnsafeDocumentError, match="DOCTYPE declaration"):
        run(redactor, tmp_path, "bomb.xml", BILLION_LAUGHS)


def test_an_external_entity_reference_is_refused(redactor, tmp_path):
    with pytest.raises(UnsafeDocumentError):
        run(redactor, tmp_path, "xxe.xml", XXE)


def test_a_plain_doctype_with_no_entities_is_refused_too(redactor, tmp_path):
    """Over-refusal in the safe direction, and it says so."""
    doc = '<?xml version="1.0"?><!DOCTYPE note SYSTEM "note.dtd"><note>hi</note>'
    with pytest.raises(UnsafeDocumentError, match="DOCTYPE declaration"):
        run(redactor, tmp_path, "dtd.xml", doc)


def test_a_doctype_inside_a_text_node_is_not_a_declaration(redactor, tmp_path):
    """The prolog is the only place a DOCTYPE can legally appear, so scanning
    only the prolog is precise rather than approximate."""
    doc = f"<doc><note>the string &lt;!DOCTYPE x&gt; is not markup</note>" \
          f"<ssn>{SSN}</ssn></doc>"
    _, text = run(redactor, tmp_path, "literal.xml", doc)
    assert "&lt;!DOCTYPE x&gt;" in text
    assert "<SSN>" not in text  # the mask is escaped; see below
    assert "&lt;SSN&gt;" in text or "<ssn>&lt;SSN&gt;</ssn>" in text


def test_nesting_is_capped(redactor, tmp_path):
    doc = "<a>" * 60 + "x" + "</a>" * 60
    with pytest.raises(UnsafeDocumentError, match="max_depth"):
        run(
            redactor, tmp_path, "deep.xml", doc,
            options=RedactOptions(limits=Limits(max_depth=20)),
        )


def test_malformed_xml_is_reported(redactor, tmp_path):
    with pytest.raises(MalformedDocumentError, match="not well-formed"):
        run(redactor, tmp_path, "bad.xml", "<a><b></a>")


def test_truncated_xml_leaves_no_output(redactor, tmp_path):
    src = tmp_path / "trunc.xml"
    src.write_text(f"<doc><ssn>{SSN}", encoding="utf-8")
    out = tmp_path / "trunc-out.xml"
    with pytest.raises(MalformedDocumentError):
        redactor.redact_file(src, output_path=out)
    assert not out.exists()


# ------------------------------------------------------------- detection


def test_the_ancestor_chain_supplies_the_context(redactor, tmp_path):
    doc = f"<customer><bank><routingNumber>{ABA}</routingNumber></bank></customer>"
    result, text = run(redactor, tmp_path, "ctx.xml", doc)
    assert "&lt;BANK_ACCOUNT_NUMBER&gt;" in text
    assert result.report.by_column == {"customer.bank.routingNumber": 1}


def test_an_unrelated_tag_name_redacts_nothing(redactor, tmp_path):
    doc = f"<customer><qty>{ABA}</qty></customer>"
    result, text = run(redactor, tmp_path, "qty.xml", doc)
    assert ABA in text
    assert result.findings_total == 0


def test_tag_names_are_never_scanned(redactor, tmp_path):
    """A tag names its content; rewriting one destroys the schema."""
    doc = f"<doc><a{SSN.replace('-', '_')}>harmless</a{SSN.replace('-', '_')}></doc>"
    result, text = run(redactor, tmp_path, "tags.xml", doc)
    assert "a123_45_6789" in text
    assert result.findings_total == 0


def test_attribute_values_are_scanned(redactor, tmp_path):
    doc = f'<doc><account routingNumber="{ABA}"/></doc>'
    result, text = run(redactor, tmp_path, "attr.xml", doc)
    assert "&lt;BANK_ACCOUNT_NUMBER&gt;" in text
    assert result.report.records[0].address == "doc.account@routingNumber"


def test_attributes_can_be_left_alone(redactor, tmp_path):
    doc = f'<doc><account routingNumber="{ABA}"/></doc>'
    result, text = run(
        redactor, tmp_path, "noattr.xml", doc,
        options=RedactOptions(xml_scan_attributes=False),
    )
    assert ABA in text
    assert result.findings_total == 0


def test_mixed_content_tails_are_scanned(redactor, tmp_path):
    """Text after a child element still belongs to the parent."""
    doc = f"<p>before <b>bold</b> ssn {SSN} after</p>"
    _, text = run(redactor, tmp_path, "mixed.xml", doc)
    assert "&lt;SSN&gt;" in text
    assert "<b>bold</b>" in text


def test_namespaces_do_not_leak_into_the_context(redactor, tmp_path):
    doc = (
        '<ns:customer xmlns:ns="urn:example:bank">'
        f"<ns:routingNumber>{ABA}</ns:routingNumber></ns:customer>"
    )
    result, text = run(redactor, tmp_path, "ns.xml", doc)
    assert "&lt;BANK_ACCOUNT_NUMBER&gt;" in text
    assert "urn:example:bank" not in result.report.records[0].column


# ------------------------------------------------------------- fidelity


def test_round_trip_preserves_structure_and_untouched_text(redactor, tmp_path):
    doc = "<root><a>keep me</a><b attr='v'>and me</b><c/></root>"
    _, text = run(redactor, tmp_path, "rt.xml", doc)
    got = ET.fromstring(text)
    assert [e.tag for e in got] == ["a", "b", "c"]
    assert got[0].text == "keep me"
    assert got[1].attrib == {"attr": "v"}


def test_the_mask_is_escaped_so_it_cannot_become_markup(redactor, tmp_path):
    """A raw `<SSN>` written into XML is a tag, and the document stops parsing."""
    doc = f"<doc><ssn>{SSN}</ssn></doc>"
    _, text = run(redactor, tmp_path, "esc.xml", doc)
    assert "&lt;SSN&gt;" in text
    got = ET.fromstring(text)  # still well-formed
    assert got[0].text == "<SSN>"


def test_unicode_survives(redactor, tmp_path):
    doc = f"<doc><note>café — naïve 🎉</note><ssn>{SSN}</ssn></doc>"
    _, text = run(redactor, tmp_path, "u.xml", doc)
    assert ET.fromstring(text)[0].text == "café — naïve 🎉"


def test_empty_document(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "empty.xml", "")
    assert text == ""
    assert result.units_scanned == 0


def test_a_single_empty_element(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "one.xml", "<doc/>")
    assert ET.fromstring(text).tag == "doc"


def test_whitespace_only_text_nodes_are_not_units(redactor, tmp_path):
    result, _ = run(redactor, tmp_path, "ws.xml", "<doc>\n  <a>\n  </a>\n</doc>")
    assert result.units_scanned == 0


def test_a_value_that_is_already_a_mask_token_passes_through(redactor, tmp_path):
    doc = f"<doc><a>&lt;SSN&gt;</a><b>{SSN}</b></doc>"
    result, text = run(redactor, tmp_path, "mask.xml", doc)
    assert ET.fromstring(text)[0].text == "<SSN>"
    assert result.findings_total == 1


def test_findings_are_not_claimed_document_absolute(redactor, tmp_path):
    result, _ = run(redactor, tmp_path, "abs.xml", f"<doc><ssn>{SSN}</ssn></doc>")
    assert not result.document_findings
    assert result.findings == ()
    assert result.findings_total == 1


@pytest.mark.parametrize("batch_chars", [1, 32, 1_000_000])
def test_batch_size_does_not_change_the_output(redactor, tmp_path, batch_chars):
    doc = "<root>" + "".join(
        f"<rec><routing_number>{ABA}</routing_number><note>n{i}</note></rec>"
        for i in range(30)
    ) + "</root>"
    src = tmp_path / f"b{batch_chars}.xml"
    src.write_text(doc, encoding="utf-8")
    out = tmp_path / f"o{batch_chars}.xml"
    redactor.redact_file(
        src, output_path=out, options=RedactOptions(batch_chars=batch_chars)
    )
    reference = tmp_path / "ref.xml"
    reference.write_text(doc, encoding="utf-8")
    ref_out = tmp_path / "ref-out.xml"
    redactor.redact_file(reference, output_path=ref_out)
    assert out.read_bytes() == ref_out.read_bytes()
    assert out.read_text(encoding="utf-8").count("&lt;BANK_ACCOUNT_NUMBER&gt;") == 30
