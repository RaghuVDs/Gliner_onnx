"""HTML: the mask must not become markup, and the page must survive the edit.

Two failures shape this file. A raw `<SSN>` written into a text node is a tag,
and everything after it up to the next `>` disappears into it — the redaction
eats the paragraph. And re-serializing a parsed tree "fixes" the whole document
on the way past, turning three redactions into a full-file diff. So masks are
escaped and output is spliced into the original source.
"""
from __future__ import annotations

import warnings

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.engine import Redactor

ABA = "021000021"
SSN = "123-45-6789"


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


# ------------------------------------------------------------- escaping


def test_a_mask_in_a_text_node_is_escaped(redactor, tmp_path):
    """Unescaped, `<SSN>` is a tag and the rest of the paragraph is inside it."""
    _, text = run(redactor, tmp_path, "t.html", f"<p>ssn {SSN} and more text</p>")
    assert text == "<p>ssn &lt;SSN&gt; and more text</p>"
    assert "<SSN>" not in text


def test_a_mask_in_an_attribute_is_escaped_including_quotes(redactor, tmp_path):
    """Unescaped, a mask containing a quote closes the attribute early."""
    _, text = run(
        redactor, tmp_path, "a.html", f'<input name="ssn" value="{SSN}">'
    )
    assert text == '<input name="ssn" value="&lt;SSN&gt;">'


def test_a_mask_never_lands_inside_script_or_style(redactor, tmp_path):
    """Their content is code: a mask spliced into a string literal breaks it,
    and a minified bundle is nothing but false positives."""
    doc = f'<script>var s = "{SSN}";</script><style>a {{ x: "{SSN}" }}</style>'
    result, text = run(redactor, tmp_path, "code.html", doc)
    assert text == doc
    assert result.findings_total == 0


def test_script_can_be_scanned_if_the_caller_insists(redactor, tmp_path):
    doc = f'<script>var s = "{SSN}";</script>'
    _, text = run(
        redactor, tmp_path, "code2.html", doc,
        options=RedactOptions(html_skip_tags=frozenset()),
    )
    assert "&lt;SSN&gt;" in text


# ------------------------------------------------------------- fidelity


def test_everything_not_redacted_is_byte_identical(redactor, tmp_path):
    doc = (
        "<!DOCTYPE html>\n<HTML  lang='en'>\n"
        "<body class = 'x'   >\n"
        "  <p>Nothing here.</p>\n"
        f"  <p>ssn {SSN}</p>\n"
        "  <ul><li>one<li>two</ul>\n"     # deliberately unclosed
        "</body>\n"
    )
    _, text = run(redactor, tmp_path, "fid.html", doc)
    assert text == doc.replace(SSN, "&lt;SSN&gt;")


# --------------------------------------------------------------- entities
# A text run is scanned as a browser would render it, so `123&#45;45&#45;6789`
# is an SSN and used to ship in the clear. The price is that a run which
# carries entities AND gets redacted comes back normalized: it was scanned
# decoded, so its untouched characters are re-escaped whole rather than
# restored byte for byte. A run with no findings is never rewritten at all.


def test_untouched_entities_are_preserved_exactly(redactor, tmp_path):
    """Nothing to redact, nothing rewritten — still byte-exact."""
    doc = "<p>a &amp; b &#65; &nbsp; nothing sensitive here</p>"
    _, text = run(redactor, tmp_path, "ent-clean.html", doc)
    assert text == doc


def test_entity_encoded_value_is_detected(redactor, tmp_path):
    """The leak this closes: each fragment used to be its own unit."""
    doc = "<p>SSN 123&#45;45&#45;6789 filed</p>"
    _, text = run(redactor, tmp_path, "ent-ssn.html", doc)
    assert "6789" not in text
    assert "&lt;SSN&gt;" in text


@pytest.mark.parametrize(
    "encoded",
    [
        "123&#45;45&#45;6789",          # decimal charrefs
        "123&#x2D;45&#x2D;6789",        # hex charrefs
        "j&#111;hn.smith@example.com",  # entity inside an email
    ],
)
def test_entity_encodings_all_resolve(redactor, tmp_path, encoded):
    _, text = run(redactor, tmp_path, "ent-enc.html", f"<p>value {encoded} here</p>")
    assert "&lt;" in text, text


def test_a_redacted_entity_run_is_renormalized(redactor, tmp_path):
    """The documented cost, asserted rather than discovered.

    `&amp;` round-trips because re-escaping is its exact inverse; `&#65;` and
    `&nbsp;` come back as the characters they denote, which renders
    identically but is not byte-identical.
    """
    doc = f"<p>a &amp; b &#65; &nbsp; ssn {SSN}</p>"
    _, text = run(redactor, tmp_path, "ent.html", doc)
    assert "&amp;" in text, "re-escaping must restore the ampersand"
    assert "&lt;SSN&gt;" in text and SSN not in text
    assert "A" in text and "\xa0" in text


def test_entities_in_a_skipped_element_are_left_alone(redactor, tmp_path):
    doc = f"<script>var s='123&#45;45&#45;6789'</script><p>ssn {SSN}</p>"
    _, text = run(redactor, tmp_path, "ent-script.html", doc)
    assert "123&#45;45&#45;6789" in text
    assert SSN not in text


def test_a_text_run_at_end_of_document_is_still_scanned(redactor, tmp_path):
    """No closing tag follows, so nothing but EOF can end the run."""
    _, text = run(redactor, tmp_path, "ent-eof.html", f"<p>trailing ssn {SSN}")
    assert SSN not in text


def test_a_document_with_no_markup_at_all(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "ent-bare.html", f"ssn {SSN}")
    assert SSN not in text


def test_crlf_line_endings_survive(redactor, tmp_path):
    src = tmp_path / "crlf.html"
    src.write_bytes(f"<p>a</p>\r\n<p>ssn {SSN}</p>\r\n".encode())
    out = tmp_path / "crlf-out.html"
    redactor.redact_file(src, output_path=out)
    assert out.read_bytes() == b"<p>a</p>\r\n<p>ssn &lt;SSN&gt;</p>\r\n"


def test_findings_are_document_absolute(redactor, tmp_path):
    """A splicing adapter has real source offsets, and says so."""
    doc = f"<p>ssn {SSN}</p>"
    result, _ = run(redactor, tmp_path, "abs.html", doc)
    assert result.document_findings
    finding = result.findings[0]
    assert doc[finding.start : finding.end] == SSN


def test_unicode_before_a_finding_does_not_shift_its_span(redactor, tmp_path):
    """The span arithmetic is over characters; a multi-byte prefix must not
    move anything."""
    doc = f"<p>café — naïve 🎉 ssn {SSN}</p>"
    result, text = run(redactor, tmp_path, "u.html", doc)
    assert text == doc.replace(SSN, "&lt;SSN&gt;")
    finding = result.findings[0]
    assert doc[finding.start : finding.end] == SSN


def test_multiline_documents_map_positions_correctly(redactor, tmp_path):
    doc = "\n".join(["<p>line one</p>"] * 40 + [f"<p>ssn {SSN}</p>"])
    _, text = run(redactor, tmp_path, "lines.html", doc)
    assert text == doc.replace(SSN, "&lt;SSN&gt;")


# ------------------------------------------------------------- context


def test_a_label_names_the_control_it_precedes(redactor, tmp_path):
    doc = (
        '<label for="r">routing_number</label>'
        f'<input name="r" value="{ABA}">'
    )
    _, text = run(redactor, tmp_path, "lab.html", doc)
    assert "&lt;BANK_ACCOUNT_NUMBER&gt;" in text


def test_a_label_does_not_name_every_input_after_it(redactor, tmp_path):
    """The precision failure: one label at the top of a form labelling the
    whole form."""
    doc = (
        '<label for="r">routing_number</label>'
        f'<input name="r" value="{ABA}">'
        f'<input name="qty" value="{ABA}">'
    )
    result, text = run(redactor, tmp_path, "lab2.html", doc)
    assert text.count("&lt;BANK_ACCOUNT_NUMBER&gt;") == 1
    assert text.count(ABA) == 1
    assert result.findings_total == 1


def test_the_name_attribute_alone_is_enough(redactor, tmp_path):
    doc = f'<input name="routing_number" value="{ABA}">'
    _, text = run(redactor, tmp_path, "name.html", doc)
    assert "&lt;BANK_ACCOUNT_NUMBER&gt;" in text


def test_aria_label_supplies_context(redactor, tmp_path):
    doc = f'<input aria-label="routing number" value="{ABA}">'
    _, text = run(redactor, tmp_path, "aria.html", doc)
    assert "&lt;BANK_ACCOUNT_NUMBER&gt;" in text


def test_a_table_header_names_its_column(redactor, tmp_path):
    doc = (
        "<table><tr><th>name</th><th>routing_number</th></tr>"
        f"<tr><td>Alice</td><td>{ABA}</td></tr>"
        f"<tr><td>Bob</td><td>{ABA}</td></tr></table>"
    )
    result, text = run(redactor, tmp_path, "th.html", doc)
    assert text.count("&lt;BANK_ACCOUNT_NUMBER&gt;") == 2
    assert result.findings_total == 2


def test_the_wrong_table_column_is_left_alone(redactor, tmp_path):
    doc = (
        "<table><tr><th>qty</th><th>name</th></tr>"
        f"<tr><td>{ABA}</td><td>Alice</td></tr></table>"
    )
    result, text = run(redactor, tmp_path, "th2.html", doc)
    assert ABA in text
    assert result.findings_total == 0


def test_comments_are_scanned(redactor, tmp_path):
    """A developer note holding a real SSN ships to every browser, and being
    invisible on the page is exactly why nobody looks."""
    doc = f"<p>hi</p><!-- internal: ssn {SSN} -->"
    result, text = run(redactor, tmp_path, "cmt.html", doc)
    assert text == "<p>hi</p><!-- internal: ssn &lt;SSN&gt; -->"
    assert result.findings_total == 1


# ------------------------------------------------------------- degenerate


def test_empty_file(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "empty.html", "")
    assert text == ""
    assert result.units_scanned == 0


def test_a_document_with_no_tags_at_all(redactor, tmp_path):
    _, text = run(redactor, tmp_path, "bare.html", f"just text, ssn {SSN}")
    assert text == "just text, ssn &lt;SSN&gt;"


def test_unclosed_and_stray_tags_do_not_break_the_splice(redactor, tmp_path):
    doc = f"</div><p><b>ssn {SSN}</p></b></span>"
    _, text = run(redactor, tmp_path, "sloppy.html", doc)
    assert text == doc.replace(SSN, "&lt;SSN&gt;")


def test_a_truncated_tag_does_not_lose_the_rest_of_the_file(redactor, tmp_path):
    doc = f"<p>ssn {SSN}</p><div class="
    _, text = run(redactor, tmp_path, "trunc.html", doc)
    assert text.startswith("<p>ssn &lt;SSN&gt;</p>")
    assert text.endswith("<div class=")


def test_a_text_node_that_is_already_a_mask_passes_through(redactor, tmp_path):
    doc = f"<p>&lt;SSN&gt; and {SSN}</p>"
    result, text = run(redactor, tmp_path, "mask.html", doc)
    assert text == "<p>&lt;SSN&gt; and &lt;SSN&gt;</p>"
    assert result.findings_total == 1


def test_xhtml_extension_uses_the_html_adapter(redactor, tmp_path):
    result, text = run(redactor, tmp_path, "a.xhtml", f"<p>ssn {SSN}</p>")
    assert result.format == "html"
    assert "&lt;SSN&gt;" in text


def test_attributes_can_be_turned_off(redactor, tmp_path):
    doc = f'<input name="ssn" value="{SSN}">'
    result, text = run(
        redactor, tmp_path, "noattr.html", doc,
        options=RedactOptions(html_attributes=frozenset()),
    )
    assert text == doc
    assert result.findings_total == 0


@pytest.mark.parametrize("batch_chars", [1, 64, 1_000_000])
def test_batch_size_does_not_change_the_output(redactor, tmp_path, batch_chars):
    doc = "<table><tr><th>routing_number</th></tr>" + "".join(
        f"<tr><td>{ABA}</td></tr>" for _ in range(30)
    ) + "</table>"
    src = tmp_path / f"b{batch_chars}.html"
    src.write_text(doc, encoding="utf-8")
    out = tmp_path / f"o{batch_chars}.html"
    redactor.redact_file(
        src, output_path=out, options=RedactOptions(batch_chars=batch_chars)
    )
    assert out.read_text(encoding="utf-8").count("&lt;BANK_ACCOUNT_NUMBER&gt;") == 30
