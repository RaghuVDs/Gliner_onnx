"""The shared adapter machinery: dispatch, decode, newlines, packing, report.

These are the pieces every format sits on, so a bug here is a bug in every
format at once. The tests that matter most are the refusals — a wrong guess
about format or encoding produces a run that completes, reports nothing, and
leaves the file unredacted.
"""
from __future__ import annotations

import codecs
import dataclasses
import warnings
import zipfile

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.adapters import registry
from amex_pii_redactor.adapters.base import (
    Fidelity,
    Source,
    TextUnit,
    batched,
)
from amex_pii_redactor.adapters.driver import (
    CONTEXT_CARRY,
    GROUP_SEP,
    pack,
    splice,
    split,
)
from amex_pii_redactor.adapters.extras import EXTRAS, find_module, have, require
from amex_pii_redactor.adapters.fieldctx import blob, path
from amex_pii_redactor.adapters.io.encoding import decode_bytes, probe_encoding, sniff_bom
from amex_pii_redactor.adapters.io.limits import (
    Limits,
    check_archive,
    check_depth,
    check_size,
)
from amex_pii_redactor.adapters.io.newline import (
    NewlinePolicy,
    NewlineWriter,
    apply_newline,
    dominant_newline,
)
from amex_pii_redactor.adapters.io.sink import (
    AtomicBinarySink,
    AtomicTextSink,
    CollectingBytesSink,
    CollectingSink,
)
from amex_pii_redactor.adapters.options import RedactOptions, ReportOptions
from amex_pii_redactor.adapters.report import DIGEST_PREFIX, ReportBuilder
from amex_pii_redactor.errors import (
    AdapterUnavailableError,
    ConfigError,
    DecodeError,
    FormatError,
    FormatMismatchError,
    InputTooLargeError,
    MissingExtraError,
    UnknownFormatError,
    UnsafeDocumentError,
)
from amex_pii_redactor.masking import DEFAULT_MASK_POLICY
from amex_pii_redactor.recognizers import build_recognizers
from amex_pii_redactor.recognizers.context import BRIDGE_REACH
from amex_pii_redactor.result import DetectionSource, Finding

# --------------------------------------------------------------- dispatch


def test_extension_picks_the_adapter():
    assert registry.resolve(path="a.csv", head=b"x,y\n").name == "csv"
    assert registry.resolve(path="a.tsv", head=b"x\ty\n").name == "tsv"
    assert registry.resolve(path="a.JSON", head=b"{}").name == "json"


def test_explicit_format_beats_everything():
    spec = registry.resolve(path="a.csv", head=b"PK\x03\x04", fmt="text")
    assert spec.name == "text"


def test_extension_and_magic_disagreeing_is_refused():
    """A .csv that is really a zip parses fine and finds nothing — the worst case."""
    with pytest.raises(FormatMismatchError, match="magic bytes say 'xlsx'"):
        registry.resolve(path="book.csv", head=b"PK\x03\x04rest of the zip")


def test_trust_extension_is_the_only_way_past_a_mismatch():
    spec = registry.resolve(
        path="book.csv", head=b"PK\x03\x04", trust_extension=True
    )
    assert spec.name == "csv"


def test_foreign_magic_is_named_in_the_error():
    with pytest.raises(FormatMismatchError, match="'pdf'"):
        registry.resolve(path="report.csv", head=b"%PDF-1.7\n")


def test_magic_without_an_extension_dispatches_by_content():
    with pytest.raises(UnknownFormatError, match="'pdf'"):
        registry.resolve(path="noext", head=b"%PDF-1.7\n")


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        (b'<?xml version="1.0"?><a/>', "xml"),
        (b"<!DOCTYPE html><html>", "html"),
        (b"\n  <html lang='en'>", "html"),
        (b'  {"a": 1}', "json"),
        (b"[1, 2]", "json"),
        (b"<root><a/></root>", "xml"),
    ],
)
def test_textual_sniffers(head, expected):
    assert registry.sniff_text(head) == expected


def test_csv_is_never_sniffed_from_content():
    """"Has commas" describes most prose; guessing CSV would change what is scanned."""
    assert registry.sniff_text(b"Hello, world, this is prose.\n") is None


def test_unknown_extension_is_refused_not_guessed():
    with pytest.raises(UnknownFormatError, match="no adapter for extension"):
        registry.resolve(path="data.weird", head=b"anything")


def test_unknown_format_name_lists_the_known_ones():
    with pytest.raises(UnknownFormatError, match="known formats"):
        registry.get("hieroglyphs")


def test_not_installed_formats_are_declared_so_the_error_names_the_extra():
    spec = registry.get("parquet")
    assert spec.extra == "arrow"
    assert spec.magic == (b"PAR1",)


@pytest.mark.parametrize(
    "name", sorted({s.name for s in registry.SPECS if s.extra}),
)
def test_building_a_missing_extra_names_the_pip_command(monkeypatch, name):
    """The failure has to say which install fixes it, not just what is absent.

    Forced rather than observed. This used to look for a spec whose extra
    happened to be absent and skip when it found none — so the moment the
    optional packages were installed to test the adapters, the message a user
    *without* them sees stopped being tested at all. The environment that makes
    the feature testable was the one that stopped testing its failure.
    """
    monkeypatch.setattr(registry, "have", lambda modules: False)
    spec = registry.get(name)
    with pytest.raises(MissingExtraError) as exc:
        spec.build(None, None, RedactOptions())  # type: ignore[arg-type]
    message = str(exc.value)
    assert f"[{spec.extra}]" in message, message
    assert "pip install" in message
    for module in spec.modules:
        assert repr(module) in message, message


def test_a_missing_extra_names_its_pip_command_in_any_environment():
    """The same guarantee, not conditional on what happens to be installed.

    The test above goes quiet on a machine with every extra present — which is
    every developer machine that has run the format suites once — so the
    message an operator actually sees would be unasserted exactly where it is
    hardest to notice. A spec naming a module nobody ships pins it always.
    """
    spec = registry.AdapterSpec(
        name="phantom",
        extensions=(".phantom",),
        extra="arrow",
        modules=("pyarrow_but_not_really",),
        factory="amex_pii_redactor.adapters.csv:CsvAdapter",
    )
    assert not spec.installed
    with pytest.raises(MissingExtraError, match=r"pip install .*\[arrow\]") as caught:
        spec.build(None, None, RedactOptions())  # type: ignore[arg-type]
    assert "pyarrow_but_not_really" in str(caught.value)


def test_every_spec_names_a_real_extra_and_a_factory():
    for spec in registry.SPECS:
        assert spec.factory.count(":") == 1, spec.name
        if spec.extra is not None:
            assert spec.extra in EXTRAS, spec.name
            assert spec.modules, spec.name


def test_describe_lists_every_format():
    names = {row[0] for row in registry.describe()}
    assert {"csv", "json", "xml", "html", "parquet", "yaml"} <= names


# ------------------------------------------- declared but not implemented


def test_every_declared_format_loads_a_class_or_raises_a_format_error():
    """No spec may reach an operator as a raw ``ModuleNotFoundError``.

    `redact_file("x.yaml")` did exactly that: PyYAML was installed, so the
    extras gate passed, and dispatch then imported an adapter module that had
    never been written. The stack trace named a private module path and no
    action. Every declared format now either loads a class or fails as a
    documented :class:`FormatError`.
    """
    for spec in registry.SPECS:
        try:
            loaded = spec.load()
        except AdapterUnavailableError as exc:
            assert "defect in this build" in str(exc), spec.name
            continue
        assert isinstance(loaded, type), spec.name
        assert hasattr(loaded, "units"), spec.name


def test_a_spec_naming_a_module_that_does_not_exist_says_so():
    spec = registry.AdapterSpec(
        name="phantom",
        extensions=(".phantom",),
        factory="amex_pii_redactor.adapters.phantom:PhantomAdapter",
    )
    with pytest.raises(AdapterUnavailableError, match="does not exist"):
        spec.load()


def test_a_spec_naming_a_class_that_does_not_exist_says_so():
    spec = registry.AdapterSpec(
        name="phantom",
        extensions=(".phantom",),
        factory="amex_pii_redactor.adapters.csv:NoSuchAdapter",
    )
    with pytest.raises(AdapterUnavailableError, match="has no 'NoSuchAdapter'"):
        spec.load()


def test_a_spec_with_no_factory_at_all_says_so():
    spec = registry.AdapterSpec(name="phantom", extensions=(".phantom",))
    with pytest.raises(AdapterUnavailableError, match="declares no adapter factory"):
        spec.load()


def test_a_factory_that_is_not_a_class_is_refused():
    spec = registry.AdapterSpec(
        name="phantom",
        extensions=(".phantom",),
        factory="amex_pii_redactor.adapters.csv:SNIFF_CHARS",
    )
    with pytest.raises(AdapterUnavailableError, match="not a class"):
        spec.load()


def test_an_adapters_own_broken_import_is_not_relabelled(tmp_path, monkeypatch):
    """The two failures must stay apart.

    "this format was never implemented" and "this adapter's own dependency is
    missing" send the reader to different files. Collapsing them would make a
    genuine import bug look like an unbuilt format for as long as it took
    someone to open the module and see that it was there all along.
    """
    (tmp_path / "probe_adapter.py").write_text(
        "import definitely_not_a_real_module_xyz\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = registry.AdapterSpec(
        name="probe", extensions=(".probe",), factory="probe_adapter:ProbeAdapter"
    )
    with pytest.raises(ModuleNotFoundError) as caught:
        spec.load()
    assert caught.value.name == "definitely_not_a_real_module_xyz"


def test_an_unbuilt_format_fails_as_a_format_error_end_to_end(
    redactor, tmp_path, monkeypatch
):
    """The user-visible half of the same bug, asserted through `redact_file`.

    Forced by pointing a real spec at a module that was never written, rather
    than by hunting for one that happens to be unimplemented. Every declared
    format has an adapter today, so searching would skip — and this is exactly
    the assertion that has to survive the next format being declared ahead of
    being built, which is how the yaml bug reached users.
    """
    spec = registry.get("text")
    broken = dataclasses.replace(
        spec, factory="amex_pii_redactor.adapters.not_written_yet:Adapter"
    )
    # Dispatch reads the name index, not SPECS -- patching the tuple alone
    # would leave the real adapter in place and this test passing for nothing.
    monkeypatch.setitem(registry._BY_NAME, "text", broken)
    src = tmp_path / "data.txt"
    src.write_bytes(b"whatever\n")
    with pytest.raises(FormatError) as exc:
        redactor.redact_file(src, format="text")
    message = str(exc.value)
    assert "not_written_yet" in message, message
    assert "install" in message.lower(), "must say an install cannot fix it"


def test_every_declared_format_actually_loads():
    """The invariant behind the test above: no spec may be a dangling promise."""
    for spec in registry.SPECS:
        if spec.installed:
            assert isinstance(spec.load(), type), spec.name


# --------------------------------------------------------------- extras


def test_find_module_answers_without_importing():
    assert find_module("json") == "json"
    assert find_module("definitely_not_a_module_39") is None
    assert have(("json", "csv"))
    assert not have(("json", "definitely_not_a_module_39"))


def test_require_raises_for_an_unknown_extra():
    with pytest.raises(KeyError, match="unknown extra"):
        require("json", extra="nope", fmt="nope")


def test_require_returns_the_module_when_present():
    assert require("json", extra="yaml", fmt="json").__name__ == "json"


# --------------------------------------------------------------- encoding


def test_explicit_encoding_wins():
    data = "café".encode("latin-1")
    assert decode_bytes(data, origin="x", encoding="latin-1").text == "café"


def test_utf8_bom_is_honoured_and_stripped():
    got = decode_bytes(codecs.BOM_UTF8 + b"hi", origin="x")
    assert got.text == "hi"
    assert got.encoding == "utf-8-sig"
    assert got.from_bom


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32"])
def test_utf16_and_utf32_boms_round_trip(encoding):
    data = "ssn 123-45-6789".encode(encoding)
    if not data.startswith(codecs.BOM_UTF16_LE + b"\x00\x00"):
        pass  # utf-16-le/-be have no BOM; those rely on detection or explicit
    got = decode_bytes(data, origin="x", encoding=encoding)
    assert got.text == "ssn 123-45-6789"


def test_plain_utf8_needs_no_bom():
    assert decode_bytes("héllo".encode(), origin="x").encoding == "utf-8"


def test_undecodable_bytes_fail_loudly_and_never_become_mojibake():
    """latin-1 would "succeed" on anything. That is exactly why it is not tried."""
    with pytest.raises(DecodeError, match="could not decode losslessly"):
        decode_bytes(b"ssn \xff\xfe\xff 123", origin="bad.txt")


def test_decode_error_names_the_file():
    with pytest.raises(DecodeError, match="bad.txt"):
        decode_bytes(b"plain \x81\x8f text", origin="bad.txt")


def test_a_lying_bom_is_an_error_not_a_second_guess():
    with pytest.raises(DecodeError, match="byte-order mark declares"):
        decode_bytes(codecs.BOM_UTF32_LE + b"\xff", origin="x")


def test_explicit_encoding_that_cannot_decode_says_so():
    with pytest.raises(DecodeError, match="cannot decode as 'ascii'"):
        decode_bytes("café".encode(), origin="x", encoding="ascii")


def test_probe_tolerates_a_multibyte_char_cut_by_the_sample_boundary():
    """The head is a prefix; a half-read é is not a decode failure."""
    head = b"aaa" + "é".encode()[:1]
    assert probe_encoding(head, origin="x") == "utf-8"


def test_probe_reports_the_bom_encoding():
    assert probe_encoding(codecs.BOM_UTF8 + b"a", origin="x") == "utf-8-sig"
    assert sniff_bom(b"no bom here") is None


# --------------------------------------------------------------- newlines


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (NewlinePolicy.PRESERVE, "a\r\nb\nc\rd"),
        (NewlinePolicy.LF, "a\nb\nc\nd"),
        (NewlinePolicy.CRLF, "a\r\nb\r\nc\r\nd"),
        (NewlinePolicy.CR, "a\rb\rc\rd"),
    ],
)
def test_apply_newline(policy, expected):
    assert apply_newline("a\r\nb\nc\rd", policy) == expected


def test_dominant_newline_prefers_the_common_ending():
    assert dominant_newline("a\r\nb\r\nc\n") == "\r\n"
    assert dominant_newline("a\nb\nc\r\n") == "\n"
    assert dominant_newline("no endings") == "\n"


def test_newline_writer_handles_a_crlf_split_across_writes():
    """The one case a naive per-write regex turns into two line breaks."""
    import io

    buf = io.StringIO()
    w = NewlineWriter(buf, NewlinePolicy.LF)
    w.write("line one\r")
    w.write("\nline two")
    w.close()
    assert buf.getvalue() == "line one\nline two"


def test_newline_writer_flushes_a_trailing_bare_cr():
    import io

    buf = io.StringIO()
    w = NewlineWriter(buf, NewlinePolicy.CRLF)
    w.write("end\r")
    w.close()
    assert buf.getvalue() == "end\r\n"


def test_newline_writer_preserve_is_a_passthrough():
    import io

    buf = io.StringIO()
    w = NewlineWriter(buf, NewlinePolicy.PRESERVE)
    w.write("a\r\nb\rc\n")
    w.close()
    assert buf.getvalue() == "a\r\nb\rc\n"


# --------------------------------------------------------------- sinks


def test_atomic_sink_replaces_only_on_success(tmp_path):
    dst = tmp_path / "out.txt"
    dst.write_text("previous content", encoding="utf-8")
    with pytest.raises(RuntimeError), AtomicTextSink(dst) as fh:
        fh.write("half a file")
        raise RuntimeError("boom")
    assert dst.read_text(encoding="utf-8") == "previous content"
    assert list(tmp_path.glob(".*tmp")) == []


def test_atomic_sink_writes_on_clean_exit(tmp_path):
    dst = tmp_path / "sub" / "out.txt"
    with AtomicTextSink(dst) as fh:
        fh.write("done")
    assert dst.read_text(encoding="utf-8") == "done"


def test_atomic_binary_sink_replaces_only_on_success(tmp_path):
    """Half a zip is not a spreadsheet with some rows missing — it is a file
    no reader will open."""
    dst = tmp_path / "out.xlsx"
    dst.write_bytes(b"previous content")
    with pytest.raises(RuntimeError), AtomicBinarySink(dst) as fh:
        fh.write(b"PK\x03\x04half")
        raise RuntimeError("boom")
    assert dst.read_bytes() == b"previous content"
    assert list(tmp_path.glob(".*tmp")) == []


def test_atomic_binary_sink_writes_on_clean_exit(tmp_path):
    dst = tmp_path / "sub" / "out.xlsx"
    with AtomicBinarySink(dst) as fh:
        fh.write(b"\x00\x01\x02")
    assert dst.read_bytes() == b"\x00\x01\x02"


def test_collecting_bytes_sink_publishes_only_on_clean_exit():
    sink = CollectingBytesSink()
    with sink as fh:
        fh.write(b"\xff\xfe")
    assert sink.data == b"\xff\xfe"

    failed = CollectingBytesSink()
    with pytest.raises(RuntimeError), failed as fh:
        fh.write(b"partial")
        raise RuntimeError("boom")
    assert failed.data is None


def test_the_two_collecting_sinks_do_not_share_an_attribute():
    """`redact_path` reads `text` or `data` off whichever it built. If both
    carried both, a binary format would hand back a plausible-looking string."""
    assert not hasattr(CollectingBytesSink(), "text")
    assert not hasattr(CollectingSink(), "data")


def test_collecting_sink_publishes_only_on_clean_exit():
    sink = CollectingSink()
    with sink as fh:
        fh.write("hello")
    assert sink.text == "hello"

    failed = CollectingSink()
    with pytest.raises(ValueError), failed as fh:
        fh.write("partial")
        raise ValueError
    assert failed.text is None


# --------------------------------------------------------------- limits


def test_size_cap_raises_with_the_knob_to_raise():
    with pytest.raises(InputTooLargeError, match="max_bytes"):
        check_size(11, Limits(max_bytes=10), origin="big.csv")


def test_depth_cap_raises():
    with pytest.raises(UnsafeDocumentError, match="max_depth"):
        check_depth(11, Limits(max_depth=10), origin="deep.json")


def test_archive_cap_reads_the_directory_and_never_decompresses():
    """A 42 KB zip claiming 4.5 PB is refused from its directory entries
    alone — the sizes are declared there, so the bomb costs nothing to spot."""
    limits = Limits()
    check_archive([("sheet.xml", 1_000, 20_000)], limits, origin="ok.xlsx")
    with pytest.raises(UnsafeDocumentError, match="max_archive_expansion"):
        check_archive([("bomb.xml", 1_000, 10_000_000)], limits, origin="b.xlsx")


def test_archive_cap_also_bounds_the_absolute_size():
    """A modest ratio is still a bomb if the file is big enough."""
    limits = Limits(max_bytes=1_000_000)
    with pytest.raises(UnsafeDocumentError, match="max_bytes"):
        check_archive([("big.xml", 500_000, 2_000_000)], limits, origin="b.xlsx")


def test_the_archive_cap_is_looser_than_the_entity_cap_on_purpose():
    """OOXML deflates 20-50x routinely; max_expansion=10 would refuse real
    spreadsheets."""
    assert Limits().max_archive_expansion > Limits().max_expansion * 10


def test_an_empty_archive_is_not_a_division_by_zero():
    check_archive([], Limits(), origin="empty.xlsx")


def test_limits_reject_nonsense():
    with pytest.raises(ValueError, match="max_depth"):
        Limits(max_depth=0)


# --------------------------------------------------------------- fieldctx


def test_blob_keeps_the_leaf_nearest():
    assert blob("customer", "billing", "routingNumber") == "routingNumber billing customer"


def test_blob_drops_indices_and_blanks():
    assert blob("items", "3", "", "ssn") == "ssn items"
    assert blob("rows[12]", "taxId") == "taxId rows"


def test_blob_is_empty_when_nothing_is_left():
    assert blob() == ""
    assert blob("", "  ") == ""
    assert blob("0", "[3]") == ""


def test_blob_is_bounded():
    assert len(blob(*[f"segment{i}" for i in range(50)])) <= 160


def test_blob_does_not_split_camel_case():
    """The context matcher already handles camelCase; splitting here would be
    a second, untested implementation of the same word-boundary rule."""
    assert blob("accountNumber") == "accountNumber"


def test_path_collapses_indices_for_aggregation():
    assert path("customers", "3", "ssn") == "customers[].ssn"
    assert path("rows[7]", "taxId") == "rows[].taxId"


# --------------------------------------------------------------- packing


def _units(texts, *, context="", group=-1):
    return [
        TextUnit(uid=i, text=t, context=context, group=group if group >= 0 else i)
        for i, t in enumerate(texts)
    ]


def test_pack_records_each_unit_start():
    units = _units(["one", "two", "three"])
    packed, starts, _ = pack(units)
    for unit, start in zip(units, starts):
        assert packed[start : start + len(unit.text)] == unit.text


def test_pack_builds_a_valid_ambient_map():
    units = [
        TextUnit(uid=i, text=f"value{i}", context="routing_number", group=i)
        for i in range(5)
    ]
    _, starts, ambient = pack(units)
    assert len(ambient.bounds) == 5
    for start, unit in zip(starts, units):
        assert ambient.for_span(start, start + len(unit.text)) == "routing_number"


def test_pack_skips_ambient_for_empty_units():
    """A zero-width region can contain no candidate; adding one costs a bound."""
    units = [TextUnit(uid=0, text="", context="ssn", group=0)]
    _, _, ambient = pack(units)
    assert not ambient


def test_group_separator_blocks_forward_context():
    """A record must never be labelled by the record below it."""
    recognizers = build_recognizers(RedactorConfig.pattern_only())
    widest_after = max(r.context_window[1] for r in recognizers)
    assert len(GROUP_SEP) > widest_after


def test_carry_covers_every_backward_context_window():
    """Otherwise a value at a batch boundary would score differently.

    The hesitation bridge is part of the backward reach, not an extra on top of
    it: a context word `BRIDGE_REACH` characters beyond a recognizer's own
    window still counts when only a stall separates the two. A carry sized to
    the window alone would drop exactly those, and the value's score would once
    again depend on where the batch happened to be cut.
    """
    recognizers = build_recognizers(RedactorConfig.pattern_only())
    widest_before = max(r.context_window[0] for r in recognizers)
    assert CONTEXT_CARRY >= widest_before + BRIDGE_REACH


def test_carry_is_prepended_and_owns_no_unit():
    units = _units(["021000021"])
    packed, starts, _ = pack(units, carry="routing number ")
    assert packed.startswith("routing number ")
    assert starts[0] > len("routing number ")


def test_same_group_units_are_packed_adjacently():
    units = [TextUnit(uid=i, text=f"c{i}", group=7) for i in range(3)]
    packed, _, _ = pack(units)
    assert packed == "c0\nc1\nc2"


# --------------------------------------------------------------- splitting


def _finding(start, end, text):
    return Finding(
        sde_id="SDE_11",
        mask="SSN",
        start=start,
        end=end,
        score=0.9,
        source=DetectionSource.PATTERN,
        matched_text=text,
    )


def test_split_attributes_findings_to_their_unit():
    units = _units(["clean", "123-45-6789", "clean"])
    packed, starts, _ = pack(units)
    at = packed.index("123-45-6789")
    outcomes = split(
        units, starts, [_finding(at, at + 11, "123-45-6789")], DEFAULT_MASK_POLICY
    )
    assert [o.text for o in outcomes] == ["clean", "<SSN>", "clean"]
    assert outcomes[1].findings[0].start == 0


def test_split_clips_a_straddling_finding_to_both_units():
    """Trimming can only over-redact; dropping the span would leak both halves."""
    units = _units(["12345", "6789"], group=3)
    packed, starts, _ = pack(units)
    outcomes = split(
        units, starts, [_finding(0, len(packed), packed)], DEFAULT_MASK_POLICY
    )
    assert [o.text for o in outcomes] == ["<SSN>", "<SSN>"]
    assert outcomes[0].findings[0].matched_text == "12345"
    assert outcomes[1].findings[0].matched_text == "6789"


def test_split_ignores_findings_that_fall_only_in_the_carry():
    units = _units(["clean"])
    _, starts, _ = pack(units, carry="123-45-6789")
    outcomes = split(units, starts, [_finding(0, 11, "123-45-6789")], DEFAULT_MASK_POLICY)
    assert outcomes[0].text == "clean"
    assert outcomes[0].findings == ()


def test_split_is_linear_not_quadratic():
    """A merge walk, not a search per unit — 5k units x 5k findings would crawl."""
    units = _units([f"123-45-678{i % 10}" for i in range(5_000)])
    packed, starts, _ = pack(units)
    findings = [_finding(s, s + 11, packed[s : s + 11]) for s in starts]
    outcomes = split(units, starts, findings, DEFAULT_MASK_POLICY)
    assert all(o.text == "<SSN>" for o in outcomes)


# --------------------------------------------------------------- splicing


def test_splice_without_an_escaper_matches_build_redacted():
    from amex_pii_redactor.masking import build_redacted

    text = "ssn 123-45-6789 end"
    findings = [_finding(4, 15, "123-45-6789")]
    assert splice(text, findings, DEFAULT_MASK_POLICY, None) == build_redacted(
        text, findings, DEFAULT_MASK_POLICY
    )


def test_splice_escapes_only_the_mask():
    """Escaping the whole output would rewrite bytes the adapter promised to keep."""
    import html as html_mod

    text = "a < b, ssn 123-45-6789"
    out = splice(
        text, [_finding(11, 22, "123-45-6789")], DEFAULT_MASK_POLICY, html_mod.escape
    )
    assert out == "a < b, ssn &lt;SSN&gt;"


# --------------------------------------------------------------- batching


def test_batched_never_splits_a_group():
    units = [TextUnit(uid=i, text="x" * 10, group=i // 3) for i in range(9)]
    batches = list(batched(units, max_units=1, max_chars=1))
    for batch in batches:
        groups = {u.group for u in batch}
        assert len(groups) == 1
    assert sum(len(b) for b in batches) == 9


def test_batched_bounds_by_characters_too():
    units = [TextUnit(uid=i, text="x" * 1000, group=i) for i in range(10)]
    batches = list(batched(units, max_units=1_000_000, max_chars=2_500))
    assert len(batches) > 1


def test_batched_of_nothing_is_nothing():
    assert list(batched([], max_units=10, max_chars=10)) == []


# --------------------------------------------------------------- report


def _report_findings():
    return [
        Finding("SDE_11", "SSN", 0, 11, 0.95, DetectionSource.PATTERN, "123-45-6789"),
    ]


def test_report_hashes_values_by_default():
    b = ReportBuilder(ReportOptions())
    b.add(0, "row 2, column ssn", "ssn", _report_findings())
    report = b.build(source="f.csv", fmt="csv", fidelity="semantic",
                     encoding="utf-8", budget="cores=2")
    assert not report.contains_plaintext
    assert "123-45-6789" not in report.to_json()
    assert report.records[0].findings[0].value.startswith(DIGEST_PREFIX)


def test_report_salt_is_fresh_per_run_and_not_recorded():
    """A published salt makes a digest of a 10^9-value space a formality."""
    digests = set()
    for _ in range(3):
        b = ReportBuilder(ReportOptions())
        b.add(0, "a", "ssn", _report_findings())
        report = b.build(source="f", fmt="csv", fidelity="semantic",
                         encoding="utf-8", budget="")
        digests.add(report.records[0].findings[0].value)
        assert "salt" not in report.to_json()
    assert len(digests) == 3


def test_report_salt_can_be_pinned_for_cross_run_comparison():
    values = []
    for _ in range(2):
        b = ReportBuilder(ReportOptions(salt=b"pinned"))
        b.add(0, "a", "ssn", _report_findings())
        values.append(
            b.build(source="f", fmt="csv", fidelity="semantic",
                    encoding="utf-8", budget="").records[0].findings[0].value
        )
    assert values[0] == values[1]


def test_report_plaintext_needs_the_explicit_opt_in():
    b = ReportBuilder(ReportOptions(include_plaintext_values=True))
    b.add(0, "a", "ssn", _report_findings())
    report = b.build(source="f", fmt="csv", fidelity="semantic",
                     encoding="utf-8", budget="")
    assert report.contains_plaintext
    assert "123-45-6789" in report.to_json()


def test_report_aggregates_by_sde_and_column():
    b = ReportBuilder(ReportOptions())
    b.add(0, "row 2, column ssn", "ssn", _report_findings())
    b.add(1, "row 3, column ssn", "ssn", _report_findings())
    b.skip(5)
    report = b.build(source="f", fmt="csv", fidelity="semantic",
                     encoding="utf-8", budget="")
    assert report.by_sde == {"SDE_11": 2}
    assert report.by_column == {"ssn": 2}
    assert report.units_scanned == 7
    assert report.findings_total == 2


def test_report_unit_records_are_capped():
    b = ReportBuilder(ReportOptions(max_units=2))
    for i in range(10):
        b.add(i, f"row {i}", "ssn", _report_findings())
    report = b.build(source="f", fmt="csv", fidelity="semantic",
                     encoding="utf-8", budget="")
    assert len(report.records) == 2
    assert report.records_truncated
    assert report.findings_total == 10  # totals stay complete


def test_report_summary_carries_no_values():
    b = ReportBuilder(ReportOptions(include_plaintext_values=True))
    b.add(0, "a", "ssn", _report_findings())
    report = b.build(source="f", fmt="csv", fidelity="semantic",
                     encoding="utf-8", budget="cores=2")
    assert "123-45-6789" not in report.summary()


# --------------------------------------------------------------- options


def test_options_validate():
    with pytest.raises(ConfigError, match="batch_units"):
        RedactOptions(batch_units=0)
    with pytest.raises(ConfigError, match="csv_delimiter"):
        RedactOptions(csv_delimiter=";;")
    with pytest.raises(ConfigError, match="max_units"):
        ReportOptions(max_units=0)


def test_options_coerce_a_string_newline_policy():
    assert RedactOptions(newline="lf").newline is NewlinePolicy.LF  # type: ignore[arg-type]


# --------------------------------------------------------------- source


def test_source_from_path_reads_only_the_head(tmp_path):
    p = tmp_path / "big.txt"
    p.write_bytes(b"a" * 200_000)
    src = Source.from_path(p)
    assert len(src.head) == 65_536
    assert src.size == 200_000
    assert src.data is None


def test_source_size_cap_is_checked_before_reading(tmp_path):
    p = tmp_path / "big.txt"
    p.write_bytes(b"a" * 1000)
    with pytest.raises(InputTooLargeError):
        Source.from_path(p, limits=Limits(max_bytes=100))


def test_source_open_text_does_not_translate_newlines(tmp_path):
    p = tmp_path / "crlf.txt"
    p.write_bytes(b"a\r\nb\n")
    with Source.from_path(p).open_text() as fh:
        assert fh.read() == "a\r\nb\n"


# --------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def redactor():
    from amex_pii_redactor.engine import Redactor

    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def test_wrong_extension_content_is_refused_end_to_end(redactor, tmp_path):
    p = tmp_path / "book.csv"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", "<sheetData/>")
    with pytest.raises(FormatMismatchError):
        redactor.redact_file(p)


def test_zero_findings_on_a_non_empty_file_warns(redactor, tmp_path):
    p = tmp_path / "clean.txt"
    p.write_text("nothing sensitive here at all\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="no findings at all"):
        redactor.redact_file(p)


def test_zero_findings_warning_can_be_turned_off(redactor, tmp_path):
    p = tmp_path / "clean.txt"
    p.write_text("nothing sensitive here at all\n", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        redactor.redact_file(p, options=RedactOptions(warn_on_zero_findings=False))


def test_empty_file_does_not_warn(redactor, tmp_path):
    p = tmp_path / "empty.txt"
    p.write_bytes(b"")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = redactor.redact_file(p)
    assert result.redacted_text == ""


def test_undecodable_file_fails_loudly(redactor, tmp_path):
    p = tmp_path / "bad.txt"
    p.write_bytes(b"ssn 123-45-6789 \xff\xfe\xff\xfe")
    with pytest.raises(DecodeError):
        redactor.redact_file(p)


def test_utf8_bom_survives_a_round_trip(redactor, tmp_path):
    src = tmp_path / "bom.txt"
    dst = tmp_path / "out.txt"
    src.write_bytes(codecs.BOM_UTF8 + b"ssn 123-45-6789")
    redactor.redact_file(src, output_path=dst)
    assert dst.read_bytes() == codecs.BOM_UTF8 + b"ssn <SSN>"


def test_utf16_file_is_detected_from_its_bom(redactor, tmp_path):
    src = tmp_path / "u16.txt"
    src.write_bytes("ssn 123-45-6789".encode("utf-16"))
    result = redactor.redact_file(src)
    assert result.redacted_text == "ssn <SSN>"
    assert result.encoding == "utf-16"


def test_output_is_atomic_and_leaves_no_temp_files(redactor, tmp_path):
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("ssn 123-45-6789", encoding="utf-8")
    redactor.redact_file(src, output_path=dst)
    assert list(tmp_path.glob(".*.amexpii.*")) == []


def test_options_and_shortcuts_cannot_both_be_given(redactor, tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="either options="):
        redactor.redact_file(p, format="text", options=RedactOptions())


def test_result_declares_its_fidelity_and_format(redactor, tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("ssn 123-45-6789", encoding="utf-8")
    result = redactor.redact_file(p)
    assert result.format == "text"
    assert result.fidelity is Fidelity.BYTE_EXACT
    assert result.document_findings
    assert result.findings[0].start == 4


def test_text_is_byte_exact_apart_from_the_redaction(redactor, tmp_path):
    """Including line endings: a byte-exact claim covers those too."""
    src = tmp_path / "mixed.txt"
    dst = tmp_path / "out.txt"
    src.write_bytes(b"a\r\nssn 123-45-6789\rb\nc")
    redactor.redact_file(src, output_path=dst)
    assert dst.read_bytes() == b"a\r\nssn <SSN>\rb\nc"


def test_newline_policy_normalizes_output(redactor, tmp_path):
    src = tmp_path / "mixed.txt"
    dst = tmp_path / "out.txt"
    src.write_bytes(b"a\r\nssn 123-45-6789\rb\nc")
    redactor.redact_file(
        src, output_path=dst, options=RedactOptions(newline=NewlinePolicy.LF)
    )
    assert dst.read_bytes() == b"a\nssn <SSN>\nb\nc"
