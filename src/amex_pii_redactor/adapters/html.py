"""HTML — text nodes and selected attributes, spliced back byte-exactly.

Two decisions shape this adapter, and both are about not damaging a document
that a browser will render.

**Masks are escaped.** A raw ``<SSN>`` written into a text node is a *tag*, and
everything after it up to the next ``>`` becomes part of it — the redaction
silently eats the rest of the paragraph. Inside an attribute a raw mask can
close the quote and open a new attribute. So the mask, and only the mask, is
escaped, per unit, for the context it lands in.

**Nothing is re-serialized.** `html.parser` is a tolerant parser over
irrecoverably sloppy markup: re-emitting a parsed tree would "fix" unclosed
tags, reorder attributes, and normalize entity spellings across the whole file.
Instead every unit records its exact span in the source, and the output is the
original text with those spans replaced. Fidelity is **byte-exact**, and
`result.findings` carries real document offsets.

`<script>` and `<style>` are skipped by default: their content is code, a
minified bundle looks like nothing but false positives, and a mask spliced into
a JavaScript string literal breaks the page. `<label>`, `<th>`, `name=` and
`aria-label=` are read as field names — a form is a schema, and the label is
its column header.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape, unescape
from html.parser import HTMLParser

from ..errors import MalformedDocumentError
from .base import Fidelity, MaterializedAdapter, TextUnit, UnitOutcome
from .fieldctx import blob

#: Elements whose text labels the *next* input, the way a header labels a
#: column. A form is a schema; this is where its column names live.
LABEL_TAGS = frozenset({"label", "th", "dt", "legend", "caption"})

#: Attributes that name a field rather than carry one.
NAMING_ATTRIBUTES = ("aria-label", "placeholder", "name", "id", "for")

#: Elements a <label> can be naming.
FORM_CONTROLS = frozenset({"input", "select", "textarea", "output"})

#: Elements with no end tag. Pushing one onto the open-element stack leaves it
#: there for the rest of the document, and every address after it is wrong.
VOID_ELEMENTS = frozenset(
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
)

#: One attribute inside a raw start tag, with its value's span. Used to locate
#: an attribute value in the original source, because HTMLParser hands over
#: decoded attributes with no offsets.
_ATTR = re.compile(
    r"""(?P<name>[^\s=/>]+)\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\s>]+))""",
    re.VERBOSE,
)


def escape_text(mask: str) -> str:
    """Mask for a text node: `<SSN>` would otherwise open a tag."""
    return escape(mask, quote=False)


def escape_attribute(mask: str) -> str:
    """Mask for an attribute value: also escape quotes, which close it."""
    return escape(mask, quote=True)


@dataclass
class HtmlAdapter(MaterializedAdapter):
    """One document; units carry source spans so output is spliced, not rebuilt."""

    name: str = field(init=False, default="html")
    fidelity: Fidelity = field(init=False, default=Fidelity.BYTE_EXACT)

    def __post_init__(self) -> None:
        self.document_length = 0
        self._text = ""
        self._spans: list[tuple[int, int]] = []
        """Source span per unit, in unit order; parallel to the units."""

    def collect(self) -> Sequence[TextUnit]:
        self._text = self.source.read_text(errors=self.options.errors)
        self.document_length = len(self._text)
        if not self._text:
            return ()
        collector = _Collector(self._text, self.options, self.source.origin)
        collector.feed(self._text)
        collector.close()
        collector.finish(len(self._text))
        self._spans = collector.spans
        return collector.units

    def emit(self, outcomes: Mapping[int, UnitOutcome]) -> None:
        """Splice the redacted units back into the original source.

        Single pass over sorted, non-overlapping spans — the same shape as
        `masking.build_redacted`, and for the same reason: repeated
        `str.replace` would rewrite occurrences the parser never claimed.
        """
        if not self._text:
            return
        parts: list[str] = []
        cursor = 0
        for uid, (start, end) in enumerate(self._spans):
            outcome = outcomes.get(uid)
            if outcome is None or not outcome.changed:
                continue
            parts.append(self._text[cursor:start])
            raw = self._text[start:end]
            # A run that carried entity references was scanned decoded, so its
            # untouched characters come back decoded too and have to be
            # re-escaped whole -- masks included, which is why such units carry
            # no mask escaper. Byte-exactness is therefore given up for
            # *redacted* entity-bearing runs only; a run with no findings is
            # never rewritten at all.
            parts.append(escape(outcome.text, quote=False) if unescape(raw) != raw
                         else outcome.text)
            cursor = end
        parts.append(self._text[cursor:])
        self.out.write("".join(parts))


class _Collector(HTMLParser):
    """Walks the source, emitting a unit and a source span for each value.

    ``convert_charrefs=False`` deliberately: with conversion on, `handle_data`
    receives decoded text whose length no longer matches the source, and every
    span would be wrong by however many entities preceded it. Off, an entity
    arrives as its own event and simply ends the current run of scannable text.
    """

    def __init__(self, text: str, options, origin: str) -> None:
        super().__init__(convert_charrefs=False)
        self._text = text
        self._options = options
        self._origin = origin
        self._line_starts = _line_starts(text)
        self._skip_depth = 0
        self._open: list[str] = []
        self._label = ""
        """The last <label>'s text — the field name for the control it precedes,
        and cleared once that control has used it. Left standing it would label
        every remaining input on the page with the first label on it."""
        self._labelling = False
        self._headers: list[list[str]] = []
        """Header text per column, per open <table>."""
        self._column = -1
        self._cell = ""
        self._run_start: int | None = None
        """Source offset where the current text run began."""
        self.units: list[TextUnit] = []
        self.spans: list[tuple[int, int]] = []

    # ----------------------------------------------------------- positions

    def _offset(self) -> int:
        line, column = self.getpos()
        return self._line_starts[line - 1] + column

    # ------------------------------------------------------------- events

    def handle_starttag(self, tag: str, attrs) -> None:
        self._flush_run()
        if tag in self._options.html_skip_tags:
            self._skip_depth += 1
        if tag not in VOID_ELEMENTS:
            self._open.append(tag)
        if tag == "table":
            self._headers.append([])
        elif tag == "tr":
            self._column = -1
        elif tag in ("th", "td"):
            self._column += 1
            self._cell = tag
        if tag in LABEL_TAGS:
            self._labelling = True
            self._label = ""
        if self._skip_depth:
            return
        self._scan_attributes(tag, attrs)

    def handle_startendtag(self, tag: str, attrs) -> None:
        self._flush_run()
        if self._skip_depth or tag in self._options.html_skip_tags:
            return
        self._scan_attributes(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        self._flush_run()
        if tag in self._options.html_skip_tags and self._skip_depth:
            self._skip_depth -= 1
        if tag in LABEL_TAGS:
            self._labelling = False
        if tag in ("th", "td"):
            self._cell = ""
        elif tag == "table" and self._headers:
            self._headers.pop()
        if tag in self._open:
            # Sloppy markup closes tags that were never opened; unwinding to
            # the match is what a browser does and what keeps the stack sane.
            while self._open and self._open.pop() != tag:
                pass

    def handle_data(self, data: str) -> None:
        self._open_run()

    def handle_entityref(self, name: str) -> None:
        """`&amp;` and friends are part of the text run, not a break in it."""
        self._open_run()

    def handle_charref(self, name: str) -> None:
        """`123&#45;45&#45;6789` renders as an SSN. Treating each fragment as
        its own value meant nothing matched and the number shipped in the
        clear — the entities are the whole point of writing it that way."""
        self._open_run()

    def _open_run(self) -> None:
        """Note where the current run of scannable text began."""
        if self._skip_depth:
            return
        if self._run_start is None:
            self._run_start = self._offset()

    def _flush_run(self, end: int | None = None) -> None:
        """Emit the buffered text run as one unit.

        Called before every non-text event, so the run ends exactly where the
        next markup begins. Entity references are resolved for scanning: the
        detectors see what a browser would render, which is the only text that
        can actually leak.
        """
        start, self._run_start = self._run_start, None
        if start is None:
            return
        stop = self._offset() if end is None else end
        raw = self._text[start:stop]
        if not raw:
            return
        text = unescape(raw)
        if not text.strip():
            return
        if self._labelling:
            self._label = text.strip()
            if self._cell == "th" and self._headers:
                self._remember_header(self._label)
        self._emit(
            text,
            start,
            stop,
            address=f"{self._path()} text",
            column=self._path(),
            context=blob(self._field_name(), self._open[-1] if self._open else ""),
            # A run holding entities is re-escaped whole on output, so the mask
            # must not be escaped twice; see `HtmlAdapter.emit`.
            escaper=None if text != raw else escape_text,
        )

    def _remember_header(self, text: str) -> None:
        """A <th>'s text is the name of its column, for every <td> below it."""
        headers = self._headers[-1]
        while len(headers) <= self._column:
            headers.append("")
        headers[self._column] = text

    def _field_name(self) -> str:
        """What names this value: its table column, or the label before it."""
        if self._cell == "td" and self._headers:
            headers = self._headers[-1]
            if 0 <= self._column < len(headers):
                return headers[self._column]
        return ""

    def handle_comment(self, data: str) -> None:
        """Comments ship to the browser, so they are scanned like any text.

        A developer note holding a real customer's SSN is a genuine leak, and
        the fact that it is invisible on the page is exactly why nobody looks.
        """
        self._flush_run()
        if self._skip_depth or not data.strip():
            return
        start = self._offset() + len("<!--")
        self._emit(
            data,
            start,
            start + len(data),
            address=f"{self._path()} comment",
            column="(comment)",
            context="",
            escaper=escape_text,
        )

    # --------------------------------------------------------- attributes

    def _scan_attributes(self, tag: str, attrs: Sequence[tuple[str, str | None]]) -> None:
        wanted = self._options.html_attributes
        if not wanted:
            return
        raw = self.get_starttag_text()
        if raw is None:  # pragma: no cover - always set inside a start-tag handler
            return
        tag_start = self._offset()
        names = {name for name, _ in attrs}
        own = [
            value
            for key in NAMING_ATTRIBUTES
            for name, value in attrs
            if name == key and value
        ]
        label = self._label
        if tag in FORM_CONTROLS:
            # A <label> names the control that follows it and nothing after
            # that; leaving it standing would label every remaining input on
            # the page with the first label on the page.
            self._label = ""
        naming = blob(*own, label, self._field_name())
        for match in _ATTR.finditer(raw):
            name = match.group("name").lower()
            if name not in wanted or name not in names:
                continue
            group = "dq" if match.group("dq") is not None else (
                "sq" if match.group("sq") is not None else "bare"
            )
            value = match.group(group)
            if not value or not value.strip():
                continue
            start = tag_start + match.start(group)
            self._emit(
                value,
                start,
                start + len(value),
                address=f"{self._path()} <{tag}> @{name}",
                column=f"{tag}@{name}",
                context=naming,
                escaper=escape_attribute,
            )

    # ------------------------------------------------------------ helpers

    def _emit(
        self,
        text: str,
        start: int,
        end: int,
        *,
        address: str,
        column: str,
        context: str,
        escaper,
    ) -> None:
        if unescape(self._text[start:end]) != text:
            # Every span this adapter records is spliced back into the source,
            # so a wrong one corrupts unrelated markup. Checked per unit and
            # refused rather than written: there is no safe way to continue.
            raise MalformedDocumentError(
                f"{self._origin}: could not locate a value in the source "
                f"(span [{start}, {end}) holds {self._text[start:end]!r}, "
                f"expected {text!r}); refusing to splice"
            )
        self.units.append(
            TextUnit(
                uid=len(self.units),
                text=text,
                address=address,
                context=context,
                column=column,
                group=len(self.units),
                origin=start,
                escaper=escaper,
            )
        )
        self.spans.append((start, end))

    def finish(self, end: int) -> None:
        """Flush the trailing run, which no later event will close."""
        self._flush_run(end)

    def _path(self) -> str:
        return ".".join(self._open[-3:]) or "(root)"


def _line_starts(text: str) -> list[int]:
    """Absolute offset of each line start, so `getpos()` becomes an offset.

    `HTMLParser` reports (line, column) and nothing else, and every span this
    adapter splices depends on turning that into an index. One pass, and the
    `_emit` assertion checks the result on every single unit.
    """
    starts = [0]
    position = text.find("\n")
    while position != -1:
        starts.append(position + 1)
        position = text.find("\n", position + 1)
    starts.append(len(text))
    return starts
