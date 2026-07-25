"""XML — text nodes and attribute values, with DTDs refused outright.

`xml.etree.ElementTree` expands internal entities, and it is not close:

    <!ENTITY lol "lol"> ... four levels of ten ...
    <lolz>&lol4;</lolz>          400 bytes in, 30,000 characters out

Five more levels is three billion. The expansion happens inside the C parser
before a single byte reaches this module, so no size cap and no streaming
discipline helps. External entities are already refused by ElementTree (it
raises "undefined entity" rather than fetching), so **internal** declarations
are the whole exposure, and they can only be declared in a DOCTYPE, which can
only appear in the prolog. Refusing any DOCTYPE in the prolog therefore closes
the construct completely, before parsing starts.

That is a deliberate over-refusal in one direction: a legitimate document that
declares harmless entities is refused too. It is refused loudly, and the safe
direction of this particular error is obvious.

**Tag names are never scanned.** A tag names its content the way a JSON key
does, and the ancestor chain becomes the value's field-name blob:
`<customer><bank><routingNumber>` is what makes the digits inside recognisable.

Fidelity is **semantic**. ElementTree does not preserve the XML declaration,
whitespace outside the root, or comments, so the output is a faithful
re-serialization rather than the original bytes. Byte-exactness would mean
mapping expat's byte offsets back through the decode — new offset arithmetic
on the one surface this project treats as its leak risk.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..errors import MalformedDocumentError, UnsafeDocumentError
from .base import Fidelity, MaterializedAdapter, TextUnit, UnitOutcome
from .fieldctx import blob
from .fieldctx import path as join_path
from .io.limits import check_depth

#: Where a unit's redaction is written back:
#: ``(element, "text" | "tail" | attribute-name)``.
Slot = tuple[ET.Element, str]

#: The start of the first element — everything before it is the prolog, and a
#: DOCTYPE is only legal there.
_ELEMENT_START = re.compile(r"<[A-Za-z_]")

_DOCTYPE = re.compile(r"<!DOCTYPE\b")
_ENTITY_DECL = re.compile(r"<!ENTITY\b")


@dataclass
class XmlAdapter(MaterializedAdapter):
    """One document, one unit per text node and scanned attribute value."""

    name: str = field(init=False, default="xml")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def __post_init__(self) -> None:
        self.document_length = 0
        self._root: ET.Element | None = None
        self._slots: list[tuple[Slot, int]] = []

    def collect(self) -> Sequence[TextUnit]:
        text = self.source.read_text(errors=self.options.errors)
        self.document_length = len(text)
        if not text.strip():
            return ()
        refuse_dtd(text, origin=self.source.origin)
        self._root = parse(text, origin=self.source.origin)
        units: list[TextUnit] = []
        self._walk(self._root, units, ancestors=(), group=1, uid=0, depth=0)
        return units

    def emit(self, outcomes: Mapping[int, UnitOutcome]) -> None:
        if self._root is None:
            return
        for (element, target), uid in self._slots:
            outcome = outcomes.get(uid)
            if outcome is None:
                continue
            if target == "text":
                element.text = outcome.text
            elif target == "tail":
                element.tail = outcome.text
            else:
                element.set(target, outcome.text)
        self.out.write(ET.tostring(self._root, encoding="unicode"))

    # ------------------------------------------------------------- walking

    def _walk(
        self,
        element: ET.Element,
        units: list[TextUnit],
        *,
        ancestors: tuple[str, ...],
        group: int,
        uid: int,
        depth: int,
    ) -> int:
        """One group per element: its text and its attributes are one record."""
        check_depth(depth, self.options.limits, origin=self.source.origin)
        tag = localname(element.tag)
        here = (*ancestors, tag)
        label = join_path(*here)
        context = blob(*here)

        if self.options.xml_scan_attributes:
            for name, value in element.attrib.items():
                if not value:
                    continue
                attr = localname(name)
                uid = self._add(
                    units, value, uid, (element, name),
                    address=f"{label}@{attr}",
                    column=f"{label}@{attr}",
                    context=blob(*here, attr),
                    group=group,
                )
        if element.text and element.text.strip():
            uid = self._add(
                units, element.text, uid, (element, "text"),
                address=label, column=label, context=context, group=group,
            )
        for index, child in enumerate(element):
            uid = self._walk(
                child, units,
                ancestors=here,
                group=group * 1_000 + index + 1,
                uid=uid,
                depth=depth + 1,
            )
            if child.tail and child.tail.strip():
                # Mixed content: text *after* a child still belongs to the
                # parent, and skipping it would leave it unscanned.
                uid = self._add(
                    units, child.tail, uid, (child, "tail"),
                    address=f"{label} (after {localname(child.tag)})",
                    column=label, context=context, group=group,
                )
        return uid

    def _add(
        self,
        units: list[TextUnit],
        text: str,
        uid: int,
        slot: Slot,
        *,
        address: str,
        column: str,
        context: str,
        group: int,
    ) -> int:
        units.append(
            TextUnit(
                uid=uid,
                text=text,
                address=address,
                context=context,
                column=column,
                group=group,
            )
        )
        self._slots.append((slot, uid))
        return uid + 1


# ------------------------------------------------------------------ helpers


def refuse_dtd(text: str, *, origin: str) -> None:
    """Raise if the prolog declares a DTD or an entity.

    Scanning only the prolog is not a shortcut: XML permits a DOCTYPE nowhere
    else, and an internal entity can only be declared inside one. A literal
    ``<!DOCTYPE`` sitting in a text node is therefore not mistaken for a
    declaration.
    """
    element = _ELEMENT_START.search(text)
    prolog = text[: element.start()] if element else text
    for pattern, what in ((_DOCTYPE, "DOCTYPE"), (_ENTITY_DECL, "ENTITY")):
        if pattern.search(prolog):
            raise UnsafeDocumentError(
                f"{origin}: refusing a document with a {what} declaration. "
                f"ElementTree expands internal entities inside the C parser — "
                f"four nested levels turn 400 bytes into 30,000 characters and "
                f"nine turn it into three billion — so the declaration is "
                f"refused before parsing rather than bounded afterwards."
            )


def parse(text: str, *, origin: str) -> ET.Element:
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise MalformedDocumentError(f"{origin}: not well-formed XML: {exc}") from exc


def localname(tag: str) -> str:
    """``{urn:x}routingNumber`` -> ``routingNumber``.

    A namespace URI is not a field name; leaving one in the context blob would
    hand the matcher a URL to re-scan on every candidate span.
    """
    return tag.rsplit("}", 1)[-1] if tag.startswith("{") else tag
