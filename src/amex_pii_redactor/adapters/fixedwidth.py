"""Fixed-width text — a table whose column boundaries nothing declares.

This is the format the tabular coverage suite recorded as a leak: 28 of 249
account numbers survived because a `.txt` file was scanned as prose, so the
header line reached the first few rows through the ordinary context window and
nothing at all after that.

**The hard part is deciding that a document is a table, not parsing it.** A
fixed-width table and a block of aligned prose are the same bytes. Guessing
wrong does not merely fail to help — it attributes one column's name to another
column's values, which is how a `qty` column gets redacted as a routing number
and a routing number gets left alone under `qty`. That is worse than not parsing
the file at all, so the sniff refuses whenever it is not sure and
``format="fixedwidth"`` is the way to say "I know, do it anyway".

## What the sniff requires

Every one of these, or the document stays prose:

1. At least four non-empty lines — a header and three rows. Two aligned
   sentences are a coincidence; ten are a table.
2. No blank line inside the body. Prose has paragraphs; a fixed-width table
   does not.
3. A **gutter** of two or more columns that is a space in *every data line*.
   Not "most" — a single line whose value crosses the boundary is the case
   that splits a value in half, and half a routing number matches nothing.
4. At least two fields.
5. Every field non-blank in at least 90% of the data lines. A "column" that is
   usually empty is whitespace between sentences.
6. Every field named by the header line.

Gutters are computed from the **data lines only**. The header is excluded on
purpose: `primary_account_numberBALANCE` is a real header from the corpus and
it has no gap in it at all, so including it would reject the very files this
adapter exists for.

## Header names

A field's name is the header text from that field's start to the *next field's*
start, stripped — not the header sliced at the data's field boundary. The
difference is the whole `primary_account_number` case: its data field is 16
columns wide because that is how long an account number is, and slicing the
header there would name the column `primary_account_` and lose the word the
recognizer needs.

## Output

Each redacted field is **padded back to its original width**, so the table is
still a fixed-width table afterwards. A field nothing was found in is copied
character for character, gutters included, so alignment survives everywhere the
redaction did not land. A mask longer than the field it replaces makes that row
wider — unavoidable, and better than truncating a mask into something that no
longer says what was removed.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .base import Fidelity, MaterializedAdapter, TextUnit, UnitOutcome
from .fieldctx import blob

#: Fewest non-empty lines a document must have before "aligned" means anything.
#: A header plus three rows. Two aligned sentences are a coincidence.
MIN_LINES = 4

#: Narrowest run of always-space columns that counts as a column separator.
MIN_GUTTER = 2

#: Fewest fields a table must have. One field is a list, not a table, and it
#: has no header-to-column mapping worth inferring.
MIN_FIELDS = 2

#: Fraction of data lines that must actually have content in every field.
#: A "column" that is usually blank is the whitespace between sentences.
MIN_FILLED = 0.9

#: Line endings, kept so the output can put back the one each line arrived with.
_EOL = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True, slots=True)
class Layout:
    """Where each field starts and ends, and what the header calls it."""

    fields: tuple[tuple[int, int], ...]
    """``(start, end)`` per field, as column indices into a line."""
    names: tuple[str, ...]
    header: int
    """Index of the header line within the document's lines."""

    def __len__(self) -> int:
        return len(self.fields)


def sniff(text: str) -> Layout | None:
    """The layout this document declares by alignment, or ``None`` if unsure.

    ``None`` is the answer for anything that is not obviously a table, and the
    caller then treats the document as prose. Over-refusing costs the header's
    context; over-accepting attributes one column's name to another column's
    values, and only one of those two can put a wrong mask on a real value.
    """
    raw = _EOL.split(text)
    lines = [line.rstrip() for line in raw]
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) < MIN_LINES:
        return None
    if any(not line for line in lines):
        return None  # a blank line inside the body: paragraphs, not rows

    data = lines[1:]
    width = max(len(line) for line in lines)
    gutters = _gutters(data, width)
    fields = _fields(gutters, width)
    if len(fields) < MIN_FIELDS:
        return None
    if not _filled(data, fields):
        return None
    names = _names(lines[0], fields)
    if not all(_is_column_name(name) for name in names):
        return None
    return Layout(fields=fields, names=names, header=0)


def _is_column_name(name: str) -> bool:
    """Whether this header text names a column rather than being a value.

    A header names a column; a token with no letter in it is data. This is
    what keeps a log file out — ``INFO  2024-01-01 started`` has a gutter, four
    lines and two filled fields, and would otherwise be read as a table whose
    second column is called `2024-01-01 started`. Nothing terrible follows from
    that name (no recognizer's context words are dates), but re-cutting a
    document changes which borderline entities the model finds, in both
    directions — see the "Why this keeps happening" section of
    `docs/performance.md` — so a document is re-cut only when it really is a
    table.
    """
    tokens = name.split()
    if not tokens:
        return False
    return all(any(character.isalpha() for character in token) for token in tokens)


def _gutters(data: Sequence[str], width: int) -> list[tuple[int, int]]:
    """Runs of >= MIN_GUTTER columns that are a space in *every* data line.

    "Every", not "most". A boundary that holds for 95% of lines splits a value
    in the other 5%, and half a routing number matches nothing at all — a
    silent under-redaction, which is the failure this whole adapter exists to
    remove.
    """
    space = [True] * width
    for line in data:
        for column in range(width):
            if column < len(line) and line[column] != " ":
                space[column] = False
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for column in range(width + 1):
        if column < width and space[column]:
            start = column if start is None else start
        elif start is not None:
            if column - start >= MIN_GUTTER:
                runs.append((start, column))
            start = None
    return runs


def _fields(gutters: Sequence[tuple[int, int]], width: int) -> tuple[
    tuple[int, int], ...
]:
    """The spans between the gutters — the columns that hold values."""
    fields: list[tuple[int, int]] = []
    cursor = 0
    for start, end in gutters:
        if start > cursor:
            fields.append((cursor, start))
        cursor = end
    if cursor < width:
        fields.append((cursor, width))
    return tuple(fields)


def _filled(data: Sequence[str], fields: Sequence[tuple[int, int]]) -> bool:
    """Whether every field actually holds something in nearly every row."""
    if not data:
        return False
    for start, end in fields:
        filled = sum(1 for line in data if line[start:end].strip())
        if filled < MIN_FILLED * len(data):
            return False
    return True


def _names(header: str, fields: Sequence[tuple[int, int]]) -> tuple[str, ...]:
    """Each field's name: the header from this field's start to the next one's.

    Deliberately not ``header[start:end]``. A data field is only as wide as its
    widest value, so slicing the header at that boundary truncates the name —
    `primary_account_number` becomes `primary_account_`, and the word the
    recognizer needs is the one that was cut off.
    """
    names: list[str] = []
    for index, (start, _end) in enumerate(fields):
        stop = fields[index + 1][0] if index + 1 < len(fields) else len(header)
        names.append(header[start:stop].strip())
    return tuple(names)


@dataclass
class FixedWidthAdapter(MaterializedAdapter):
    """One unit per non-blank field; one group per row; header as context."""

    name: str = field(init=False, default="fixedwidth")
    fidelity: Fidelity = field(init=False, default=Fidelity.SEMANTIC)

    def __post_init__(self) -> None:
        self.document_length = 0
        self._lines: list[str] = []
        self._endings: list[str] = []
        self._layout: Layout | None = None
        self._slots: list[tuple[int, int]] = []

    def collect(self) -> Sequence[TextUnit]:
        text = self.source.read_text(errors=self.options.errors)
        self.document_length = len(text)
        layout = sniff(text)
        self._layout = layout
        if layout is None:
            # Only reachable through an explicit format="fixedwidth": the
            # caller asserted a layout the bytes do not show. Scanned whole
            # rather than split on invented boundaries.
            self._lines, self._endings = _split(text)
            return (
                (TextUnit(uid=0, text=text, address=self.source.origin, origin=0),)
                if text
                else ()
            )
        self._lines, self._endings = _split(text)
        units: list[TextUnit] = []
        uid = 0
        offset = 0
        for number, line in enumerate(self._lines):
            for column, (start, end) in enumerate(layout.fields):
                value = line[start:end]
                stripped = value.strip()
                if not stripped:
                    continue
                lead = len(value) - len(value.lstrip())
                units.append(
                    TextUnit(
                        uid=uid,
                        text=stripped,
                        address=(
                            f"row {number + 1}, column "
                            f"{layout.names[column] or column + 1}"
                        ),
                        # The header names nothing above itself, exactly as in
                        # the csv adapter, and is scanned like any other row.
                        context=(
                            blob(layout.names[column])
                            if number != layout.header
                            else ""
                        ),
                        column=layout.names[column] or f"column {column + 1}",
                        group=number,
                        origin=offset + start + lead,
                    )
                )
                self._slots.append((number, column))
                uid += 1
            offset += len(line) + len(self._endings[number])
        return units

    def emit(self, outcomes: Mapping[int, UnitOutcome]) -> None:
        layout = self._layout
        if layout is None:
            outcome = outcomes.get(0)
            self.out.write(outcome.text if outcome is not None else "")
            return
        replaced: dict[tuple[int, int], str] = {}
        for uid, (number, column) in enumerate(self._slots):
            outcome = outcomes.get(uid)
            if outcome is not None and outcome.changed:
                replaced[(number, column)] = outcome.text
        for number, line in enumerate(self._lines):
            self.out.write(_rewrite(line, layout, number, replaced))
            self.out.write(self._endings[number])

def _rewrite(
    line: str,
    layout: Layout,
    number: int,
    replaced: Mapping[tuple[int, int], str],
) -> str:
    """One output line: untouched columns byte for byte, masks padded in place.

    A redacted field is padded to reach **the next field's start**, not to its
    own width. Those are different numbers — a data field is only as wide as
    its widest value and the gutter after it is spare room — and using the
    wider one is what keeps the table aligned: `<BANK_ACCOUNT_NUMBER>` is 21
    characters and will not fit a 9-column account field, but it fits the 22
    columns before the balance starts, so the balance stays where it was. A
    mask too long even for that makes the row wider, which is unavoidable and
    better than truncating a mask into something that no longer says what was
    removed.

    A field nothing was found in is copied with its own spaces, and the line's
    own trailing whitespace is put back as it arrived rather than becoming
    whatever padding the last field happened to need.
    """
    parts: list[str] = []
    cursor = 0
    count = len(layout.fields)
    for column, (start, end) in enumerate(layout.fields):
        text = replaced.get((number, column))
        if text is None:
            continue
        parts.append(line[cursor:start])
        if column + 1 < count:
            stop = layout.fields[column + 1][0]
            parts.append(text.ljust(stop - start))
            cursor = stop
        else:
            parts.append(text)
            cursor = end
    if not parts:
        return line
    parts.append(line[cursor:])
    tail = line[len(line.rstrip(" ")) :]
    return "".join(parts).rstrip(" ") + tail


def _split(text: str) -> tuple[list[str], list[str]]:
    """Lines and the ending each one arrived with, so both can be put back."""
    lines: list[str] = []
    endings: list[str] = []
    cursor = 0
    for match in _EOL.finditer(text):
        lines.append(text[cursor : match.start()])
        endings.append(match.group())
        cursor = match.end()
    if cursor < len(text):
        lines.append(text[cursor:])
        endings.append("")
    return lines, endings
