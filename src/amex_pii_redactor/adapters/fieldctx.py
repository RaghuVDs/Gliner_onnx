"""Field name -> the context blob a value's :class:`AmbientContext` carries.

Deliberately thin. The context matcher already covers every separator style
and camelCase (`docs/recognizers.md`, "How context words are matched"), so
`accountNumber` reaches the term `account number` without this layer splitting
anything. Splitting here would mean two places invent word boundaries and only
one of them is tested.

What is left is the part the matcher cannot do: deciding *which* names apply.
A JSON leaf inherits meaning from its ancestors — `routingNumber` alone is
clear, but `bank.account.number` only means something as a phrase — while an
array index means nothing at all.
"""
from __future__ import annotations

import re

#: Ancestors kept, nearest first. Four is enough for `a.b.c.leaf`; beyond that
#: the names are structural (`data`, `items`, `payload`) and only add noise for
#: the matcher to scan on every candidate.
MAX_PARTS = 4

#: Blob length cap. A blob is re-scanned per candidate span, so an adapter
#: handing over a 4 KB XPath would make context matching the dominant cost.
MAX_CHARS = 160

#: An array subscript or a bare index segment: `items[3]`, `3`.
_INDEX = re.compile(r"\[\d+\]$|^\d+$")


def blob(*parts: str) -> str:
    """The context blob for a value addressed by ``parts`` (outermost first).

    Returns ``""`` when nothing meaningful is left, which the driver reads as
    "this unit contributes no ambient region" — an empty blob would otherwise
    cost a bounds entry and a match attempt for no possible benefit.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for raw in reversed(parts):  # nearest name first: the leaf matters most
        name = _INDEX.sub("", (raw or "").strip())
        if not name or name in seen:
            continue
        seen.add(name)
        kept.append(name)
        if len(kept) >= MAX_PARTS:
            break
    out = " ".join(kept)
    return out[:MAX_CHARS] if len(out) > MAX_CHARS else out


def path(*parts: str) -> str:
    """A stable, aggregatable label for a value's location.

    Array indices collapse to ``[]`` so that 10,000 rows of
    ``customers[i].ssn`` report as one column and not as 10,000.
    """
    segments: list[str] = []
    for raw in parts:
        name = (raw or "").strip()
        if not name:
            continue
        if _INDEX.match(name):
            # A bare index is a subscript of the segment before it, not a
            # segment of its own: `customers[].ssn`, not `customers.[].ssn`.
            if segments and not segments[-1].endswith("[]"):
                segments[-1] += "[]"
            continue
        segments.append(re.sub(r"\[\d+\]", "[]", name))
    return ".".join(segments)
