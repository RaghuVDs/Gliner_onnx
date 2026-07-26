"""A value identified once is the same value everywhere in the document.

Detection is per-occurrence; identity is not. A model that reads
`Cardmember Marcus Whitfield called` and finds the name has learned something
about the string `Marcus Whitfield`, not about that sentence — and in a
2400-word transcript that name appears nineteen more times, in phrasings the
model scores lower.

Measured before this pass, on documents of that shape: **118 of 150 person-name
occurrences** were covered, but only **1 of 10 distinct names** left the
document. Per-occurrence recall of 0.787 sounds survivable; "nine of ten
people's names are still in the file" is not the same statement, and it is the
true one. A redacted document is not partly safe.

So every finding's text is looked for again across the whole document, and the
occurrences no detector claimed are claimed here. Nothing is enumerated or
listed: the values come from what the detectors found in *this* text, so a name
the library has never seen propagates exactly as well as a common one.

Three guards, because the failure mode is over-redaction of ordinary words:

* **Word boundaries.** `Vance` must not match inside `Vancouver`, and a
  propagated span must not start or end mid-word.
* **A distinctive value.** Length alone is not enough: `08/28` is a five-
  character card expiry shared by millions of cards, and propagating it would
  redact every date in the document. A value qualifies when it carries a run of
  letters or a long run of digits — the structural marks of something specific
  rather than something generic. That is read off the value itself, so it needs
  no list of which values are too common.
* **Identity-bearing SDEs only.** A name or an account number denotes the same
  entity wherever it appears. A date, an amount or a city does not — two people
  can share a birthday, and redacting every later occurrence of a date because
  one of them was a date of birth would destroy the document for no gain. Which
  SDEs qualify is read from the catalog's classification, not written out here.
* **A field name overrules identity.** When a format adapter has said that this
  cell is a `routing_number` and that one is a `qty`, it knows something about
  those two occurrences that their shared text does not. Identity is evidence
  about a *value*; ambient context is evidence about an *occurrence*, and the
  more specific evidence wins. Without this, one routing number appearing in a
  quantity column would redact the quantity column.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from .catalog.registry import SDE_REGISTRY
from .recognizers.base import NO_AMBIENT, AmbientContext
from .result import DetectionSource, Finding

#: Shortest value worth searching for again. Below this, recurrence is
#: coincidence rather than evidence: a three-character match tells you nothing
#: about the next three characters that happen to be identical.
MIN_PROPAGATION_LENGTH = 4

#: Letters enough to be a word, or digits enough to be an identifier. A CVV
#: (`341`) and an expiry (`08/28`) fail both and stay where they were found;
#: a surname, an account number or an address passes.
_DISTINCTIVE = re.compile(r"[^\W\d_]{3,}|\d(?:\D*\d){5,}")

_WORD = re.compile(r"\w")


def is_distinctive(value: str, *, min_length: int = MIN_PROPAGATION_LENGTH) -> bool:
    """Whether a repeat of ``value`` is evidence rather than coincidence.

    Structural, not enumerated: a three-letter run makes a word, six digits
    make an identifier, and anything shorter than either is the kind of string
    that recurs innocently. `08/28` is exactly as much a card expiry as it is a
    fraction, and the document cannot tell you which.
    """
    return len(value) >= min_length and _DISTINCTIVE.search(value) is not None


def _identity_bearing(sde_id: str) -> bool:
    """Whether this SDE names *the same thing* wherever it appears.

    Read from the catalog rather than listed here, so a new element inherits
    the right behaviour from how it was classified instead of from an
    enumeration somebody has to remember to update.

    An identifier or a person denotes one entity across a document. A quantity,
    a date or a place does not — those repeat innocently, and propagating them
    would redact the document rather than the data in it.
    """
    sde = SDE_REGISTRY.get(sde_id)
    if sde is None:
        return False
    return sde.identity_bearing


def propagate(
    text: str,
    findings: Sequence[Finding],
    *,
    ambient: AmbientContext = NO_AMBIENT,
    min_length: int = MIN_PROPAGATION_LENGTH,
) -> list[Finding]:
    """Every unclaimed occurrence of an already-identified value.

    Returns the new findings only; the caller merges and re-resolves. Offsets
    index ``text`` directly — this pass never touches a normalized view, so it
    adds no offset arithmetic to the leak surface.
    """
    if not text or not findings:
        return []

    # Best evidence per distinct value: the highest-scoring finding wins the
    # label, so a value seen once as a strong hit and once as a weak one
    # propagates as the strong one.
    best: dict[str, Finding] = {}
    for f in findings:
        value = f.matched_text
        if not is_distinctive(value, min_length=min_length):
            continue
        if not _identity_bearing(f.sde_id):
            continue
        current = best.get(value)
        if current is None or f.score > current.score:
            best[value] = f
    if not best:
        return []

    covered = bytearray(len(text))
    for f in findings:
        covered[f.start:f.end] = b"\x01" * (f.end - f.start)

    # One pass over the document for all values at once, longest first so that
    # a value containing another claims the larger span.
    order = sorted(best, key=len, reverse=True)
    pattern = re.compile(
        "|".join(
            _boundary_before(v) + re.escape(v) + _boundary_after(v) for v in order
        )
    )

    out: list[Finding] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        if any(covered[start:end]):
            continue
        source = best[match.group(0)]
        if ambient and _different_field(ambient, source, start, end):
            continue
        covered[start:end] = b"\x01" * (end - start)
        out.append(
            Finding(
                sde_id=source.sde_id,
                mask=source.mask,
                start=start,
                end=end,
                score=source.score,
                source=DetectionSource.PROPAGATED,
                matched_text=match.group(0),
            )
        )
    return out


def _boundary_before(value: str) -> str:
    """Refuse a match that begins mid-word, when the value begins with one."""
    return r"(?<!\w)" if _WORD.match(value[0]) else ""


def _boundary_after(value: str) -> str:
    """Refuse a match that ends mid-word, when the value ends with one."""
    return r"(?!\w)" if _WORD.match(value[-1]) else ""


def _different_field(
    ambient: AmbientContext, source: Finding, start: int, end: int
) -> bool:
    """Whether the adapter has named these two occurrences differently.

    Only a *disagreement* blocks propagation. A candidate outside every region,
    or in a region the source also sits in, is not contradicted by anything and
    is claimed as usual.
    """
    here = ambient.for_span(start, end)
    there = ambient.for_span(source.start, source.end)
    return here is not None and there is not None and here != there
