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

The same identity also survives being *restated* — see :func:`restated`, which
is the one pass here that reads a rewritten view rather than the original text.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from .catalog.registry import SDE_REGISTRY
from .normalize import NormalizedText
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

#: A maximal run of letters. The only shape a spelled-out run can produce, so
#: it is the only decomposition :func:`restated` needs — see there for why the
#: parts of a value are searched for at all, and why only in a rewritten view.
_LETTER_RUN = re.compile(r"[^\W\d_]+")

#: A value made of *words* — letters, joined by the separators that sit between
#: the parts of a name. `Eleanor Vance`, `O'Rourke`, `Smith-Jones`, `mrs.vance`.
#:
#: Only such a value may be searched for one word at a time, and the distinction
#: is the difference between a name and a syntax. Every word of a person's name
#: identifies them on its own — that is what a surname is. The words of a
#: structured value do not: `eleanor.vance@example.com` contains `example`, and
#: without this guard a caller spelling out `E-X-A-M-P-L-E` had it masked as an
#: email address. Measured, on the 740 documents of ``test_spelled_restatement``
#: that pair a confirmed finding with a spelled-out acronym or ordinary word:
#: that was the **only** false positive the pass produced, and removing it is
#: the whole reason this pattern exists.
#:
#: `@`, a digit or a slash is the mark of a syntax, so the rule is read off the
#: value's own shape and needs no list of which SDEs are names.
_WORDS_ONLY = re.compile(r"[^\W\d_]+(?:[ \-'’.][^\W\d_]+)*\Z")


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


def restated(
    view: NormalizedText,
    findings: Sequence[Finding],
    *,
    ambient: AmbientContext = NO_AMBIENT,
    min_length: int = MIN_PROPAGATION_LENGTH,
) -> list[Finding]:
    """Every restatement, in ``view``, of a value already identified.

    Masking a name and printing its spelling in the next clause protects
    nothing::

        it's <PERSON_NAME>. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E.

    The dictation view already rejoins that run to ``ELEANOR``; only the email,
    payment-card and bank-routing recognizers read it, and all three are
    validator-gated on purpose. A finding located in a rewritten view has to map
    back through an offset map, and that map is this library's leak surface, so
    nothing may read a rewritten view without something that can reject a wrong
    candidate. (:mod:`~.ml.spelled` shows the model a rejoined run too, and
    satisfies the rule by not reading a view at all: it rewrites the *words*
    handed to GLiNER and moves no offset. Where it claims a run first, this pass
    finds the span already covered and leaves it alone — the same span and SDE,
    recorded as a detection rather than a propagation.)

    **This pass is gated, and its gate is stronger than a checksum: the value
    must already have been found somewhere else in this document.** It
    identifies nothing, it cannot fire on a document with no findings, and it
    cannot invent a value. The acronym read aloud is the obvious hazard, and it
    is refused twice: ``F-B-I``, ``U-S-A``, ``A-T-M``, ``C-O-D`` and ``P-I-N``
    are all shorter than :data:`MIN_PROPAGATION_LENGTH` once rejoined, and the
    longer ones — ``N-A-S-A``, ``S-C-U-B-A``, ``U-N-E-S-C-O`` — clear that bar
    and are stopped by the gate instead, being nothing any recognizer found.
    Measured over 740 documents that pair a real finding with a spelled-out
    acronym or ordinary word, in ``test_spelled_restatement.py``. Extending
    *propagation* rather than *detection* is what buys that: there is no new
    false-positive surface, only new occurrences of a value the document has
    already been told about.

    Two things are looser here than in :func:`propagate`, and both are paid for
    by the same gate:

    * **Case is ignored.** People spell in capitals (``E-L-E-A-N-O-R``) whatever
      case they wrote in, and ``Eleanor`` must still match.
    * **Each word of a value counts, not only the whole of it.** A spelled run
      is one word by construction, and ``E-L-E-A-N-O-R`` is half of the
      confirmed ``Eleanor Vance`` and appears nowhere on its own. Only for a
      value that is *made* of words, though — see :data:`_WORDS_ONLY`, which is
      what stops the ``example`` in an address being one of them.

    Neither reaches plain text: a candidate is kept only where the view is
    **not** a character-for-character copy of the original — see
    :func:`_is_rewritten`. Everything the standard view already says is
    :func:`propagate`'s to claim, under its own stricter rules, and this pass
    never second-guesses it.

    Offsets come back through ``view.to_original``, and ``matched_text`` is
    sliced from the original rather than from the view, so a caller always sees
    ``original[f.start:f.end] == f.matched_text`` and a redaction covers the
    whole spelled run including its separators.
    """
    text = view.original
    if not text or not findings:
        return []
    best = _confirmed_values(findings, min_length)
    if not best:
        return []

    covered = bytearray(len(text))
    for f in findings:
        covered[f.start:f.end] = b"\x01" * (f.end - f.start)

    order = sorted(best, key=len, reverse=True)
    pattern = re.compile(
        "|".join(
            _boundary_before(v) + re.escape(v) + _boundary_after(v) for v in order
        ),
        re.IGNORECASE,
    )

    out: list[Finding] = []
    for match in pattern.finditer(view.text):
        vs, ve = match.span()
        if not _is_rewritten(view, vs, ve):
            # Plain text. `propagate` has already seen it under rules this pass
            # deliberately does not apply to it.
            continue
        start, end = view.to_original(vs, ve)
        if any(covered[start:end]):
            continue
        source = best.get(match.group(0).lower())
        if source is None:  # a fold `str.lower` does not undo; refuse it
            continue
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
                matched_text=text[start:end],
            )
        )
    return out


def _confirmed_values(
    findings: Sequence[Finding], min_length: int
) -> dict[str, Finding]:
    """Lowercased value -> best finding, for each value **and each of its words**.

    A word inherits its finding's SDE, mask and score, because it is the same
    entity named by a part of its name — and only a value that is entirely
    words has any (:data:`_WORDS_ONLY`). The distinctiveness and
    identity-bearing guards apply to every key, so a two-letter initial or a
    card expiry is no more searchable as a part than it was as a whole.

    **The shortest confirming value wins the label**, and score only breaks
    ties. `Eleanor` is a word of the person name `Eleanor Vance` and of the
    address `eleanor dot vance at example dot com`, and the address scores
    higher — but the name is what the caller spelled out, and labelling
    `E-L-E-A-N-O-R` an email address is a wrong answer in the audit trail even
    though the same characters get masked either way. Preferring the shortest
    source says "the evidence this word is most of", which is the same rule
    stated structurally: a word that *is* the whole value beats a word that is
    a fragment of a longer one, with no special case for the boundary.
    """
    best: dict[str, tuple[int, float, Finding]] = {}
    for f in findings:
        if not _identity_bearing(f.sde_id):
            continue
        rank = (-len(f.matched_text), f.score)
        words = (
            _LETTER_RUN.findall(f.matched_text)
            if _WORDS_ONLY.match(f.matched_text)
            else ()
        )
        for value in (f.matched_text, *words):
            if not is_distinctive(value, min_length=min_length):
                continue
            key = value.lower()
            current = best.get(key)
            if current is None or rank > current[:2]:
                best[key] = (*rank, f)
    return {key: entry[2] for key, entry in best.items()}


def _is_rewritten(view: NormalizedText, start: int, end: int) -> bool:
    """Whether ``view`` rewrote anything inside the normalized span.

    False exactly when the span is a character-for-character copy of its
    original: every character came from one original character, and consecutive
    characters came from consecutive originals. Anything else — a separator
    dropped from a spelled run, a dictated pause folded to one space, a
    confusable or a ligature rewritten by the standard view — is text the
    original does not literally contain, which is the whole of what this pass
    is allowed to claim.

    Stated over the offset map rather than over lengths, because a span can
    contain a deletion and an expansion at once and net out to the original
    length while being neither the original nor a copy of it.
    """
    starts = view.to_orig_start[start:end]
    ends = view.to_orig_end[start:end]
    if not np.all(ends - starts == 1):
        return True
    return bool(np.any(starts[1:] != ends[:-1]))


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
