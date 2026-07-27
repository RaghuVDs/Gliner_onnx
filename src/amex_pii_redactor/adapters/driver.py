"""The generic drive-an-adapter loop: pack, scan once, split, hand back.

## Why the batch is packed into one string

`Redactor.redact` costs ~30 us of fixed Python overhead per call — view
construction, recognizer dispatch, resolution, result assembly — before any
matching happens. At one call per cell a 1M-cell spreadsheet spends half a
minute on overhead alone, and that is the floor, not the total. So the driver
concatenates a whole batch into a single string and scans it once.

`scripts/bench_pack.py 4000 5` (20,000 cells, one `routing_number` column):

    per-cell redact()   0.594 s   (29.7 us/cell)   findings:    0
    packed batch        0.201 s   (10.0 us/cell)   findings: 4000

The second column is the more important one. Per-cell scanning does not just
cost 3x more, it finds *nothing*: a lone cell has no column header anywhere
near it, so every context-required recognizer stays silent. Packing is what
lets ambient context attach the header to all 4,000 values at once.

Three rules keep the concatenation from changing an answer:

* **Findings are clipped to unit boundaries, never dropped.** A span the
  engine reports across two units is trimmed to each, following the same rule
  overlap resolution uses: trimming can only over-redact, dropping can only
  leak.
* **A record's values never lend context forward across its boundary.**
  `GROUP_SEP` is longer than the widest forward context window, so the row
  below cannot be labelled by the row above's contents.
* **Backward context is the same wherever the batch boundary falls.** It may
  reach into the preceding record — exactly as it would if the same bytes were
  scanned as plain text — so each batch is prefixed with `CONTEXT_CARRY`
  characters of the previous one. `batch_chars` is therefore a pure memory
  knob; `test_batch_size_does_not_change_the_output` asserts byte-identical
  output across batch sizes.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..masking import MaskPolicy, build_redacted
from ..recognizers.base import NO_AMBIENT, AmbientContext
from ..result import Finding
from .base import Fidelity, TextUnit, UnitBatch, UnitOutcome
from .report import FindingsReport, ReportBuilder

if TYPE_CHECKING:
    from ..engine import Redactor
    from .base import Adapter, Source
    from .options import RedactOptions

#: Between units of the same record. One newline: no separator-tolerant digit
#: pattern can bridge it (`\n` is not in `charset.SEPARATOR_CHARS`), and the
#: cells of a row still read as one record, which is what they are.
UNIT_SEP = "\n"

#: Between records. Longer than the widest *forward* context window any
#: recognizer declares (24), so a record's values never lend context to the
#: record below. Sizing it to the widest *backward* window (56) instead would
#: isolate records completely, and costs more than it is worth: on 4,000 rows
#: x 5 cells a 64-char isolator scans 444k characters (0.27 s) against 272k
#: (0.20 s) here — 63% more text, forever, on every file.
GROUP_SEP = "\n" * 25

#: Characters of the previous batch carried into the next as read-only context.
#: This is what makes `batch_chars` a pure memory knob: backward context can
#: reach across a record boundary (as it would if the same bytes were scanned
#: as plain text), so without the carry a value's score would depend on whether
#: it happened to land at the start of a batch. Must be >= the widest backward
#: window *plus* `context.BRIDGE_REACH`, which is how much further back a
#: context word counts when only a hesitation separates it;
#: `test_carry_covers_every_backward_context_window` pins it to the recognizers.
CONTEXT_CARRY = 96


class ZeroFindingsWarning(UserWarning):
    """A non-empty document produced no findings at all.

    Usually true and unremarkable. Occasionally it means the file was parsed
    as the wrong format, or decoded into mojibake, and nothing else in the run
    would say so.
    """


@dataclass(frozen=True, slots=True)
class FileRedactionResult:
    """Outcome of :meth:`Redactor.redact_file`.

    Structurally a superset of :class:`RedactionResult` for single-unit
    formats, so plain-text callers written against the v1 API keep working.
    """

    redacted_text: str | None
    """The redacted document, when it was collected. ``None`` when output was
    streamed to a path — a 40 GB file has no business being returned — and
    always ``None`` for a binary format, which has ``redacted_bytes`` instead.
    A binary document has no `str` form, and returning a decoded approximation
    of one would look like it worked."""
    findings: tuple[Finding, ...]
    """Document-absolute findings. Empty when the format re-serializes and
    therefore has no stable document coordinates; ``document_findings`` says
    which case this is, so a caller can never mistake "cannot express" for
    "found nothing"."""
    original_length: int
    report: FindingsReport
    format: str
    fidelity: Fidelity
    encoding: str
    units_scanned: int
    findings_total: int
    document_findings: bool
    output_path: str | None = None
    redacted_bytes: bytes | None = None
    """The redacted document for a binary format, when it was collected."""
    redacted_frame: object | None = None
    """The redacted dataframe, for a dataframe source. A third attribute
    rather than a union with the two above, for the reason those two are
    separate from each other: a caller reaching for the wrong one gets
    ``None`` and knows it, where a coerced value would look like it worked.
    A frame has no `str` form worth returning — ``repr`` truncates, and a
    truncated document that reads as complete is the failure this whole file
    is arranged to avoid."""

    def __bool__(self) -> bool:
        return True


def drive(
    redactor: Redactor,
    adapter: Adapter,
    source: Source,
    options: RedactOptions,
    *,
    output_path: str | None = None,
) -> FileRedactionResult:
    """Run ``adapter`` to completion against ``redactor``."""
    builder = ReportBuilder(options.report)
    # The per-call policy beats the Redactor's. A caller who named a mask on
    # this call has said something more specific than whoever built the config,
    # and the alternative — config wins — is the failure this library keeps
    # refusing: the run completes, the report is right, and the document is
    # rendered the way somebody else chose. `None` is the whole
    # backwards-compatibility story: no per-call policy, config policy exactly
    # as before.
    policy = options.mask if options.mask is not None else redactor.config.mask_policy
    absolute: list[Finding] = []
    document_findings = True

    stream = adapter.units()
    outcomes: Sequence[UnitOutcome] | None = None
    carry = ""
    while True:
        try:
            batch = stream.send(outcomes)  # type: ignore[arg-type]
        except StopIteration:
            break
        outcomes, carry = _process(redactor, batch, policy, carry)
        for unit, outcome in zip(batch.units, outcomes):
            builder.add(unit.uid, unit.address, unit.column, outcome.findings)
            if unit.origin is None:
                document_findings = False
            elif outcome.findings:
                absolute.extend(
                    replace(f, start=f.start + unit.origin, end=f.end + unit.origin)
                    for f in outcome.findings
                )

    report = builder.build(
        source=source.origin,
        fmt=adapter.name,
        fidelity=adapter.fidelity.value,
        encoding=source.encoding,
        budget=redactor.core_budget.describe(),
    )
    if options.warn_on_zero_findings and source.size and not report.findings_total:
        warnings.warn(
            f"{source.origin}: {source.size} {source.size_unit} produced no "
            f"findings at all. "
            f"If that is unexpected, check the format ({adapter.name}) and the "
            f"encoding ({source.encoding}) — a misparse looks exactly like a "
            f"clean file.",
            ZeroFindingsWarning,
            stacklevel=3,
        )
    return FileRedactionResult(
        # The redacted document and the input's length are filled in by
        # `redact_path`: the collecting sink only publishes its buffer once it
        # has closed, which is strictly after this function returns.
        redacted_text=None,
        findings=tuple(absolute) if document_findings else (),
        original_length=source.size,
        report=report,
        format=adapter.name,
        fidelity=adapter.fidelity,
        encoding=source.encoding,
        units_scanned=report.units_scanned,
        findings_total=report.findings_total,
        document_findings=document_findings,
        output_path=output_path,
    )


def _process(
    redactor: Redactor, batch: UnitBatch, policy: MaskPolicy, carry: str
) -> tuple[tuple[UnitOutcome, ...], str]:
    """Scan one batch in a single engine call and split the answer per unit."""
    units = batch.units
    if not units:
        return (), carry
    packed, starts, ambient = pack(units, carry=carry)
    findings = redactor.analyze(packed, ambient=ambient) if packed else []
    return split(units, starts, findings, policy), packed[-CONTEXT_CARRY:]


def pack(
    units: Sequence[TextUnit], *, carry: str = ""
) -> tuple[str, list[int], AmbientContext]:
    """Concatenate a batch, returning each unit's start and the ambient map.

    ``carry`` is the tail of the previous batch, prepended so that a unit's
    backward context window is filled with the same characters wherever the
    batch boundary fell. It owns no unit, so any finding inside it is dropped
    by :func:`split` — it was already reported by the batch it came from.

    The bounds handed to :class:`AmbientContext` are sorted and non-overlapping
    by construction — units are emitted in order and never overlap in the
    packed string — which is the invariant that class validates on its own.
    """
    parts: list[str] = [carry] if carry else []
    starts: list[int] = []
    bounds: list[tuple[int, int]] = []
    texts: list[str] = []
    pos = len(carry)
    prev_group: int | None = None
    for unit in units:
        if parts:
            sep = (
                UNIT_SEP
                if prev_group is not None and unit.group >= 0 and unit.group == prev_group
                else GROUP_SEP
            )
            parts.append(sep)
            pos += len(sep)
        starts.append(pos)
        parts.append(unit.text)
        if unit.text and unit.context:
            bounds.append((pos, pos + len(unit.text)))
            texts.append(unit.context)
        pos += len(unit.text)
        prev_group = unit.group
    ambient = (
        AmbientContext(bounds=tuple(bounds), texts=tuple(texts)) if bounds else NO_AMBIENT
    )
    return "".join(parts), starts, ambient


def split(
    units: Sequence[TextUnit],
    starts: Sequence[int],
    findings: Sequence[Finding],
    policy: MaskPolicy,
) -> tuple[UnitOutcome, ...]:
    """Attribute packed-text findings back to their units and redact each.

    ``findings`` is start-sorted and pairwise disjoint (the contract
    :func:`resolution.resolve_overlaps` guarantees), and the units are in
    order, so one merge walk does it — no per-unit search over the finding
    list, which would be O(units x findings).
    """
    out: list[UnitOutcome] = []
    cursor = 0
    n = len(findings)
    for unit, start in zip(units, starts):
        end = start + len(unit.text)
        # Findings that ended before this unit began can never be revisited.
        while cursor < n and findings[cursor].end <= start:
            cursor += 1
        local: list[Finding] = []
        i = cursor
        while i < n and findings[i].start < end:
            f = findings[i]
            lo, hi = max(f.start, start), min(f.end, end)
            if hi > lo:
                # Clip rather than drop. A span the engine claimed across a
                # unit boundary is still a claim about these characters, and
                # over-redacting one cell is recoverable where a leak is not.
                local.append(
                    replace(
                        f,
                        start=lo - start,
                        end=hi - start,
                        matched_text=unit.text[lo - start : hi - start],
                    )
                )
            i += 1
        out.append(
            UnitOutcome(
                uid=unit.uid,
                text=splice(unit.text, local, policy, unit.escaper),
                findings=tuple(local),
            )
        )
    return tuple(out)


def splice(
    text: str,
    findings: Sequence[Finding],
    policy: MaskPolicy,
    escaper=None,
) -> str:
    """Redact ``text``, escaping each rendered mask for its format.

    Without an escaper this is exactly :func:`masking.build_redacted`. With
    one, the mask — and only the mask — is escaped: escaping the whole output
    would rewrite characters the adapter promised not to touch, and escaping
    nothing writes a literal ``<SSN>`` into HTML, where it is a tag.
    """
    if escaper is None:
        return build_redacted(text, findings, policy)
    if not findings:
        return text
    parts: list[str] = []
    cursor = 0
    for f in findings:
        if f.start < cursor:
            raise ValueError("findings must be non-overlapping and start-sorted")
        parts.append(text[cursor : f.start])
        parts.append(escaper(policy.render(f)))
        cursor = f.end
    parts.append(text[cursor:])
    return "".join(parts)
