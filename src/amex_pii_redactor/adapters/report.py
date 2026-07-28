"""The findings report — the second output of the single traversal.

The report answers "what was found, and where", which is exactly the question
an auditor asks and exactly the question that, answered carelessly, produces a
worse asset than the input. A report listing every SSN in the file in the
clear is more dangerous than the file itself: it is small, it is quotable, it
gets attached to tickets, and nothing about it looks sensitive.

So the default is a salted SHA-256 of the matched value. That still supports
every use the plaintext supports at audit time — counting distinct values,
correlating the same value across columns, proving two runs agree — without
carrying the secret. The salt is fresh per report and is *not* recorded,
because an SSN has only 10^9 possible values and a published salt makes the
digest a formality.

The digest itself is :func:`crypto.digest`, shared with ``MaskMode.HASH``
rather than reimplemented. Two hashing schemes in one package is the failure
where a report digest and a mask digest of the same SSN disagree and an auditor
cannot join them. What differs between the two callers is the *salt policy*,
not the algorithm: a report's salt is fresh per run and thrown away, because
nobody needs to reproduce it, while a mask's salt is required and stable,
because a redacted document that renders differently on every run is not a
redacted document.
"""
from __future__ import annotations

import json
import secrets
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..crypto import DIGEST_PREFIX, digest
from ..result import DetectionSource, Finding
from .options import ReportOptions

__all__ = [
    "DIGEST_PREFIX",
    "FindingsReport",
    "ReportBuilder",
    "ReportFinding",
    "UnitRecord",
    "merge_counts",
]


@dataclass(frozen=True, slots=True)
class ReportFinding:
    """One finding as the report records it."""

    sde_id: str
    mask: str
    start: int
    end: int
    score: float
    source: DetectionSource
    value: str
    """Salted digest by default; the matched text only under
    ``include_plaintext_values``."""

    def to_dict(self) -> dict[str, object]:
        return {
            "sde_id": self.sde_id,
            "mask": self.mask,
            "start": self.start,
            "end": self.end,
            "score": round(self.score, 4),
            "source": self.source.value,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class UnitRecord:
    """Every finding at one address."""

    uid: int
    address: str
    column: str
    findings: tuple[ReportFinding, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "uid": self.uid,
            "address": self.address,
            "column": self.column,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True, slots=True)
class FindingsReport:
    """What one file redaction found."""

    source: str
    format: str
    fidelity: str
    encoding: str
    budget: str
    """``CoreBudget.describe()`` — the run's parallelism, so a report can be
    reproduced from itself."""
    units_scanned: int
    units_with_findings: int
    findings_total: int
    by_sde: Mapping[str, int]
    by_column: Mapping[str, int]
    records: tuple[UnitRecord, ...]
    records_truncated: bool
    contains_plaintext: bool
    """True only when the caller opted in. A consumer can gate on this rather
    than on knowing which options produced the file."""

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "format": self.format,
            "fidelity": self.fidelity,
            "encoding": self.encoding,
            "budget": self.budget,
            "units_scanned": self.units_scanned,
            "units_with_findings": self.units_with_findings,
            "findings_total": self.findings_total,
            "by_sde": dict(self.by_sde),
            "by_column": dict(self.by_column),
            "records_truncated": self.records_truncated,
            "contains_plaintext": self.contains_plaintext,
            "records": [r.to_dict() for r in self.records],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def summary(self) -> str:
        """One-screen human summary — no values, digested or otherwise."""
        lines = [
            f"{self.source} [{self.format}, {self.fidelity}, {self.encoding}]",
            f"  {self.budget}",
            (
                f"  {self.findings_total} findings in "
                f"{self.units_with_findings} of {self.units_scanned} units"
            ),
        ]
        lines += [f"    {sde}: {n}" for sde, n in sorted(self.by_sde.items())]
        return "\n".join(lines)


class ReportBuilder:
    """Accumulates report state across batches without holding the document.

    Aggregates are O(distinct SDEs x distinct columns); per-unit records are
    kept only for units that actually found something, and capped, so the
    report cannot be the thing that breaks the streaming memory bound.
    """

    def __init__(self, options: ReportOptions) -> None:
        self._options = options
        self._salt = options.salt if options.salt is not None else secrets.token_bytes(16)
        self._by_sde: Counter[str] = Counter()
        self._by_column: Counter[str] = Counter()
        self._records: list[UnitRecord] = []
        self._truncated = False
        self.units_scanned = 0
        self.units_with_findings = 0
        self.findings_total = 0

    def add(
        self, uid: int, address: str, column: str, findings: Sequence[Finding]
    ) -> None:
        self.units_scanned += 1
        if not findings:
            return
        self.units_with_findings += 1
        self.findings_total += len(findings)
        for f in findings:
            self._by_sde[f.sde_id] += 1
            self._by_column[column] += 1
        if not self._options.include_units:
            return
        cap = self._options.max_units
        if cap is not None and len(self._records) >= cap:
            self._truncated = True
            return
        self._records.append(
            UnitRecord(
                uid=uid,
                address=address,
                column=column,
                findings=tuple(self._record(f) for f in findings),
            )
        )

    def skip(self, count: int = 1) -> None:
        """Count units that were traversed but produced no findings."""
        self.units_scanned += count

    def build(
        self,
        *,
        source: str,
        fmt: str,
        fidelity: str,
        encoding: str,
        budget: str,
    ) -> FindingsReport:
        return FindingsReport(
            source=source,
            format=fmt,
            fidelity=fidelity,
            encoding=encoding,
            budget=budget,
            units_scanned=self.units_scanned,
            units_with_findings=self.units_with_findings,
            findings_total=self.findings_total,
            by_sde=dict(self._by_sde),
            by_column=dict(self._by_column),
            records=tuple(self._records),
            records_truncated=self._truncated,
            contains_plaintext=self._options.include_plaintext_values,
        )

    def _record(self, f: Finding) -> ReportFinding:
        if self._options.include_plaintext_values:
            value = f.matched_text
        else:
            value = digest(self._salt, f.matched_text)
        return ReportFinding(
            sde_id=f.sde_id,
            mask=f.mask,
            start=f.start,
            end=f.end,
            score=f.score,
            source=f.source,
            value=value,
        )


def merge_counts(counters: Iterable[Mapping[str, int]]) -> dict[str, int]:
    """Sum several count maps (used when a caller aggregates many files)."""
    total: Counter[str] = Counter()
    for c in counters:
        total.update(c)
    return dict(total)
