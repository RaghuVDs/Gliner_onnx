"""Per-SDE precision/recall/F1 measurement over the labeled corpora.

Matching modes:
- exact:   predicted (sde_id, start, end) == gold
- overlap: same sde_id and span IoU-style overlap >= 0.5

Three things here exist to stop a number from hiding a regression:

- **Wilson score intervals.** A point estimate off 19 gold spans and one off
  500 print the same three decimals; the interval is what separates "recall
  moved" from "the sample is small". Reported on precision and recall, never on
  F1 — F1 is a ratio of two correlated estimates and has no binomial interval.
- **A zero-gold roll call.** An SDE with no gold entity anywhere scores 1.000
  by vacuum. That is the failure this harness was rebuilt to make visible, so
  coverage is computed over *every* corpus file on disk, not just the ones this
  invocation scored.
- **`--json`**, so CI diffs runs instead of eyeballing them. The payload carries
  no timestamp deliberately: two identical runs must produce identical bytes.

Usage:
    python tests/benchmarks/f1_harness.py                    # pattern path
    python tests/benchmarks/f1_harness.py --ml               # + model corpora
    python tests/benchmarks/f1_harness.py --ml --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

Span = tuple[str, int, int]

#: 95% two-sided normal quantile — the interval width everything below reports.
Z95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class CorpusSpec:
    """One corpus and how it is scored.

    ``needs_model`` splits the fast pattern-path gates from the ML ones: the
    multi-window corpus is ~160 KB of text and is minutes of inference, so it
    may never land in the default suite.
    """

    name: str
    modes: tuple[str, ...] = ("exact",)
    needs_model: bool = False
    note: str = ""


PATTERN_CORPORA: tuple[CorpusSpec, ...] = (
    CorpusSpec("corpus_structured.jsonl", note="frozen regression lock"),
    CorpusSpec("corpus_messy.jsonl", note="frozen regression lock"),
    CorpusSpec("corpus_ocr.jsonl", note="frozen regression lock (edges protected)"),
    CorpusSpec("corpus_coverage.jsonl", modes=("exact", "overlap"),
               note="all 26 pattern-detectable SDEs"),
    CorpusSpec("corpus_tabular.jsonl", modes=("exact", "overlap"),
               note="CSV / JSON / fixed-width field spellings"),
    CorpusSpec("corpus_negatives.jsonl", note="correct output is unchanged text"),
    CorpusSpec("corpus_checksum_fail.jsonl", modes=("exact", "overlap"),
               note="instruments that fail their own checksum"),
    CorpusSpec("corpus_ocr_hard.jsonl", modes=("exact", "overlap"),
               note="OCR corruption with no edge protection"),
)

ML_CORPORA: tuple[CorpusSpec, ...] = (
    CorpusSpec("corpus_ml.jsonl", modes=("overlap",), needs_model=True,
               note="frozen regression lock"),
    CorpusSpec("corpus_ml_coverage.jsonl", modes=("overlap",), needs_model=True,
               note="the ten ML-only SDEs"),
    CorpusSpec("corpus_multiwindow.jsonl", modes=("overlap",), needs_model=True,
               note="2000+ word documents, entities on window seams"),
)


@dataclass
class Tally:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def gold(self) -> int:
        return self.tp + self.fn

    @property
    def predicted(self) -> int:
        return self.tp + self.fp

    def precision_ci(self) -> tuple[float, float]:
        return wilson(self.tp, self.predicted)

    def recall_ci(self) -> tuple[float, float]:
        return wilson(self.tp, self.gold)


def wilson(successes: int, trials: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Chosen over the normal approximation because these tallies routinely sit at
    the boundary: 19/19 has a normal interval of [1.0, 1.0], which would claim
    certainty from nineteen samples. ``trials == 0`` returns the uninformative
    [0, 1] rather than dividing by zero — an SDE with no gold entities has no
    measured recall, and the report must say so instead of implying 1.000.
    """
    if trials <= 0:
        return (0.0, 1.0)
    n = float(trials)
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4 * n * n))
    lo, hi = centre - half, centre + half
    # The saturated endpoints are exactly 0 and 1 analytically; floating point
    # lands a few ulps off and prints an interval that does not contain its own
    # point estimate. Pin them rather than let the report look wrong.
    return (0.0 if successes == 0 else max(0.0, lo),
            1.0 if successes == trials else min(1.0, hi))


def load(name: str) -> list[dict]:
    path = FIXTURES / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def overlap_ok(a: tuple[int, int], b: tuple[int, int]) -> bool:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return union > 0 and inter / union >= 0.5


def predict_docs(redactor, docs: Sequence[dict]) -> list[list[Span]]:
    """One analyze pass per document, reusable across matching modes.

    Scoring exact and overlap from the same predictions is not just faster: it
    guarantees the two rows of the report describe the same run.
    """
    return [[(f.sde_id, f.start, f.end) for f in redactor.analyze(d["text"])] for d in docs]


def match_predictions(
    gold: Sequence[Span], pred: Sequence[Span], mode: str = "exact"
) -> dict[int, int]:
    """Greedy gold-index -> prediction-index pairing for one document.

    Extracted from :func:`score_predictions` so a caller that needs to know
    *which* predictions were true positives — the label sweep reports the
    minimum true-positive score, and a score belongs to a finding, not to a
    tally — reads the same pairing the F1 numbers come from. Duplicating this
    loop is how a sweep ends up reporting a margin for a span the harness
    counted as a false positive.

    Each prediction is consumed at most once, so two identical gold spans and
    one prediction yield one true positive and one false negative.
    """
    taken: set[int] = set()
    matches: dict[int, int] = {}
    for gi, (gs, g0, g1) in enumerate(gold):
        for pi, (ps, p0, p1) in enumerate(pred):
            if pi in taken or ps != gs:
                continue
            hit = (p0, p1) == (g0, g1) if mode == "exact" else overlap_ok((p0, p1), (g0, g1))
            if hit:
                taken.add(pi)
                matches[gi] = pi
                break
    return matches


def score_predictions(
    docs: Sequence[dict], preds: Sequence[Sequence[Span]], mode: str = "exact"
) -> dict[str, Tally]:
    tallies: dict[str, Tally] = defaultdict(Tally)
    for doc, pred in zip(docs, preds):
        gold = [(e["sde_id"], e["start"], e["end"]) for e in doc["entities"]]
        matches = match_predictions(gold, pred, mode)
        matched_pred = set(matches.values())
        for gi, (gs, *_) in enumerate(gold):
            if gi in matches:
                tallies[gs].tp += 1
            else:
                tallies[gs].fn += 1
        for pi, (ps, *_) in enumerate(pred):
            if pi not in matched_pred:
                tallies[ps].fp += 1
    return dict(tallies)


def score_docs(redactor, docs, mode: str = "exact") -> dict[str, Tally]:
    """Predict and score in one call — the shape the CI gates use."""
    return score_predictions(docs, predict_docs(redactor, docs), mode)


def aggregate(tallies: dict[str, Tally]) -> Tally:
    total = Tally()
    for t in tallies.values():
        total.tp += t.tp
        total.fp += t.fp
        total.fn += t.fn
    return total


# ------------------------------------------------------------- coverage

def gold_counts(corpora: Sequence[str] | None = None) -> dict[str, int]:
    """Gold entity count per SDE across every corpus file on disk.

    Deliberately not restricted to the corpora a given invocation scores: the
    question "does this SDE have gold data anywhere" must have the same answer
    whether or not the model was available.
    """
    names = corpora if corpora is not None else sorted(
        p.name for p in FIXTURES.glob("corpus_*.jsonl")
    )
    counts: dict[str, int] = defaultdict(int)
    for name in names:
        for doc in load(name):
            for ent in doc["entities"]:
                counts[ent["sde_id"]] += 1
    return dict(counts)


def uncovered_sdes(counts: dict[str, int] | None = None) -> list[str]:
    """Detectable SDEs with no gold entity anywhere — the silent failure mode."""
    from amex_pii_redactor.catalog import detectable_sdes

    counts = gold_counts() if counts is None else counts
    return [s.sde_id for s in detectable_sdes() if counts.get(s.sde_id, 0) == 0]


# ------------------------------------------------------------- reporting

_HEADER = (
    f"{'SDE':<10}{'P':>7} {'P 95% CI':>15}{'R':>8} {'R 95% CI':>15}"
    f"{'F1':>8}{'tp':>6}{'fp':>6}{'fn':>6}{'gold':>6}"
)


def _row(label: str, t: Tally) -> str:
    plo, phi = t.precision_ci()
    rlo, rhi = t.recall_ci()
    return (
        f"{label:<10}{t.precision:>7.3f} {f'[{plo:.2f},{phi:.2f}]':>15}"
        f"{t.recall:>8.3f} {f'[{rlo:.2f},{rhi:.2f}]':>15}"
        f"{t.f1:>8.3f}{t.tp:>6}{t.fp:>6}{t.fn:>6}{t.gold:>6}"
    )


def print_report(title: str, tallies: dict[str, Tally], note: str = "") -> None:
    print(f"\n== {title} =={('  # ' + note) if note else ''}")
    print(_HEADER)
    for sde in sorted(tallies):
        print(_row(sde, tallies[sde]))
    print(_row("TOTAL", aggregate(tallies)))


def print_coverage(counts: dict[str, int]) -> None:
    from amex_pii_redactor.catalog import detectable_sdes

    detectable = [s.sde_id for s in detectable_sdes()]
    missing = [s for s in detectable if counts.get(s, 0) == 0]
    print(
        f"\n== gold coverage ==\n"
        f"{len(detectable) - len(missing)}/{len(detectable)} detectable SDEs "
        f"have gold entities somewhere in tests/fixtures/"
    )
    if missing:
        print(f"!! ZERO GOLD ENTITIES ({len(missing)}): {' '.join(missing)}")
    thin = sorted(
        (counts.get(s, 0), s) for s in detectable if 0 < counts.get(s, 0) < 20
    )
    if thin:
        print("   thin (<20 gold, intervals will be wide): "
              + " ".join(f"{s}={n}" for n, s in thin))


def _tally_json(t: Tally) -> dict:
    plo, phi = t.precision_ci()
    rlo, rhi = t.recall_ci()
    return {
        "tp": t.tp, "fp": t.fp, "fn": t.fn, "gold": t.gold, "predicted": t.predicted,
        "precision": round(t.precision, 6), "recall": round(t.recall, 6),
        "f1": round(t.f1, 6),
        "precision_ci95": [round(plo, 6), round(phi, 6)],
        "recall_ci95": [round(rlo, 6), round(rhi, 6)],
    }


def run_corpora(redactor, specs: Sequence[CorpusSpec]) -> list[dict]:
    """Score each corpus in every mode it declares; print and collect."""
    results: list[dict] = []
    for spec in specs:
        docs = load(spec.name)
        preds = predict_docs(redactor, docs)
        for mode in spec.modes:
            tallies = score_predictions(docs, preds, mode)
            print_report(f"{spec.name} / {mode}", tallies, spec.note)
            results.append({
                "corpus": spec.name,
                "mode": mode,
                "docs": len(docs),
                "note": spec.note,
                "total": _tally_json(aggregate(tallies)),
                "per_sde": {sde: _tally_json(t) for sde, t in sorted(tallies.items())},
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml", action="store_true",
                        help="also score the model corpora (loads the ONNX model)")
    parser.add_argument("--cores", type=int, default=8,
                        help="RedactorConfig.cores for the ML run (default 8; the "
                             "multi-window corpus is ~4x slower at the default 2)")
    parser.add_argument("--json", metavar="PATH",
                        help="write the full report as JSON for CI to diff")
    args = parser.parse_args()

    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor

    runs: list[dict] = []
    with Redactor(RedactorConfig.pattern_only()) as r:
        runs += run_corpora(r, PATTERN_CORPORA)

    if args.ml:
        with Redactor(RedactorConfig(cores=args.cores)) as r:
            runs += run_corpora(r, ML_CORPORA)

    counts = gold_counts()
    print_coverage(counts)

    if args.json:
        from amex_pii_redactor.catalog import detectable_sdes

        detectable = [s.sde_id for s in detectable_sdes()]
        missing = [s for s in detectable if counts.get(s, 0) == 0]
        payload = {
            "coverage": {
                "detectable": len(detectable),
                "with_gold": len(detectable) - len(missing),
                "zero_gold": missing,
                "gold_counts": {s: counts.get(s, 0) for s in detectable},
            },
            "runs": runs,
        }
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
