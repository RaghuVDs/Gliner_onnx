"""Per-SDE precision/recall/F1 measurement over the labeled corpora.

Matching modes:
- exact:   predicted (sde_id, start, end) == gold
- overlap: same sde_id and span IoU-style overlap >= 0.5

Usage: ~/.venvs/gliner_onnx/bin/python tests/benchmarks/f1_harness.py [--ml]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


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


def load(name: str) -> list[dict]:
    path = FIXTURES / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def overlap_ok(a: tuple[int, int], b: tuple[int, int]) -> bool:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return union > 0 and inter / union >= 0.5


def score_docs(redactor, docs, mode: str = "exact") -> dict[str, Tally]:
    tallies: dict[str, Tally] = defaultdict(Tally)
    for doc in docs:
        gold = [(e["sde_id"], e["start"], e["end"]) for e in doc["entities"]]
        pred = [(f.sde_id, f.start, f.end) for f in redactor.analyze(doc["text"])]
        matched_gold: set[int] = set()
        matched_pred: set[int] = set()
        for gi, (gs, g0, g1) in enumerate(gold):
            for pi, (ps, p0, p1) in enumerate(pred):
                if pi in matched_pred or ps != gs:
                    continue
                hit = (p0, p1) == (g0, g1) if mode == "exact" else overlap_ok((p0, p1), (g0, g1))
                if hit:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    tallies[gs].tp += 1
                    break
        for gi, (gs, *_) in enumerate(gold):
            if gi not in matched_gold:
                tallies[gs].fn += 1
        for pi, (ps, *_) in enumerate(pred):
            if pi not in matched_pred:
                tallies[ps].fp += 1
    return dict(tallies)


def aggregate(tallies: dict[str, Tally]) -> Tally:
    total = Tally()
    for t in tallies.values():
        total.tp += t.tp
        total.fp += t.fp
        total.fn += t.fn
    return total


def print_report(title: str, tallies: dict[str, Tally]) -> None:
    print(f"\n== {title} ==")
    print(f"{'SDE':<10} {'P':>7} {'R':>7} {'F1':>7} {'tp':>5} {'fp':>5} {'fn':>5}")
    for sde in sorted(tallies):
        t = tallies[sde]
        print(f"{sde:<10} {t.precision:>7.3f} {t.recall:>7.3f} {t.f1:>7.3f} "
              f"{t.tp:>5} {t.fp:>5} {t.fn:>5}")
    total = aggregate(tallies)
    print(f"{'TOTAL':<10} {total.precision:>7.3f} {total.recall:>7.3f} {total.f1:>7.3f} "
          f"{total.tp:>5} {total.fp:>5} {total.fn:>5}")


def main() -> None:
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor

    run_ml = "--ml" in sys.argv

    with Redactor(RedactorConfig(enable_ml=False)) as r:
        for corpus in ("corpus_structured.jsonl", "corpus_messy.jsonl", "corpus_ocr.jsonl"):
            docs = load(corpus)
            print_report(f"{corpus} / exact", score_docs(r, docs, "exact"))

    if run_ml:
        with Redactor(RedactorConfig()) as r:
            docs = load("corpus_ml.jsonl")
            print_report("corpus_ml.jsonl / overlap>=0.5", score_docs(r, docs, "overlap"))


if __name__ == "__main__":
    main()
