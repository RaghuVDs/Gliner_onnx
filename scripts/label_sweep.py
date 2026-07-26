"""Measure GLiNER prompt-label wordings against each other, per SDE.

The label strings in :mod:`amex_pii_redactor.ml.labels` are the model's query,
not captions. `"person name"` -> `"name"` moved the ML regression lock from F1
0.974 to 1.000 because the old wording scored the same names 3-5x lower *and*
mis-bounded the span. Nothing about that was visible by reading the labels, so
every wording has to be measured, and re-measured whenever the model or the
label set changes. This script is how.

What it does
------------
For one SDE it holds every *other* label fixed at its shipped wording and swaps
only that SDE's string, one candidate at a time. That isolation matters: the
labels share probability mass, so changing two at once tells you nothing about
either. It then scores the ML corpora and reports, per candidate:

- **per-SDE precision / recall / F1** on each corpus, overlap-matched, using the
  same matcher as ``tests/benchmarks/f1_harness.py``;
- **min TP score** -- the weakest true positive the wording produced. A wording
  that holds F1 while pushing its true positives toward the 0.30 threshold has
  spent its safety margin and will fail on text slightly unlike the corpus;
- **negatives findings** -- how many findings the model invents on documents
  whose correct output is unchanged text. The negatives gate runs pattern-only,
  so this number is otherwise unmeasured.

The trap this script exists to avoid
------------------------------------
**More labels is not more coverage.** Mapping two wordings to one SDE measured
*worse* than either alone -- the ML lock fell to 0.889 -- because a zero-shot
model divides probability across the labels it is given rather than taking the
best. ``ML_LABELS`` is keyed by label string, so a sweep that added a candidate
instead of replacing one would silently measure that losing configuration;
:func:`labels_with` replaces, and refuses to produce a two-wording map.

Usage
-----
    scripts/label_sweep.py --sde SDE_66                  # shipped + built-ins
    scripts/label_sweep.py --sde SDE_85 --candidates "login name,user id"
    scripts/label_sweep.py --all --fast                  # every SDE, small corpora
    scripts/label_sweep.py --sde SDE_46 --full           # + multiwindow (slow)
    scripts/label_sweep.py --all --fast --json out.json  # for CI to diff

``--fast`` (the default) scores ``corpus_ml``, ``corpus_ml_coverage`` and
``corpus_negatives``: ~15 KB of text, cheap enough to sweep every candidate.
``--full`` adds ``corpus_multiwindow`` (~164 KB, minutes per candidate) and is
meant for confirming a winner, not for screening.

Output format
-------------
One block per SDE. Rows are candidates, the shipped wording marked ``*``:

    == SDE_66  (shipped: 'occupation') ==
    wording                    corpus            P      R     F1   tp  fp  fn  minTP
    * occupation               ml_coverage   0.692  1.000  0.818    9   4   0  0.660
                                 (all SDEs)  0.791  0.895  0.840  102  27  12
                               negatives        23 findings total, 5 for SDE_66
      job title                ml_coverage   0.692  1.000  0.818    9   4   0  0.643
                                 (all SDEs)  0.800  0.895  0.845  102  25  12
                               negatives        21 findings total, 0 for SDE_66

``minTP`` is over ML-sourced true positives only; ``-`` means the wording
produced none. Corpora with neither gold nor predictions for the SDE are
omitted -- an SDE with no gold anywhere scores 1.000 by vacuum, and printing
that row invites reading it as a result.

**Read the ``(all SDEs)`` row before believing the one above it.** The labels
share probability mass, so rewording one moves others; that row is where a
candidate that wins its own SDE and costs two others shows up, and it is how
the ML regression lock is protected from a change that looks local. The
``negatives`` line counts findings on documents whose correct output is
unchanged text -- pure over-redaction, and unmeasured before this script.

A wording is only worth adopting when it improves across corpora. One number
moving is noise; that is the whole reason this prints every corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from benchmarks.f1_harness import (
    Tally,
    load,
    match_predictions,
    score_predictions,
)

#: Corpora scored per candidate. ``corpus_negatives`` carries no gold: it is
#: scored for the false positives it provokes, which is why it is here at all.
FAST_CORPORA = ("corpus_ml.jsonl", "corpus_ml_coverage.jsonl", "corpus_negatives.jsonl")
SLOW_CORPORA = ("corpus_multiwindow.jsonl",)

#: Candidate wordings per SDE, shortest-to-longest and specific-to-generic on
#: purpose: the one measured win so far came from making a label *shorter*, and
#: a sweep that only tried more-descriptive strings would have missed it. These
#: are starting points, not a closed set -- pass ``--candidates`` to try others.
CANDIDATES: dict[str, tuple[str, ...]] = {
    "SDE_55": ("name", "person", "person name", "full name", "personal name"),
    "SDE_80": ("street address", "address", "home address", "postal address",
               "mailing address"),
    "SDE_49": ("organization name", "organization", "company", "company name",
               "employer"),
    "SDE_25": ("health information", "medical condition", "health condition",
               "diagnosis", "medical information"),
    "SDE_13": ("biometric identifier", "biometric", "biometric data",
               "fingerprint or face scan", "physical characteristic"),
    "SDE_66": ("occupation", "job title", "profession", "job", "occupation or job title"),
    "SDE_64": ("mother's maiden name", "maiden name", "mothers maiden name",
               "family name before marriage"),
    "SDE_46": ("emergency contact", "emergency contact name", "next of kin",
               "person to notify in an emergency", "emergency contact person"),
    "SDE_77": ("social media profile", "social media handle", "social media account",
               "social media username", "handle"),
    "SDE_85": ("username", "login name", "user id", "login id", "account username"),
    "SDE_83": ("travel record locator", "record locator", "booking reference",
               "airline booking reference", "flight reservation code"),
}


# ------------------------------------------------------------- label swapping


#: Candidate meaning "give this SDE no ML label at all".
#:
#: Not a wording but a real option, and the sweep found two SDEs it applies to:
#: SDE_64 and SDE_83 produce *zero* ML findings under every wording tried --
#: their pattern recognizers supply all the true positives -- while SDE_83's
#: label still invents 12 findings on the negatives corpus. For a label with no
#: measured benefit and measured harm, the best string is no string, and a
#: sweep that could only compare wordings would never surface that.
DROP = "(none)"


def labels_with(shipped: Mapping[str, str], sde: str, wording: str) -> dict[str, str]:
    """``shipped`` with ``sde``'s label replaced by ``wording``, **in place**.

    ``wording`` may be :data:`DROP`, which removes the SDE's label entirely and
    leaves it to its pattern recognizer.

    ``ML_LABELS`` maps label string -> SDE, so the replacement is a rebuild
    rather than an assignment. Two properties are load-bearing:

    *Position is preserved.* Insertion order is prompt order, and prompt order
    is both the class-index order and part of the token sequence the encoder
    sees. Appending the new wording instead of substituting it in place moves
    every label after it and changes scores on labels this sweep is supposed to
    be holding fixed -- measured while writing this script: rebuilding with
    ``occupation`` moved to the end took its own ``ml_coverage`` precision from
    0.692 to 0.750 without changing a single character of any label. That is a
    confound large enough to invent a winner.

    *Exactly one wording per SDE.* Appending rather than replacing produces the
    two-wordings-per-SDE configuration that measured worse than either wording
    alone (the ML lock fell to 0.889), and it would look like a valid sweep row.
    """
    if wording == DROP:
        out = {lbl: s for lbl, s in shipped.items() if s != sde}
        if len(out) != len(shipped) - 1:
            raise AssertionError(f"{sde} had no label to drop")
        return out
    if wording in shipped and shipped[wording] != sde:
        raise ValueError(
            f"{wording!r} is already the label for {shipped[wording]}; one "
            "string cannot query two SDEs"
        )
    out = {(wording if s == sde else lbl): s for lbl, s in shipped.items()}
    if sum(1 for s in out.values() if s == sde) != 1:
        raise AssertionError(f"{sde} must have exactly one wording")
    if len(out) != len(shipped):
        raise AssertionError("swapping a wording must not change the label count")
    return out


def _memoize_session() -> None:
    """Build the 197 MB ONNX session once for the whole sweep.

    Every candidate needs a fresh ``GlinerOnnxModel`` (the label list is read in
    its constructor) but the session itself is label-independent -- labels enter
    through the input tensors, not the graph. Without this a 50-candidate sweep
    pays 50 model loads. Patched here rather than in the library because
    production wants a session's lifetime tied to its redactor.
    """
    from amex_pii_redactor.ml import gliner

    original = gliner.create_session
    cache: dict[tuple, object] = {}

    def cached(onnx_path, config):
        budget = config.core_budget()
        key = (str(onnx_path), budget.ml_threads, budget.ml_concurrency > 1)
        if key not in cache:
            cache[key] = original(onnx_path, config)
        return cache[key]

    gliner.create_session = cached


# ------------------------------------------------------------- measurement


@dataclass
class CorpusResult:
    """One candidate's numbers on one corpus, for the swept SDE.

    ``overall`` is every SDE on that corpus, not just the swept one, and it is
    the row that catches the failure mode this whole area is about: the labels
    share probability mass, so rewording one can move another's score. A sweep
    that printed only the swept SDE would show a win while the ML regression
    lock quietly fell.
    """

    corpus: str
    tally: Tally
    min_tp_score: float | None
    overall: Tally
    ml_findings: int = 0


@dataclass
class CandidateResult:
    wording: str
    shipped: bool
    per_corpus: dict[str, CorpusResult] = field(default_factory=dict)
    negatives_findings: int = 0
    negatives_by_sde: dict[str, int] = field(default_factory=dict)


def measure(sde: str, wording: str, corpora: Sequence[str], cores: int) -> CandidateResult:
    """Score one wording for ``sde`` with every other label at its shipped value."""
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor
    from amex_pii_redactor.ml import gliner
    from amex_pii_redactor.ml.labels import ML_LABELS
    from amex_pii_redactor.result import DetectionSource

    swapped = labels_with(ML_LABELS, sde, wording)
    result = CandidateResult(wording=wording, shipped=ML_LABELS.get(wording) == sde)
    # A dropped label must not leave the SDE enabled-but-unqueryable in a way
    # that reads as a model result: with no label the model cannot emit this
    # SDE at all, and every remaining true positive is its pattern recognizer's.

    saved = gliner.ML_LABELS
    gliner.ML_LABELS = swapped
    try:
        with Redactor(RedactorConfig(cores=cores)) as redactor:
            for name in corpora:
                docs = load(name)
                findings = [redactor.analyze(d["text"]) for d in docs]
                preds = [[(f.sde_id, f.start, f.end) for f in fs] for fs in findings]

                if name == "corpus_negatives.jsonl":
                    # No gold: every finding is a false positive by construction.
                    result.negatives_findings = sum(len(fs) for fs in findings)
                    by_sde: dict[str, int] = defaultdict(int)
                    for fs in findings:
                        for f in fs:
                            by_sde[f.sde_id] += 1
                    result.negatives_by_sde = dict(by_sde)

                tallies = score_predictions(docs, preds, "overlap")
                tally = tallies.get(sde, Tally())

                # Min TP score over ML-sourced true positives: the margin the
                # wording actually bought. Pattern-sourced hits are excluded
                # because no label change can move them.
                scores: list[float] = []
                for doc, fs, pred in zip(docs, findings, preds):
                    gold = [(e["sde_id"], e["start"], e["end"]) for e in doc["entities"]]
                    for pi in match_predictions(gold, pred, "overlap").values():
                        f = fs[pi]
                        if f.sde_id == sde and f.source is DetectionSource.ML:
                            scores.append(f.score)
                ml_hits = sum(
                    1 for fs in findings for f in fs
                    if f.sde_id == sde and f.source is DetectionSource.ML
                )
                overall = Tally()
                for t in tallies.values():
                    overall.tp += t.tp
                    overall.fp += t.fp
                    overall.fn += t.fn
                result.per_corpus[name] = CorpusResult(
                    corpus=name,
                    tally=tally,
                    min_tp_score=min(scores) if scores else None,
                    overall=overall,
                    ml_findings=ml_hits,
                )
    finally:
        gliner.ML_LABELS = saved
    return result


# ------------------------------------------------------------- reporting


def _short(corpus: str) -> str:
    return corpus.removeprefix("corpus_").removesuffix(".jsonl")


_HEADER = (
    f"{'wording':<34}{'corpus':<14}{'P':>7}{'R':>7}{'F1':>7}"
    f"{'tp':>5}{'fp':>5}{'fn':>5}{'minTP':>8}"
)


def print_block(sde: str, shipped_wording: str, results: Sequence[CandidateResult]) -> None:
    print(f"\n== {sde}  (shipped: {shipped_wording!r}) ==")
    print(_HEADER)
    for res in results:
        mark = "*" if res.shipped else " "
        first = True
        for name, cr in res.per_corpus.items():
            t = cr.tally
            if name == "corpus_negatives.jsonl":
                continue
            # Vacuous rows hide more than they show: no gold and no prediction
            # means the 1.000 is arithmetic, not evidence.
            if t.gold == 0 and t.predicted == 0:
                continue
            label = f"{mark} {res.wording}" if first else ""
            first = False
            margin = f"{cr.min_tp_score:.3f}" if cr.min_tp_score is not None else "-"
            print(
                f"{label:<34}{_short(name):<14}{t.precision:>7.3f}{t.recall:>7.3f}"
                f"{t.f1:>7.3f}{t.tp:>5}{t.fp:>5}{t.fn:>5}{margin:>8}"
            )
            o = cr.overall
            print(
                f"{'':<34}{'  (all SDEs)':<14}{o.precision:>7.3f}{o.recall:>7.3f}"
                f"{o.f1:>7.3f}{o.tp:>5}{o.fp:>5}{o.fn:>5}{'':>8}"
            )
        if first:
            print(f"{mark + ' ' + res.wording:<34}{'(no gold, no predictions)':<40}")
        neg = res.negatives_by_sde.get(sde, 0)
        print(
            f"{'':<34}{'negatives':<14}{res.negatives_findings:>7} findings total, "
            f"{neg} for {sde}"
        )


def _tally_json(t: Tally) -> dict:
    return {
        "tp": t.tp, "fp": t.fp, "fn": t.fn, "gold": t.gold,
        "precision": round(t.precision, 6), "recall": round(t.recall, 6),
        "f1": round(t.f1, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sde", help="sweep this SDE (e.g. SDE_66)")
    group.add_argument("--all", action="store_true", help="sweep every ML SDE")
    parser.add_argument("--candidates",
                        help="comma-separated wordings to try instead of the built-ins")
    parser.add_argument("--full", action="store_true",
                        help="also score corpus_multiwindow (slow; for confirming)")
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--json", metavar="PATH", help="write the report as JSON")
    args = parser.parse_args()

    from amex_pii_redactor.ml.labels import ML_LABELS

    by_sde = {sde: lbl for lbl, sde in ML_LABELS.items()}
    if args.all:
        targets = list(by_sde)
    else:
        if args.sde not in by_sde:
            parser.error(f"{args.sde} has no ML label; known: {', '.join(sorted(by_sde))}")
        targets = [args.sde]

    corpora = FAST_CORPORA + (SLOW_CORPORA if args.full else ())
    _memoize_session()

    payload: dict[str, list] = {}
    for sde in targets:
        shipped = by_sde[sde]
        if args.candidates:
            wordings = [w.strip() for w in args.candidates.split(",") if w.strip()]
        else:
            wordings = list(CANDIDATES.get(sde, ()))
        # The shipped wording is always measured, and measured in this same
        # process: comparing a candidate against a number from an older run is
        # how quantization drift gets attributed to a label.
        if shipped not in wordings:
            wordings.insert(0, shipped)

        results = [measure(sde, w, corpora, args.cores) for w in wordings]
        print_block(sde, shipped, results)
        payload[sde] = [
            {
                "wording": r.wording,
                "shipped": r.shipped,
                "negatives_findings": r.negatives_findings,
                "negatives_by_sde": r.negatives_by_sde,
                "corpora": {
                    _short(n): {
                        **_tally_json(cr.tally),
                        "min_tp_score": (
                            round(cr.min_tp_score, 6) if cr.min_tp_score is not None else None
                        ),
                        "ml_findings": cr.ml_findings,
                        "overall": _tally_json(cr.overall),
                    }
                    for n, cr in r.per_corpus.items()
                },
            }
            for r in results
        ]

    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
