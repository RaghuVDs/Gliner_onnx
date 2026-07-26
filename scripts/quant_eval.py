"""Accuracy of one model export: F1, redaction coverage, and score margin.

**Build-time tooling.** Nothing here is imported by the library; it exists to
judge a candidate ``.onnx`` before it is allowed to become the shipped artifact.

The three numbers it prints answer three different questions, and a variant has
to pass all three:

- **Label-exact/overlap F1** per ML corpus -- the audit question.
- **Redaction coverage** -- did the value leave the text, whatever label won.
  This is the leak question and the one that decides shippability.
- **Minimum true-positive score per SDE** -- the safety margin. Person-name
  confidences run 0.31-0.41 against a 0.30 threshold, so a variant can hold F1
  flat while moving every score toward the cliff. That is a regression this
  harness has to name, because no F1 gate can see it.

Usage:
    python scripts/quant_eval.py --model-dir DIR --tag NAME [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests" / "benchmarks"))

from f1_harness import (
    ML_CORPORA,
    aggregate,
    load,
    overlap_ok,
    score_predictions,
)


def evaluate(model_dir: str, cores: int) -> dict:
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor

    out: dict = {"model_dir": model_dir, "corpora": {}}
    cfg = RedactorConfig(model_dir=model_dir, cores=cores)

    with Redactor(cfg) as r:
        # --- F1 + score margin over every ML corpus -----------------------
        min_tp_score: dict[str, float] = {}
        for spec in ML_CORPORA:
            docs = load(spec.name)
            findings = [r.analyze(d["text"]) for d in docs]
            preds = [[(f.sde_id, f.start, f.end) for f in fs] for fs in findings]
            tallies = score_predictions(docs, preds, "overlap")
            total = aggregate(tallies)
            out["corpora"][spec.name] = {
                "total": {"p": total.precision, "r": total.recall, "f1": total.f1,
                          "tp": total.tp, "fp": total.fp, "fn": total.fn},
                "per_sde": {
                    s: {"p": t.precision, "r": t.recall, "f1": t.f1,
                        "tp": t.tp, "fp": t.fp, "fn": t.fn, "gold": t.gold}
                    for s, t in sorted(tallies.items())
                },
            }
            # A finding only counts toward the margin if it actually matched a
            # gold span. The minimum over *false* positives says nothing about
            # how close a real detection sits to the threshold.
            for doc, fs in zip(docs, findings):
                gold = [(e["sde_id"], e["start"], e["end"]) for e in doc["entities"]]
                for f in fs:
                    if any(
                        f.sde_id == gs and overlap_ok((f.start, f.end), (g0, g1))
                        for gs, g0, g1 in gold
                    ):
                        cur = min_tp_score.get(f.sde_id)
                        if cur is None or f.score < cur:
                            min_tp_score[f.sde_id] = float(f.score)
        out["min_tp_score"] = {s: round(v, 4) for s, v in sorted(min_tp_score.items())}

        # --- redaction coverage: did the value leave the text? ------------
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        missed: dict[str, list[str]] = defaultdict(list)
        for doc in load("corpus_ml_coverage.jsonl"):
            text = doc["text"]
            redacted = r.redact(text).redacted_text
            for ent in doc["entities"]:
                value = text[ent["start"]:ent["end"]]
                counts[ent["sde_id"]][1] += 1
                if value not in redacted:
                    counts[ent["sde_id"]][0] += 1
                else:
                    missed[ent["sde_id"]].append(value)
        out["removal"] = {
            s: {"removed": rm, "gold": g, "rate": round(rm / g, 4) if g else None}
            for s, (rm, g) in sorted(counts.items())
        }
        out["removal_total"] = {
            "removed": sum(rm for rm, _ in counts.values()),
            "gold": sum(g for _, g in counts.values()),
        }
        out["removal_total"]["rate"] = round(
            out["removal_total"]["removed"] / out["removal_total"]["gold"], 4
        )
        out["missed_values"] = {s: v for s, v in sorted(missed.items())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--json", metavar="PATH")
    args = ap.parse_args()

    res = evaluate(args.model_dir, args.cores)
    res["tag"] = args.tag

    print(f"\n===== {args.tag} =====")
    for name, c in res["corpora"].items():
        t = c["total"]
        print(f"{name:28s} P {t['p']:.3f}  R {t['r']:.3f}  F1 {t['f1']:.3f}"
              f"  (tp {t['tp']} fp {t['fp']} fn {t['fn']})")
    rt = res["removal_total"]
    print(f"\nremoval  {rt['removed']}/{rt['gold']} = {rt['rate']:.4f}")
    for s, d in res["removal"].items():
        flag = "  <<" if d["rate"] is not None and d["rate"] < 1.0 else ""
        print(f"  {s:8s} {d['removed']:>3}/{d['gold']:<3} {d['rate']:.4f}{flag}")
    print("\nmin true-positive score per SDE:")
    for s, v in res["min_tp_score"].items():
        print(f"  {s:8s} {v:.4f}")
    if res["missed_values"]:
        print("\nvalues left in the clear:")
        for s, vals in res["missed_values"].items():
            for v in vals:
                print(f"  {s:8s} {v!r}")

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
