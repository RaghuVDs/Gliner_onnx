"""Latency, model size and peak RSS for one or more GLiNER ONNX exports.

**Build-time tooling.** Judges a candidate export's cost; ``quant_eval.py``
judges its accuracy. A variant has to win on both to be worth shipping.

Two measurements, because they answer different questions:

- ``--windows`` -- per-window ``session.run`` at one intra-op thread. This is
  the pure kernel cost, and it is what a cheaper model would have to move:
  ``docs/performance.md`` measures ``session.run`` at 99.7% of the ML path.
- ``--e2e`` -- whole-document ``redact()`` at ``cores=8``, the shipped shape.

Variants are measured **round-robin, one rep at a time**, not one variant to
completion. Other work on the same box drifts the clock over minutes; alternating
makes that drift common-mode instead of attributing it to whichever variant ran
during the noisy stretch. Report the ratios, not the absolute milliseconds.

Usage:
    python scripts/quant_bench.py --variants-root DIR --tags a,b,c --windows --e2e
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

BASE_DOC = (
    "Case note: customer John Smith called from 555-867-5309 about card "
    "3782 822463 10005 (exp 07/27). Verified SSN 123-45-6789 and email "
    "john.smith@example.com, IP 192.168.1.77, routing 021000021. "
    "Address on file: 742 Evergreen Terrace, Springfield. Cardmember "
    "Priya Raghunathan disputed the annual fee on the same account. "
    "No further action required at this time; follow-up scheduled. "
)


def make_doc(target_bytes: int) -> str:
    return BASE_DOC * max(1, target_bytes // len(BASE_DOC))


def onnx_path(root: Path, tag: str) -> Path:
    return root / tag / "onnx" / "model_quint8.onnx"


# ------------------------------------------------------------- per-window

def _one_window_inputs():
    """Inputs for a single full-size window, built exactly as inference does."""
    import os

    from amex_pii_redactor.config import RedactorConfig
    from amex_pii_redactor.ml.chunking import chunk_words
    from amex_pii_redactor.ml.gliner import GlinerOnnxModel
    from amex_pii_redactor.ml.prompt import build_batch_inputs
    from amex_pii_redactor.ml.splitter import split_words
    from amex_pii_redactor.normalize import normalize
    model = GlinerOnnxModel(RedactorConfig(model_dir=os.environ["AMEX_PII_MODEL_DIR"]))
    norm = normalize(make_doc(30_000))
    words = split_words(norm.text)
    counts = model._tokenizer.count_tokens_per_word([w.text for w in words])
    s, e = next(iter(chunk_words(counts, model._budget, 24, None)))
    return build_batch_inputs(
        model._tokenizer, [[w.text for w in words[s:e]]], model._labels
    ), e - s


def bench_windows(root: Path, tags: list[str], reps: int) -> dict:
    import onnxruntime as ort

    inputs, nwords = _one_window_inputs()
    print(f"per-window: {nwords} words, 1 intra-op thread, {reps} reps, round-robin")

    sessions = {}
    for tag in tags:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sessions[tag] = ort.InferenceSession(
            str(onnx_path(root, tag)), so, providers=["CPUExecutionProvider"]
        )
        sessions[tag].run(None, inputs)  # warm

    samples: dict[str, list[float]] = {t: [] for t in tags}
    for _ in range(reps):
        for tag in tags:  # round-robin: drift hits every variant equally
            t0 = time.perf_counter()
            sessions[tag].run(None, inputs)
            samples[tag].append((time.perf_counter() - t0) * 1000)
    return {t: statistics.median(v) for t, v in samples.items()}


# ------------------------------------------------------------- end to end

def bench_e2e(root: Path, tags: list[str], sizes: list[int], reps: int, cores: int) -> dict:
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.engine import Redactor

    out: dict = {}
    redactors = {
        t: Redactor(RedactorConfig(model_dir=str(root / t), cores=cores)) for t in tags
    }
    try:
        for size in sizes:
            doc = make_doc(size)
            for r in redactors.values():
                r.redact(doc)  # warm: model load must not land in a sample
            samples: dict[str, list[float]] = {t: [] for t in tags}
            for _ in range(reps):
                for tag in tags:
                    t0 = time.perf_counter()
                    redactors[tag].redact(doc)
                    samples[tag].append((time.perf_counter() - t0) * 1000)
            out[size] = {t: statistics.median(v) for t, v in samples.items()}
            print(f"  {size//1000} KB done")
    finally:
        for r in redactors.values():
            r.close()
    return out


# ------------------------------------------------------------- peak RSS

_RSS_CHILD = """
import os, sys, resource
sys.path.insert(0, {root!r})
os.environ['AMEX_PII_MODEL_DIR'] = sys.argv[1]
from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
sys.path.insert(0, {scripts!r})
from quant_bench import make_doc
with Redactor(RedactorConfig(model_dir=sys.argv[1], cores=8)) as r:
    r.redact(make_doc(30_000))
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
"""


def bench_rss(root: Path, tags: list[str]) -> dict:
    """Peak RSS needs a fresh process per variant; sessions are not unloadable.

    Must run **before** any session is created in this process. Linux does not
    reset `ru_maxrss` across fork/exec, so a child forked from a parent holding
    four ORT sessions reports the *parent's* high-water mark: the first version
    of this function ran last and printed an identical 10643 MB for all four
    variants, which is the parent's RSS and not a measurement of anything.
    """
    out = {}
    code = _RSS_CHILD.format(root=str(ROOT / "src"), scripts=str(ROOT / "scripts"))
    for tag in tags:
        # check=False: a variant that cannot even load is a result to report in
        # the table, not a reason to abandon the other variants' measurements.
        p = subprocess.run(
            [sys.executable, "-c", code, str(root / tag)],
            capture_output=True, text=True, check=False,
        )
        try:
            out[tag] = int(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            out[tag] = None
            print(f"  rss {tag}: FAILED {p.stderr[-300:]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants-root", required=True)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--windows", action="store_true")
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--rss", action="store_true")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--e2e-reps", type=int, default=3)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--json", metavar="PATH")
    args = ap.parse_args()

    root = Path(args.variants_root)
    tags = args.tags.split(",")
    res: dict = {"tags": tags, "size_mb": {
        t: round(onnx_path(root, t).stat().st_size / 1e6, 1) for t in tags
    }}

    # RSS first, while this process is still small -- see bench_rss's docstring.
    if args.rss:
        res["peak_rss_mb"] = bench_rss(root, tags)
    if args.windows:
        res["window_ms"] = bench_windows(root, tags, args.reps)
    if args.e2e:
        print(f"end-to-end at cores={args.cores}, {args.e2e_reps} reps, round-robin")
        res["e2e_ms"] = bench_e2e(root, tags, [30_000, 80_000], args.e2e_reps, args.cores)

    base = tags[0]
    print(f"\n{'variant':10s}{'size MB':>10s}{'window ms':>12s}{'vs base':>9s}"
          f"{'30KB ms':>11s}{'80KB ms':>11s}{'RSS MB':>9s}")
    for t in tags:
        w = res.get("window_ms", {}).get(t)
        e30 = res.get("e2e_ms", {}).get(30_000, {}).get(t)
        e80 = res.get("e2e_ms", {}).get(80_000, {}).get(t)
        rss = res.get("peak_rss_mb", {}).get(t)
        ratio = (res["window_ms"][base] / w) if w and args.windows else None
        print(f"{t:10s}{res['size_mb'][t]:>10.1f}"
              f"{(f'{w:.1f}' if w else '-'):>12s}"
              f"{(f'{ratio:.2f}x' if ratio else '-'):>9s}"
              f"{(f'{e30:.0f}' if e30 else '-'):>11s}"
              f"{(f'{e80:.0f}' if e80 else '-'):>11s}"
              f"{(f'{rss}' if rss else '-'):>9s}")
    print("\nRatios are the number to trust; this box runs other work concurrently.")

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
