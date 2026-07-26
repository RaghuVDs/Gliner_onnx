"""Build alternative GLiNER ONNX exports: fp16 and static (QDQ) UINT8.

**Build-time tooling, never a runtime dependency.** This imports ``onnx`` and
``onnxruntime.quantization``, neither of which the library may touch; the three
runtime dependencies stay ``onnxruntime``, ``tokenizers``, ``numpy``. The output
is an artifact you then judge with ``scripts/quant_eval.py`` before it is
allowed anywhere near ``gliner-pii-base/onnx/``.

Calibration matters more than usual here. A GLiNER window is not a plain
sentence: the first ~90 tokens are the label prompt, the rest is document text,
and the span head sees every width-<12 span over the window. Calibrating on
generic text would clip the activation ranges the span head actually uses, so
the reader below draws its windows through the library's own chunker, from the
labeled corpora, exactly as inference would cut them.

Usage:
    python scripts/quantize_export.py fp16   --out DIR
    python scripts/quantize_export.py static --out DIR [--calib-windows N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

FIXTURES = ROOT / "tests" / "fixtures"

#: Source of truth for every variant: the vendor's unquantized export.
FP32 = Path(
    "/home/raghuveera/.cache/huggingface/hub/models--knowledgator--gliner-pii-base-v1.0"
    "/snapshots/61726e0ad791dcab3e29339bbec3ad42ded65641/onnx/model.onnx"
)
TOKENIZER = FP32.parent.parent / "tokenizer.json"

#: Corpora the calibration windows are drawn from -- the ML ones, because the
#: span head's activation ranges are what static quantization has to capture.
CALIB_CORPORA = (
    "corpus_ml.jsonl",
    "corpus_ml_coverage.jsonl",
    "corpus_multiwindow.jsonl",
    "corpus_messy.jsonl",
)


def _iter_calibration_inputs(limit: int):
    """Yield real inference input dicts, cut by the library's own chunker."""
    import json

    from amex_pii_redactor.config import RedactorConfig
    from amex_pii_redactor.ml.chunking import chunk_words
    from amex_pii_redactor.ml.gliner import GlinerOnnxModel
    from amex_pii_redactor.ml.prompt import build_batch_inputs
    from amex_pii_redactor.ml.splitter import split_words
    from amex_pii_redactor.normalize import normalize

    # Built only to borrow the tokenizer, label list and token budget; its
    # session is lazy and never created here.
    model = GlinerOnnxModel(RedactorConfig(model_dir=str(FP32.parent.parent)))

    n = 0
    for name in CALIB_CORPORA:
        path = FIXTURES / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = json.loads(line)["text"]
            norm = normalize(text)
            words = split_words(norm.text)
            if not words:
                continue
            counts = model._tokenizer.count_tokens_per_word([w.text for w in words])
            for s, e in chunk_words(counts, model._budget, 24, None):
                if sum(counts[s:e]) > model._budget:
                    continue
                yield build_batch_inputs(
                    model._tokenizer,
                    [[w.text for w in words[s:e]]],
                    model._labels,
                )
                n += 1
                if n >= limit:
                    return


def build_static(out_dir: Path, calib_windows: int) -> Path:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, limit: int) -> None:
            self._data = list(_iter_calibration_inputs(limit))
            print(f"calibration: {len(self._data)} real windows")
            self._it = iter(self._data)

        def get_next(self):
            return next(self._it, None)

        def rewind(self) -> None:
            self._it = iter(self._data)

    out_dir.mkdir(parents=True, exist_ok=True)
    prepped = out_dir / "model_prepped.onnx"
    if not prepped.is_file():
        print("pre-processing...")
        # skip_symbolic_shape: the symbolic pass needs sympy, which is not in
        # the venv and is not worth adding for a build-time step. Plain ONNX
        # shape inference is enough here because every quantized op is a
        # MatMul whose shapes are static once the graph is optimized.
        quant_pre_process(
            str(FP32), str(prepped), skip_optimization=False, skip_symbolic_shape=True
        )

    target = out_dir / "model_static_qdq.onnx"
    print("calibrating and quantizing (this is the slow part)...")
    quantize_static(
        str(prepped),
        str(target),
        Reader(calib_windows),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        # MatMul/Attention are the whole cost; leave the gather/embedding and
        # the span-head reshapes alone rather than pay accuracy for no speed.
        op_types_to_quantize=["MatMul", "Attention"],
        extra_options={"CalibMovingAverage": True},
    )
    return target


def build_fp16(out_dir: Path) -> Path:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "model_fp16.onnx"
    print("loading fp32 graph...")
    model = onnx.load(str(FP32))
    print("converting to float16 (keep_io_types=True)...")
    # keep_io_types matters: the library feeds int64/bool inputs and reads fp32
    # logits. A conversion that flips the IO types would need a runtime change,
    # and the vendor's own model_fp16.onnx is unloadable for a related reason.
    converted = convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)
    onnx.save(converted, str(target), save_as_external_data=False)
    return target


def stage(target: Path, variants_root: Path, tag: str) -> None:
    """Publish an artifact as a model dir the library can be pointed at."""
    d = variants_root / tag / "onnx"
    d.mkdir(parents=True, exist_ok=True)
    for link, src in ((variants_root / tag / "tokenizer.json", TOKENIZER),
                      (d / "model_quint8.onnx", target)):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)
    print(f"staged {tag}: {target} ({target.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", choices=["fp16", "static"])
    ap.add_argument("--out", required=True, help="scratch dir for the artifact")
    ap.add_argument("--stage-into", help="variants root to symlink the result into")
    ap.add_argument("--calib-windows", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out)
    if args.variant == "fp16":
        target = build_fp16(out)
    else:
        target = build_static(out, args.calib_windows)

    print(f"wrote {target} ({target.stat().st_size/1e6:.1f} MB)")
    if args.stage_into:
        stage(target, Path(args.stage_into), args.variant)


if __name__ == "__main__":
    main()
