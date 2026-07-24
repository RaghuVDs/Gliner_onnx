"""ONNX Runtime session creation and optional model caching off slow mounts."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..config import RedactorConfig
from ..errors import ModelNotFoundError

_ONNX_REL = Path("onnx") / "model_quint8.onnx"
_TOKENIZER_REL = Path("tokenizer.json")


def resolve_model_files(config: RedactorConfig) -> tuple[Path, Path]:
    """Locate (and optionally cache) the .onnx weights and tokenizer.json."""
    model_dir = Path(config.model_dir)
    onnx_path = model_dir / _ONNX_REL
    tok_path = model_dir / _TOKENIZER_REL
    if not onnx_path.is_file() or not tok_path.is_file():
        raise ModelNotFoundError(
            f"GLiNER model files not found under {model_dir} "
            f"(need {_ONNX_REL} and {_TOKENIZER_REL}); "
            "set RedactorConfig.model_dir or AMEX_PII_MODEL_DIR"
        )
    if config.model_cache_dir:
        cache = Path(config.model_cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        onnx_path = _cached_copy(onnx_path, cache / "model_quint8.onnx")
        tok_path = _cached_copy(tok_path, cache / "tokenizer.json")
    return onnx_path, tok_path


def _cached_copy(src: Path, dst: Path) -> Path:
    """Copy ``src`` to ``dst`` unless an identical-size copy already exists."""
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    return dst


def create_session(onnx_path: Path, config: RedactorConfig):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if config.intra_op_threads > 0:
        # explicit budget (parallel.py sets cpu_count // workers per pool
        # worker); 0 leaves ORT's default of all physical cores, which is
        # right for the single in-process session
        so.intra_op_num_threads = config.intra_op_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_cpu_mem_arena = True
    return ort.InferenceSession(
        str(onnx_path), so, providers=["CPUExecutionProvider"]
    )
