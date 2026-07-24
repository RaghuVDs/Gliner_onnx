"""Unit tests for model file resolution and caching (no ONNX session)."""
from __future__ import annotations

import pytest

from amex_pii_redactor import ModelNotFoundError, RedactorConfig
from amex_pii_redactor.ml.session import _cached_copy, resolve_model_files


def test_missing_model_dir_raises(tmp_path):
    cfg = RedactorConfig(model_dir=str(tmp_path / "nowhere"))
    with pytest.raises(ModelNotFoundError, match="AMEX_PII_MODEL_DIR"):
        resolve_model_files(cfg)


def test_partial_model_dir_raises(tmp_path):
    # tokenizer present but weights missing must still raise
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    cfg = RedactorConfig(model_dir=str(tmp_path))
    with pytest.raises(ModelNotFoundError):
        resolve_model_files(cfg)


def _fake_model_dir(tmp_path):
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model_quint8.onnx").write_bytes(b"weights-bytes")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return tmp_path


def test_resolve_without_cache_returns_source_paths(tmp_path):
    d = _fake_model_dir(tmp_path)
    cfg = RedactorConfig(model_dir=str(d))
    onnx_path, tok_path = resolve_model_files(cfg)
    assert onnx_path == d / "onnx" / "model_quint8.onnx"
    assert tok_path == d / "tokenizer.json"


def test_resolve_with_cache_copies_once(tmp_path):
    src_dir = tmp_path / "src_dir"
    src_dir.mkdir()
    d = _fake_model_dir(src_dir)
    cache = tmp_path / "cache"
    cfg = RedactorConfig(model_dir=str(d), model_cache_dir=str(cache))
    onnx_path, _tok_path = resolve_model_files(cfg)
    assert onnx_path == cache / "model_quint8.onnx"
    assert onnx_path.read_bytes() == b"weights-bytes"
    first_mtime = onnx_path.stat().st_mtime_ns
    # second resolve: same size -> no re-copy
    onnx_path2, _ = resolve_model_files(cfg)
    assert onnx_path2.stat().st_mtime_ns == first_mtime


def test_cached_copy_recopies_on_size_mismatch(tmp_path):
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(b"aaaa")
    _cached_copy(src, dst)
    src.write_bytes(b"bbbbbb")  # different size
    out = _cached_copy(src, dst)
    assert out.read_bytes() == b"bbbbbb"
