"""Shared fixtures: model-dir discovery and @pytest.mark.model gating."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("AMEX_PII_MODEL_DIR", REPO_ROOT / "gliner-pii-base"))

_HAS_MODEL = (MODEL_DIR / "onnx" / "model_quint8.onnx").is_file() and (
    MODEL_DIR / "tokenizer.json"
).is_file()


def pytest_collection_modifyitems(config, items):
    if _HAS_MODEL:
        return
    skip = pytest.mark.skip(reason=f"GLiNER model not found under {MODEL_DIR}")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return MODEL_DIR
