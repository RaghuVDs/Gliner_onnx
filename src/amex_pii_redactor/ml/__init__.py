"""GLiNER ONNX inference implemented directly on onnxruntime + tokenizers."""
from .gliner import GlinerOnnxModel
from .labels import ML_LABELS

__all__ = ["ML_LABELS", "GlinerOnnxModel"]
