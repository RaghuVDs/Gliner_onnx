"""Pattern recognizers and the factory that assembles them per config."""
from __future__ import annotations

from ..config import RedactorConfig
from .base import (
    DEOBF_VIEW,
    NO_AMBIENT,
    STD_VIEW,
    AmbientContext,
    PatternDef,
    PatternRecognizer,
    RawFinding,
    Recognizer,
    ScanInput,
)

__all__ = [
    "DEOBF_VIEW",
    "NO_AMBIENT",
    "STD_VIEW",
    "AmbientContext",
    "PatternDef",
    "PatternRecognizer",
    "RawFinding",
    "Recognizer",
    "ScanInput",
    "build_recognizers",
]


def build_recognizers(config: RedactorConfig) -> list[Recognizer]:
    """Instantiate every recognizer active under ``config``."""
    from ..regions import get_region_recognizers
    from . import global_

    recognizers = global_.build()
    for region in config.regions:
        recognizers.extend(get_region_recognizers(region))
    return [r for r in recognizers if config.is_enabled(r.sde_id)]


__all__ = [
    "DEOBF_VIEW",
    "STD_VIEW",
    "PatternDef",
    "PatternRecognizer",
    "RawFinding",
    "Recognizer",
    "build_recognizers",
]
