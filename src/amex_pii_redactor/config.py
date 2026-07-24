"""RedactorConfig: the single, frozen, picklable configuration object."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .catalog.registry import SDE_REGISTRY
from .errors import ConfigError

_DEFAULT_MODEL_DIR = str(Path(__file__).resolve().parents[2] / "gliner-pii-base")

_KNOWN_REGIONS = ("us",)


@dataclass(frozen=True)
class RedactorConfig:
    """Configuration for :class:`amex_pii_redactor.Redactor`.

    The object is frozen and picklable so it can be shipped to process-pool
    workers unchanged.
    """

    model_dir: str = field(
        default_factory=lambda: os.environ.get("AMEX_PII_MODEL_DIR", _DEFAULT_MODEL_DIR)
    )
    ml_threshold: float = 0.30
    pattern_threshold: float = 0.50
    workers: int = 2
    regions: tuple[str, ...] = ("us",)
    enabled_sdes: frozenset[str] | None = None
    mask_template: str = "<{mask}>"
    mask_overrides: Mapping[str, str] = field(default_factory=dict)
    enable_ml: bool = True
    per_label_thresholds: Mapping[str, float] = field(default_factory=dict)
    max_chunk_tokens: int = 464
    chunk_overlap_words: int = 24
    intra_op_threads: int = 0
    deobfuscate: bool = True
    model_cache_dir: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.ml_threshold <= 1.0:
            raise ConfigError(f"ml_threshold must be in (0, 1], got {self.ml_threshold}")
        if not 0.0 < self.pattern_threshold <= 1.0:
            raise ConfigError(
                f"pattern_threshold must be in (0, 1], got {self.pattern_threshold}"
            )
        if self.workers < 1:
            raise ConfigError(f"workers must be >= 1, got {self.workers}")
        if self.intra_op_threads < 0:
            raise ConfigError(f"intra_op_threads must be >= 0, got {self.intra_op_threads}")
        if self.max_chunk_tokens < 32:
            raise ConfigError(f"max_chunk_tokens must be >= 32, got {self.max_chunk_tokens}")
        if self.chunk_overlap_words < 12:
            raise ConfigError(
                f"chunk_overlap_words must be >= 12 (model max span width), "
                f"got {self.chunk_overlap_words}"
            )
        for region in self.regions:
            if region not in _KNOWN_REGIONS:
                raise ConfigError(f"unknown region {region!r}; known: {_KNOWN_REGIONS}")
        if "{mask}" not in self.mask_template:
            raise ConfigError("mask_template must contain '{mask}'")
        for sde_id in self.enabled_sdes or ():
            if sde_id not in SDE_REGISTRY:
                raise ConfigError(f"enabled_sdes contains unknown SDE id {sde_id!r}")
        for sde_id in self.mask_overrides:
            if sde_id not in SDE_REGISTRY:
                raise ConfigError(f"mask_overrides contains unknown SDE id {sde_id!r}")
        for sde_id, thr in self.per_label_thresholds.items():
            if sde_id not in SDE_REGISTRY:
                raise ConfigError(
                    f"per_label_thresholds contains unknown SDE id {sde_id!r}"
                )
            if not 0.0 < thr <= 1.0:
                raise ConfigError(f"threshold for {sde_id} must be in (0, 1], got {thr}")

    def mask_for(self, sde_id: str) -> str:
        """Resolved mask token for an SDE (override wins over registry)."""
        override = self.mask_overrides.get(sde_id)
        return override if override is not None else SDE_REGISTRY[sde_id].mask

    def is_enabled(self, sde_id: str) -> bool:
        """Whether detection for this SDE is active under this config."""
        if self.enabled_sdes is None:
            return SDE_REGISTRY[sde_id].detectable
        return sde_id in self.enabled_sdes
