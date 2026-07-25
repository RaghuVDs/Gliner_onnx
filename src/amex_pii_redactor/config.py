"""RedactorConfig: the single, frozen, picklable configuration object."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .catalog.registry import SDE_REGISTRY
from .cores import CoreBudget
from .errors import ConfigError
from .masking import DEFAULT_MASK_POLICY, MaskPolicy

_DEFAULT_MODEL_DIR = str(Path(__file__).resolve().parents[2] / "gliner-pii-base")

_KNOWN_REGIONS = ("us",)

_REMOVED = {
    "workers": "cores",
    "intra_op_threads": "cores",
}


@dataclass(frozen=True)
class RedactorConfig:
    """Configuration for :class:`amex_pii_redactor.Redactor`.

    Frozen and picklable so it can be shipped to process-pool workers
    unchanged — which is why the mask callable is an import string rather than
    a live function.

    **Parallelism is one number.** ``cores`` sets the ONNX thread count, the
    number of model windows evaluated at once, and the process-pool size; see
    :class:`amex_pii_redactor.cores.CoreBudget`. It can never exceed
    ``cpu_count - 1``; a larger request is clamped with a warning rather than
    rejected, so a config that is legal on a workstation still runs in a
    two-core container.

    **ML detection is always on.** Ten SDEs — including person names — have no
    pattern detector at all, so a pattern-only run silently under-redacts.
    """

    model_dir: str = field(
        default_factory=lambda: os.environ.get("AMEX_PII_MODEL_DIR", _DEFAULT_MODEL_DIR)
    )
    cores: int = 2
    latency_mode: bool = False
    """Put every core on one window instead of running windows concurrently.

    Only worth it for documents that produce a single window; concurrency wins
    everywhere else.
    """
    ml_threshold: float = 0.30
    pattern_threshold: float = 0.50
    regions: tuple[str, ...] = ("us",)
    enabled_sdes: frozenset[str] | None = None
    mask: MaskPolicy | None = None
    """Rendering policy. ``None`` builds a placeholder policy from
    ``mask_template``/``mask_overrides``."""
    mask_template: str = "<{mask}>"
    mask_overrides: Mapping[str, str] = field(default_factory=dict)
    per_label_thresholds: Mapping[str, float] = field(default_factory=dict)
    max_chunk_tokens: int = 464
    chunk_overlap_words: int = 24
    deobfuscate: bool = True
    model_cache_dir: str | None = None
    saturation: int | None = None
    """Concurrent-inference ceiling; ``None`` uses the measured default."""

    # Removed settings, kept as rejecting sentinels so a stale call site fails
    # loudly instead of being silently ignored.
    workers: int | None = None
    intra_op_threads: int | None = None
    enable_ml: bool | None = None

    _pattern_only: bool = False
    """Internal: disables the ML arm. Used by the pattern-path CI gates only —
    not a supported production mode. Use :meth:`pattern_only` to build one."""

    def __post_init__(self) -> None:
        for name, replacement in _REMOVED.items():
            if getattr(self, name) is not None:
                raise ConfigError(
                    f"{name!r} was removed in 0.2 — use {replacement!r} instead, "
                    f"which governs every parallel stage consistently."
                )
        if self.enable_ml is not None:
            raise ConfigError(
                "'enable_ml' was removed in 0.2 — ML detection is always on, "
                "because ten SDEs (including person names) have no pattern "
                "detector and a pattern-only run silently under-redacts. "
                "For the internal pattern-path tests use "
                "RedactorConfig.pattern_only()."
            )
        if not 0.0 < self.ml_threshold <= 1.0:
            raise ConfigError(f"ml_threshold must be in (0, 1], got {self.ml_threshold}")
        if not 0.0 < self.pattern_threshold <= 1.0:
            raise ConfigError(
                f"pattern_threshold must be in (0, 1], got {self.pattern_threshold}"
            )
        if self.cores < 1:
            raise ConfigError(f"cores must be >= 1, got {self.cores}")
        if self.saturation is not None and self.saturation < 1:
            raise ConfigError(f"saturation must be >= 1, got {self.saturation}")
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

    # ------------------------------------------------------------- factories

    @classmethod
    def pattern_only(cls, **kwargs: object) -> RedactorConfig:
        """A config with the ML arm disabled — internal and test use only.

        Production runs must keep ML on: ten detectable SDEs, person names
        among them, have no pattern detector.
        """
        return cls(_pattern_only=True, **kwargs)  # type: ignore[arg-type]

    # ------------------------------------------------------------- derived

    @property
    def ml_enabled(self) -> bool:
        return not self._pattern_only

    @property
    def mask_policy(self) -> MaskPolicy:
        """The effective mask policy.

        ``mask`` wins; otherwise a placeholder policy is built from
        ``mask_template`` so pre-0.2 configs render identically.
        """
        if self.mask is not None:
            return self.mask
        if self.mask_template == DEFAULT_MASK_POLICY.template:
            return DEFAULT_MASK_POLICY
        return MaskPolicy(template=self.mask_template)

    def core_budget(self) -> CoreBudget:
        """Resolve ``cores`` against this machine's real limits."""
        return CoreBudget.resolve(
            self.cores,
            latency_mode=self.latency_mode,
            saturation=self.saturation,
            ml=self.ml_enabled,
        )

    def mask_for(self, sde_id: str) -> str:
        """Resolved mask token for an SDE (override wins over registry)."""
        override = self.mask_overrides.get(sde_id)
        return override if override is not None else SDE_REGISTRY[sde_id].mask

    def is_enabled(self, sde_id: str) -> bool:
        """Whether detection for this SDE is active under this config."""
        if self.enabled_sdes is None:
            return SDE_REGISTRY[sde_id].detectable
        return sde_id in self.enabled_sdes
