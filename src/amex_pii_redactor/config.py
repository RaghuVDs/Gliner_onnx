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

#: ``saturation="auto"``: use the value calibrated for this machine and model,
#: if one has been measured. Spelled as a sentinel string rather than a second
#: boolean field so that "which number is in force" stays one question with one
#: answer, the way `cores` is.
AUTO_SATURATION = "auto"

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
    """Hard token cap per model window; the 512-token encoder limit clamps it."""
    max_chunk_words: int | None = None
    """Soft word cap per model window. ``None`` lets the token budget bind.

    Cost per word is flat to ~160 words and climbs steeply after, so a smaller
    window is measurably faster *and* finds more entities — 220 words on a 30 KB
    document is 1.37x faster and nets +76 findings. A token budget cannot
    express that, because words-per-token swings widely between prose and column
    data.

    **It is not the default, and the reason is a leak.** Changing the window
    size changes which windows a span is scored in, and a person-name score near
    the 0.30 threshold can cross it either way. Measured at 220 words on that
    same document: 1231 more characters redacted, but **152 characters that the
    larger window redacted were left in the clear** — eight instances of one
    person name and four of another, each redacted correctly elsewhere in the
    same text. A net recall gain that leaks a real name is not an improvement.

    The instability is in the model, not the chunker: a span's score depends on
    the window it was cut into. Resolving it needs the multi-window evaluation
    corpus, which today's fixtures cannot provide — no labeled document exceeds
    242 characters, so every one is a single window and this effect is invisible
    to the gates. Until then this knob exists, is measured, and is off.
    """
    chunk_overlap_words: int = 24
    chunk_snap: str | None = None
    """Pull window cuts back onto a sentence (``"sentence"``) or a line/paragraph
    break (``"paragraph"``) when one lies within ``chunk_snap_words``.

    ``None`` cuts wherever the token and word budgets land, which is what ships.
    """
    chunk_snap_words: int = 32
    """How far back a cut may be pulled to reach a boundary. ``0`` disables."""
    rescore_floor: float = 1.0
    """Fraction of a label's threshold below which a span is not reconsidered.

    **Off by default (1.0), and the reason is measured.** A span's score
    depends on the window it was cut into, and a long window dilutes it: the
    same person name scored 0.246-0.274 inside a 5.5 KB call transcript and
    0.341-0.510 re-scored with a few words either side. Setting this to ~0.55
    re-examines spans in that band and, on transcript-shaped text where the
    model finds a name nowhere, recovers most of them -- three of four leaked
    names in the sample that motivated it.

    On the labeled corpora it is a pure loss. Long-document precision falls
    from 0.794 to 0.582 (71 false positives to 197) for **no** recall gain,
    because a name found once is already carried everywhere by
    :mod:`amex_pii_redactor.propagate`. A tight window inflates every score,
    not only the right ones, and requiring agreement across two window widths
    only halves the damage.

    So it is a deliberate tool for conversational text whose names the primary
    pass misses entirely, not a default. Turn it on against your own data and
    measure both directions before believing it helps.
    """
    rescore_window: int = 8
    """Words either side of a near-miss when re-scoring it."""
    rescore_limit: int = 64
    """Most near-misses re-scored per document, strongest first.

    One extra inference each, so this bounds the worst case rather than letting
    a pathological document turn one pass into thousands.
    """
    propagate: bool = True
    """Redact every occurrence of a value that was identified once.

    Detection is per-occurrence; identity is not. Without this, a name the
    model recognizes in one sentence and not in the next survives in the
    output, and a document with one surviving occurrence is not redacted. See
    :mod:`amex_pii_redactor.propagate` for the guards.

    An occurrence need not be a copy. This also covers a value **restated**:
    spelled out (`E-L-E-A-N-O-R` after `<PERSON_NAME>`) or read back character
    by character (`Capital T, r, zero, ... pound sign`). Both require a value
    some recognizer already confirmed, so neither identifies anything new; both
    also need ``dictation``, which is what says the document may contain a
    dictated construct at all.
    """
    deobfuscate: bool = True
    dictation: bool = True
    """Detect over a view that undoes how people read data aloud.

    Spelled-out letter runs (`e-l-e-a-n-o-r`) collapse before the recognizers
    see them. The de-obfuscation view is derived from this one, so a dictated
    address reaches the email grammar only when both are on. See
    :mod:`amex_pii_redactor.normalize.dictation`.

    It also gates the two restatement passes that ``propagate`` runs — the
    spelled one, which reads this view, and the dictated readback in
    :mod:`amex_pii_redactor.readback`, which reads no view at all because naming
    a digit, a group of digits or a symbol in English produces characters the
    source does not contain and no rule in that view may invent one — and the model's
    second look at a spelled run in :mod:`amex_pii_redactor.ml.spelled`, which
    reads no view either: it rejoins the *words* handed to GLiNER and leaves
    every offset where the splitter put it. One switch, because they are one
    claim about the document: somebody dictated it.
    """
    model_cache_dir: str | None = None
    saturation: int | str | None = None
    """Concurrent-inference ceiling — the memory-bus knee, not a core count.

    ``None`` (default) uses `cores.DEFAULT_SATURATION`, a conservative 8. An
    ``int`` pins it explicitly.

    ``"auto"`` uses the value :func:`amex_pii_redactor.cores.calibrate_saturation`
    measured **on this machine, for this model, at this window size**, falling
    back to the default when this machine has not been calibrated. It reads a
    cache; it never runs the ramp, so no process pays a multi-second measurement
    it did not ask for. Calibrate once with
    ``python -m amex_pii_redactor.calibration``.

    Worth setting on any machine, including the one the default came from. The
    knee is a property of memory bandwidth *and* of how much compute one window
    does against it, so a dual-socket server with eight populated channels
    plausibly knees far above 8, a single-channel VM below it — and the 24-core
    reference box itself measures 16 under the shipping chunk configuration,
    because 8 was taken at roughly half the current window size. See
    `docs/performance.md`.

    It is a pure performance knob — window scoring is per window and the merge
    is by window order, both pinned by
    `tests/integration/test_saturation_determinism.py`.
    """
    result_cache: int = 0
    """Entries retained by the opt-in result cache. ``0`` disables it.

    Caches whole ``analyze``/``redact`` calls against the text, the ambient
    context and this config — the three things that decide the answer — so a
    hit is the same answer the scan would have produced. Worth setting when the
    same values are scanned repeatedly through the **per-call** API: a
    dataframe column of cities, a queue that replays messages, a pipeline that
    re-reads yesterday's rows.

    Off by default for two reasons. It changes the memory profile of a
    long-running process, which the caller should ask for rather than discover;
    and on the packed ``redact_file`` path it is pure overhead, because two
    batches are never byte-identical. See :mod:`amex_pii_redactor.cache` for
    what is deliberately *not* cached and the measurement that decided it.
    """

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
        if isinstance(self.saturation, str):
            if self.saturation != AUTO_SATURATION:
                raise ConfigError(
                    f"saturation must be an int, None, or {AUTO_SATURATION!r}, "
                    f"got {self.saturation!r}"
                )
        elif isinstance(self.saturation, bool):
            # `True` is an int to Python and would silently mean "one window".
            raise ConfigError(f"saturation must be an int, got {self.saturation!r}")
        elif self.saturation is not None and self.saturation < 1:
            raise ConfigError(f"saturation must be >= 1, got {self.saturation}")
        if self.result_cache < 0:
            raise ConfigError(
                f"result_cache must be >= 0 (0 disables it), got {self.result_cache}"
            )
        if not 0.0 < self.rescore_floor <= 1.0:
            raise ConfigError(
                f"rescore_floor must be in (0, 1], got {self.rescore_floor}"
            )
        if self.rescore_window < 1:
            raise ConfigError(
                f"rescore_window must be >= 1, got {self.rescore_window}"
            )
        if self.rescore_limit < 0:
            raise ConfigError(
                f"rescore_limit must be >= 0, got {self.rescore_limit}"
            )
        if self.max_chunk_tokens < 32:
            raise ConfigError(f"max_chunk_tokens must be >= 32, got {self.max_chunk_tokens}")
        if (
            self.max_chunk_words is not None
            and self.max_chunk_words < self.chunk_overlap_words * 2
        ):
            raise ConfigError(
                f"max_chunk_words must be at least twice chunk_overlap_words "
                f"({self.chunk_overlap_words * 2}), got {self.max_chunk_words}; "
                f"below that the window barely advances and chunking never ends"
            )
        if self.chunk_snap not in (None, "sentence", "paragraph"):
            raise ConfigError(
                f"chunk_snap must be None, 'sentence' or 'paragraph', "
                f"got {self.chunk_snap!r}"
            )
        if self.chunk_snap_words < 0:
            raise ConfigError(
                f"chunk_snap_words must be >= 0, got {self.chunk_snap_words}"
            )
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

    def resolved_saturation(self) -> int | None:
        """``saturation`` as a number, resolving ``"auto"`` against the cache.

        ``None`` means "no opinion" and leaves `CoreBudget.resolve` to apply
        `DEFAULT_SATURATION` — which is also what an ``"auto"`` config gets on a
        machine nobody has calibrated. The lookup is memoized per process and
        swallows every filesystem error, so this stays a cheap, total function
        that `core_budget()` may call freely.
        """
        if self.saturation == AUTO_SATURATION:
            from .calibration import cached_saturation

            return cached_saturation(self)
        assert not isinstance(self.saturation, str)  # __post_init__ guarantees it
        return self.saturation

    def core_budget(self) -> CoreBudget:
        """Resolve ``cores`` against this machine's real limits."""
        return CoreBudget.resolve(
            self.cores,
            latency_mode=self.latency_mode,
            saturation=self.resolved_saturation(),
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
