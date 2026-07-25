"""The Redactor facade: normalize -> scan -> (ML) -> resolve -> mask."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # typing.Self needs 3.11+; annotations are lazy (PEP 563)
    from typing import Self

    from .parallel import LazyPool

from .catalog.registry import SDE_REGISTRY
from .config import RedactorConfig
from .masking import build_redacted
from .normalize import NormalizedText, deobfuscate, normalize
from .recognizers import DEOBF_VIEW, STD_VIEW, build_recognizers
from .recognizers.base import NO_AMBIENT, AmbientContext, RawFinding, ScanInput
from .resolution import resolve_overlaps
from .result import DetectionSource, Finding, RedactionResult


class Redactor:
    """Detects and redacts Amex SDEs in plain text.

    Thread-safety: a single ``Redactor`` may be shared across threads for
    ``analyze``/``redact`` calls; the underlying ONNX session is reentrant and
    pattern scanning is stateless.
    """

    def __init__(self, config: RedactorConfig | None = None) -> None:
        self.config = config or RedactorConfig()
        # Resolved once: detect_cpus() reads cgroup files, and the clamp warning
        # must fire on construction rather than on the first batch call.
        self._budget = self.config.core_budget()
        self._recognizers = build_recognizers(self.config)
        self._needs_deobf = self.config.deobfuscate and any(
            DEOBF_VIEW in r.views for r in self._recognizers
        )
        self._policy = self._sde_policy()
        self._ml = None            # lazy GlinerOnnxModel
        self._ml_executor: ThreadPoolExecutor | None = None
        self._pool: LazyPool | None = None  # lazy process pool (batch API)

    # ------------------------------------------------------------- lifecycle

    def close(self) -> None:
        """Release the ML session, thread executor, and process pool."""
        if self._ml_executor is not None:
            self._ml_executor.shutdown(wait=True)
            self._ml_executor = None
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._ml is not None:
            self._ml.close()
            self._ml = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- single doc

    def detect(
        self, text: str, *, ambient: AmbientContext | None = None
    ) -> list[Finding]:
        """Every finding *before* overlap resolution — may overlap and repeat.

        Split out from :meth:`analyze` so the detection and resolution stages can
        be exercised independently: resolution's safety property is stated over
        exactly this list (see :func:`resolution.spans_fully_covered`), and the
        differential harnesses compare detector output without resolution's
        tie-breaking in the way.
        """
        if not text:
            return []
        views = self._build_views(text)
        scan = ScanInput(views, ambient or NO_AMBIENT)
        ml_future = None
        if self.config.ml_enabled:
            ml_future = self._ml_pool().submit(self._ml_model().predict, views[STD_VIEW])

        raw: list[RawFinding] = []
        for rec in self._recognizers:
            raw.extend(rec.analyze(scan))
        if ml_future is not None:
            raw.extend(ml_future.result())

        return self._to_findings(text, raw)

    def analyze(
        self, text: str, *, ambient: AmbientContext | None = None
    ) -> list[Finding]:
        """All resolved findings for ``text`` (original-text offsets).

        The result is start-sorted and pairwise disjoint, and covers every
        character any detector claimed.
        """
        return resolve_overlaps(self.detect(text, ambient=ambient))

    def redact(
        self, text: str, *, ambient: AmbientContext | None = None
    ) -> RedactionResult:
        """Redact ``text``, replacing every finding with its mask token."""
        findings = self.analyze(text, ambient=ambient)
        redacted = build_redacted(text, findings, self.config.mask_policy)
        return RedactionResult(
            redacted_text=redacted,
            findings=tuple(findings),
            original_length=len(text),
        )

    # ------------------------------------------------------------- batch

    def analyze_batch(self, texts: Sequence[str]) -> list[list[Finding]]:
        return [self.analyze(t) for t in texts]

    def redact_batch(
        self, texts: Sequence[str], *, workers: int | None = None
    ) -> list[RedactionResult]:
        """Redact many texts; uses the process pool above the breakeven size."""
        from .parallel import run_batch

        budget = self._budget
        return run_batch(self, texts, workers or budget.pool_workers)

    def redact_file(
        self,
        path: str | Path,
        *,
        output_path: str | Path | None = None,
        encoding: str = "utf-8",
        errors: str = "strict",
    ) -> RedactionResult:
        """Redact a plain-text file (see adapters.text.redact_text_file)."""
        from .adapters.text import redact_text_file

        return redact_text_file(
            self, path, output_path=output_path, encoding=encoding, errors=errors
        )

    # ------------------------------------------------------------- internals

    def _build_views(self, text: str) -> Mapping[str, NormalizedText]:
        std = normalize(text)
        views: dict[str, NormalizedText] = {STD_VIEW: std}
        if self._needs_deobf:
            deobf = deobfuscate(std)
            # Identity means no rule rewrote anything, so this view is `std`
            # again and scanning it would repeat every pass to reach the same
            # spans (which the recognizer's own dedup then collapses). Omitting
            # it is safe because a recognizer that reads the de-obfuscated view
            # must also read the standard one — enforced in PatternRecognizer.
            if deobf is not std:
                views[DEOBF_VIEW] = deobf
        return views

    def _sde_policy(self) -> dict[str, tuple[float, float, str]]:
        """Per-SDE ``(pattern threshold, ML threshold, mask)``, resolved once.

        These are constants of the config, and the old code recomputed all
        three — two mapping lookups and a registry lookup — for every finding.
        A 200 KB document produces thousands, so this is a real term.

        There is deliberately no enablement check downstream: a disabled SDE
        never gets a detector. ``build_recognizers`` filters on exactly this
        predicate and ``GlinerOnnxModel`` filters its label list on it, so no
        raw finding can carry a disabled SDE id, and re-asking per finding only
        buys a registry lookup. ``test_engine_pattern_only`` pins the claim.
        """
        cfg = self.config
        return {
            sde_id: (
                cfg.per_label_thresholds.get(sde_id, cfg.pattern_threshold),
                cfg.per_label_thresholds.get(sde_id, cfg.ml_threshold),
                cfg.mask_for(sde_id),
            )
            for sde_id in SDE_REGISTRY
        }

    def _to_findings(self, text: str, raw: Sequence[RawFinding]) -> list[Finding]:
        policy = self._policy
        out: list[Finding] = []
        for r in raw:
            pattern_threshold, ml_threshold, mask = policy[r.sde_id]
            threshold = (
                ml_threshold if r.source is DetectionSource.ML else pattern_threshold
            )
            if r.score < threshold:
                continue
            out.append(
                Finding(
                    sde_id=r.sde_id,
                    mask=mask,
                    start=r.start,
                    end=r.end,
                    score=min(1.0, r.score),
                    source=r.source,
                    matched_text=text[r.start:r.end],
                )
            )
        return out

    def _ml_model(self):
        if self._ml is None:
            from .ml import GlinerOnnxModel

            self._ml = GlinerOnnxModel(self.config)
        return self._ml

    def _ml_pool(self) -> ThreadPoolExecutor:
        # One thread is enough: onnxruntime releases the GIL during Run, so
        # ML inference overlaps with regex scanning on the main thread.
        if self._ml_executor is None:
            self._ml_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="amex-pii-ml"
            )
        return self._ml_executor
