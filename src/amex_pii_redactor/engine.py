"""The Redactor facade: normalize -> scan -> (ML) -> resolve -> mask."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # typing.Self needs 3.11+; annotations are lazy (PEP 563)
    from typing import Self

    from .adapters.driver import FileRedactionResult
    from .adapters.options import RedactOptions
    from .parallel import LazyPool

from .config import RedactorConfig
from .cores import CoreBudget
from .errors import ConfigError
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
        encoding: str | None = None,
        errors: str = "strict",
        format: str | None = None,
        options: RedactOptions | None = None,
        media_type: str | None = None,
    ) -> FileRedactionResult:
        """Redact a file of any supported format; optionally write it out.

        The format comes from ``format=``, then the extension, then the
        content's magic bytes — and a disagreement between the last two is a
        :class:`FormatMismatchError`, not a preference. See `docs/formats.md`.

        ``encoding=None`` detects (BOM, then strict UTF-8, then the optional
        `charset` extra) and raises :class:`DecodeError` rather than falling
        back to a lossy decode. The v1 default was ``"utf-8"``; passing an
        encoding explicitly still forces it, together with ``errors``.

        The input file is never modified, and an output path is replaced
        atomically — a crash mid-file cannot leave a half-redacted document
        where a redacted one is expected.
        """
        from .adapters.options import RedactOptions as _Options
        from .adapters.redact import redact_path

        if options is None:
            options = _Options(format=format, encoding=encoding, errors=errors)
        elif format is not None or encoding is not None or errors != "strict":
            raise ConfigError(
                "pass either options= or the format/encoding/errors shortcuts, "
                "not both — otherwise which one wins is invisible at the call site"
            )
        return redact_path(
            self,
            path,
            output_path=output_path,
            options=options,
            media_type=media_type,
        )

    # ------------------------------------------------------------- internals

    @property
    def core_budget(self) -> CoreBudget:
        """The resolved parallelism budget, as the findings report records it."""
        return self._budget

    def _build_views(self, text: str) -> Mapping[str, NormalizedText]:
        std = normalize(text)
        views: dict[str, NormalizedText] = {STD_VIEW: std}
        if self._needs_deobf:
            views[DEOBF_VIEW] = deobfuscate(std)
        return views

    def _to_findings(self, text: str, raw: Sequence[RawFinding]) -> list[Finding]:
        cfg = self.config
        out: list[Finding] = []
        for r in raw:
            threshold = cfg.per_label_thresholds.get(r.sde_id)
            if threshold is None:
                threshold = (
                    cfg.ml_threshold
                    if r.source is DetectionSource.ML
                    else cfg.pattern_threshold
                )
            if r.score < threshold:
                continue
            if not cfg.is_enabled(r.sde_id):
                continue
            out.append(
                Finding(
                    sde_id=r.sde_id,
                    mask=cfg.mask_for(r.sde_id),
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
