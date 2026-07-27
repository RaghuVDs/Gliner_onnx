"""The Redactor facade: normalize -> scan -> (ML) -> resolve -> mask."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # typing.Self needs 3.11+; annotations are lazy (PEP 563)
    from typing import Self

    from .adapters.driver import FileRedactionResult
    from .adapters.options import RedactOptions
    from .parallel import LazyPool

from .cache import CacheStats, FindingCache, config_fingerprint, make_key
from .catalog.registry import SDE_REGISTRY
from .config import RedactorConfig
from .cores import CoreBudget
from .errors import ConfigError
from .masking import MaskPolicy, build_redacted
from .normalize import NormalizedText, deobfuscate, dictate, normalize
from .propagate import propagate as propagate_values
from .propagate import restated as restated_values
from .readback import readback as readback_values
from .recognizers import DEOBF_VIEW, DICTATION_VIEW, STD_VIEW, build_recognizers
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
        # Dictation runs for a recognizer that reads its view *or* whenever the
        # de-obfuscated view is wanted, because that view is derived from this
        # one: `e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m` is only an
        # address once both rewrites have run, and neither reaches it alone.
        #
        # Propagation is the third reader, and the only one with no recognizer
        # behind it: `restated` looks for an already-identified value spelled
        # out letter by letter, which exists only in this view. It is listed
        # here rather than left to fall out of the other two, because a config
        # with de-obfuscation off would otherwise silently lose it.
        self._needs_dictation = self.config.dictation and (
            self._needs_deobf
            or self.config.propagate
            or any(DICTATION_VIEW in r.views for r in self._recognizers)
        )
        self._policy = self._sde_policy()
        self._ml = None            # lazy GlinerOnnxModel
        self._ml_executor: ThreadPoolExecutor | None = None
        self._pool: LazyPool | None = None  # lazy process pool (batch API)
        # Fingerprinted once: the config is frozen, and re-digesting every
        # field on every call would cost more than the lookup it guards.
        self._fingerprint = config_fingerprint(self.config)
        self._cache = (
            FindingCache(self.config.result_cache) if self.config.result_cache else None
        )

    # ------------------------------------------------------------- lifecycle

    def close(self) -> None:
        """Release the ML session, thread executor, process pool and cache."""
        if self._cache is not None:
            self._cache.clear()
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
        return self._detect(self._build_views(text), text, ambient or NO_AMBIENT)

    def _detect(
        self,
        views: Mapping[str, NormalizedText],
        text: str,
        ambient: AmbientContext,
    ) -> list[Finding]:
        """:meth:`detect` over views the caller has already built.

        Split out for :meth:`_resolved`, which needs the dictation view again
        after resolution — propagation looks for a spelled-out restatement of
        what was found, and that view is the only place one is legible.
        Rebuilding it there would repeat a full normalization pass per
        ``analyze`` call, which on the tabular path is once per cell.
        """
        scan = ScanInput(views, ambient)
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

        Served from :attr:`cache_stats`' cache when ``result_cache`` is set and
        the same text has been analyzed under the same ambient context and
        config. A fresh list is returned every time, so a caller that sorts or
        trims the result cannot corrupt the next hit.
        """
        cache = self._cache
        # `enabled` is checked before the key is built, not after: once the
        # cache has switched itself off, hashing the text would be the entire
        # remaining cost of a cache that is no longer doing anything.
        if cache is None or not cache.enabled:
            return self._resolved(text, ambient)
        key = make_key(text, ambient or NO_AMBIENT, self._fingerprint)
        hit = cache.get(key)
        if hit is not None:
            return list(hit)
        findings = self._resolved(text, ambient)
        cache.put(key, tuple(findings))
        return findings

    def _resolved(
        self, text: str, ambient: AmbientContext | None
    ) -> list[Finding]:
        """Detect, resolve, then claim every other occurrence of what was found.

        Propagation runs *after* resolution so it sees the winning label for a
        span rather than every candidate for it, and its output is re-resolved
        because a propagated span can overlap one a detector found later.

        Three passes, in this order, each handed everything the ones before it
        claimed so that no occurrence is claimed twice. The first takes every
        plain-text repeat of a found value. The second takes every *spelled*
        restatement — `E-L-E-A-N-O-R` — which is legible only in the dictation
        view. The third takes every *dictated* one — `Capital T, r, zero` —
        which is legible in no view at all, because reading it needs characters
        the source does not contain and a view may not invent one.
        """
        if not text:
            return []
        context = ambient or NO_AMBIENT
        views = self._build_views(text)
        found = resolve_overlaps(self._detect(views, text, context))
        if not self.config.propagate:
            return found
        extra = propagate_values(text, found, ambient=context)
        dictation = views.get(DICTATION_VIEW)
        if dictation is not None:
            extra += restated_values(dictation, found + extra, ambient=context)
        if self.config.dictation:
            extra += readback_values(text, found + extra, ambient=context)
        return resolve_overlaps(found + extra) if extra else found

    def redact(
        self,
        text: str,
        *,
        ambient: AmbientContext | None = None,
        mask: MaskPolicy | str | None = None,
    ) -> RedactionResult:
        """Redact ``text``, replacing every finding with its mask token.

        ``mask`` renders *this call* — a :class:`MaskPolicy`, a mode name
        (``"fill"``), or a ``"module:qualname"`` callable. It beats
        ``config.mask``, because a policy named at the call site is more
        specific than one named when the Redactor was built. ``None`` uses the
        config policy, so every call written before this parameter existed
        renders byte for byte as it did.

        Detection is untouched: ``analyze`` runs first and the result cache is
        keyed on the config, not on how the answer will be drawn. Two calls
        with two masks over the same text therefore share one scan.
        """
        findings = self.analyze(text, ambient=ambient)
        redacted = build_redacted(text, findings, self._mask_policy(mask))
        return RedactionResult(
            redacted_text=redacted,
            findings=tuple(findings),
            original_length=len(text),
        )

    def _mask_policy(self, mask: MaskPolicy | str | None) -> MaskPolicy:
        """Resolve a per-call ``mask`` against the config's.

        The ``None`` and ``MaskPolicy`` cases are answered here so the default
        path costs one identity test: ``adapters.route`` pulls in the adapter
        registry, and importing it to render a placeholder would make every
        text redaction pay for the file machinery.
        """
        if mask is None:
            return self.config.mask_policy
        if isinstance(mask, MaskPolicy):
            return mask
        from .adapters.route import build_mask_policy

        resolved = build_mask_policy(mask)
        assert resolved is not None  # only mask=None returns None
        return resolved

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

    def redact_dataframe(
        self,
        frame,
        *,
        options: RedactOptions | None = None,
    ) -> FileRedactionResult:
        """Redact an in-memory pandas ``DataFrame``.

        The redacted frame is ``result.redacted_frame``; the input is never
        modified. Every column is scanned by its rendered value — an account
        number held as ``int64`` is still an account number — and the column
        name supplies the ambient context that makes a bare digit run
        recognisable at all. See :mod:`adapters.dataframe` for what happens to
        a column whose dtype cannot hold a mask.
        """
        from .adapters.options import RedactOptions as _Options
        from .adapters.redact import redact_frame

        return redact_frame(self, frame, options=options or _Options())

    def redact_any(
        self,
        source,
        *,
        kind: str = "auto",
        filename: str | Path | None = None,
        output_path: str | Path | None = None,
        options: RedactOptions | None = None,
        media_type: str | None = None,
        mask: MaskPolicy | str | None = None,
        **mask_params: Any,
    ) -> FileRedactionResult:
        """Redact a path, bytes, a stream, a dataframe or text — the way in.

        The recommended entry point. It detects what it was handed and routes
        to the machinery above, refusing rather than guessing where the two
        readings of a `str` are both plausible; ``kind=`` is the override in
        either direction. See :mod:`adapters.route`.

        ``mask`` and its mode-specific keywords render this call and beat
        ``config.mask``; see :func:`adapters.route.redact_any`, which this
        forwards to unchanged.
        """
        from .adapters.options import RedactOptions as _Options
        from .adapters.route import redact_any as _redact_any

        return _redact_any(
            self,
            source,
            kind=kind,
            filename=filename,
            output_path=output_path,
            options=options or _Options(),
            media_type=media_type,
            mask=mask,
            **mask_params,
        )

    # ------------------------------------------------------------- internals

    @property
    def core_budget(self) -> CoreBudget:
        """The resolved parallelism budget, as the findings report records it."""
        return self._budget

    @property
    def cache_stats(self) -> CacheStats | None:
        """Result-cache hits, misses and size; ``None`` when the cache is off.

        Reported rather than inferred, because a cache whose hit rate nobody
        measured is a memory cost with an assumed benefit.
        """
        return self._cache.stats if self._cache is not None else None

    def clear_cache(self) -> None:
        """Drop every cached result. Safe at any time; a no-op when off."""
        if self._cache is not None:
            self._cache.clear()

    def _build_views(self, text: str) -> Mapping[str, NormalizedText]:
        """The views to scan: standard, then each rewrite that changed anything.

        The rewrites **chain** — de-obfuscation is derived from the dictation
        view rather than from the standard one — because the two constructs
        occur in the same breath and each leaves the other's input unreadable.

        Identity comparison throughout: a rewrite that matched nothing returns
        the view it was handed, so scanning it would repeat every pass to reach
        exactly the same spans (which the recognizer's own dedup then
        collapses). Omitting it is safe because a recognizer that reads a
        derived view must also read the standard one — enforced in
        PatternRecognizer. It is also what makes this feature provably inert on
        text that contains no dictated construct: `base is std`, and every view
        below is the one that was built before.
        """
        std = normalize(text)
        views: dict[str, NormalizedText] = {STD_VIEW: std}
        base = std
        if self._needs_dictation:
            base = dictate(std)
            if base is not std:
                views[DICTATION_VIEW] = base
        if self._needs_deobf:
            deobf = deobfuscate(base)
            if deobf is not base:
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
