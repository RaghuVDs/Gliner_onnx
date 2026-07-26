"""GlinerOnnxModel: the full text -> RawFinding ML pipeline.

Windows are evaluated **concurrently, one per ``session.run``**, with a single
ORT thread each. Both halves of that come from measurement (see
`docs/performance.md`): threads inside one window return 3.1x for 24x the
threads, while independent windows scale nearly linearly up to the memory-bus
saturation point. `CoreBudget` decides how many run at once; this module only
spends what it is given.
"""
from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import RedactorConfig
from ..normalize import NormalizedText
from ..recognizers.base import RawFinding
from ..result import DetectionSource
from .chunking import chunk_words
from .decode import decode_logits
from .labels import ML_DEFAULT_THRESHOLDS, ML_LABELS
from .prompt import MAX_SEQ_LEN, build_batch_inputs, build_prompt
from .session import create_session, resolve_model_files
from .splitter import split_words
from .tokenizer import GlinerTokenizer


class GlinerOnnxModel:
    def __init__(self, config: RedactorConfig) -> None:
        self.config = config
        self._onnx_path, tok_path = resolve_model_files(config)
        self._tokenizer = GlinerTokenizer(tok_path)
        self._session = None  # lazy: first predict pays the load
        self._session_lock = threading.Lock()
        self._concurrency = config.core_budget().ml_concurrency
        self._executor: ThreadPoolExecutor | None = None

        pairs = [(lbl, sde) for lbl, sde in ML_LABELS.items() if config.is_enabled(sde)]
        self._labels = [lbl for lbl, _ in pairs]
        self._sde_ids = [sde for _, sde in pairs]
        self._thresholds = np.array(
            [
                config.per_label_thresholds.get(
                    sde, ML_DEFAULT_THRESHOLDS.get(sde, config.ml_threshold)
                )
                for sde in self._sde_ids
            ],
            dtype=np.float32,
        )
        if self._labels:
            prompt_cost = self._tokenizer.count_total(build_prompt(self._labels))
        else:
            prompt_cost = 0
        # [CLS]/[SEP] cost 2; keep the window inside the encoder's 512 cap
        self._budget = min(config.max_chunk_tokens, MAX_SEQ_LEN - 2 - prompt_cost)
        if self._budget < 16 and self._labels:
            raise ValueError(
                f"label prompt consumes too much of the {MAX_SEQ_LEN}-token "
                f"window (budget left: {self._budget})"
            )

    # ------------------------------------------------------------------

    def predict(self, norm: NormalizedText) -> list[RawFinding]:
        """Detect ML-scoped SDEs in a normalized doc; original offsets out."""
        if not self._labels or not norm.text:
            return []
        words = split_words(norm.text)
        if not words:
            return []
        counts = self._tokenizer.count_tokens_per_word([w.text for w in words])
        windows = [
            (s, e)
            for s, e in chunk_words(
                counts,
                self._budget,
                self.config.chunk_overlap_words,
                self.config.max_chunk_words,
            )
            # a single word larger than the whole budget is an unsplittable
            # blob (base64 etc.) — the model cannot span it; skip
            if sum(counts[s:e]) <= self._budget
        ]
        if not windows:
            return []

        if len(windows) == 1 or self._concurrency == 1:
            results = [self._run_window(w, words, norm) for w in windows]
        else:
            pool = self._pool()
            results = list(
                pool.map(lambda w: self._run_window(w, words, norm), windows)
            )
        per_window = [found for found, _ in results]

        if self.config.rescore_floor < 1.0:
            near = _best_near_misses(
                [n for _, misses in results for n in misses],
                limit=self.config.rescore_limit,
            )
            if near:
                per_window.append(self._rescore(near, words, norm))

        # Merged in window order, never as threads finish: overlapping windows
        # can score the same span twice, and "highest score wins, first window
        # breaks the tie" must not depend on scheduling.
        best: dict[tuple[str, int, int], RawFinding] = {}
        for findings in per_window:
            for f in findings:
                key = (f.sde_id, f.start, f.end)
                cur = best.get(key)
                if cur is None or f.score > cur.score:
                    best[key] = f
        return list(best.values())

    def close(self) -> None:
        """Release the window executor. The session is dropped with the model."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    # ------------------------------------------------------------------

    def _run_window(
        self, window: tuple[int, int], words, norm: NormalizedText
    ) -> tuple[list[RawFinding], list[tuple[int, int, int, float]]]:
        """Score one window; return its findings and its near-misses.

        Near-misses are spans that cleared ``rescore_floor`` but not their
        label's threshold. They are word indices rather than findings because
        :meth:`_rescore` needs to re-cut around them, and a finding has already
        forgotten where it came from.
        """
        w_start, w_end = window
        inputs = build_batch_inputs(
            self._tokenizer, [[w.text for w in words[w_start:w_end]]], self._labels
        )
        (logits,) = self._get_session().run(None, inputs)
        out: list[RawFinding] = []
        near: list[tuple[int, int, int, float]] = []
        floor = self._thresholds * self.config.rescore_floor
        for s, e_incl, cls, prob in decode_logits(logits[0], w_end - w_start, floor):
            if prob < self._thresholds[cls]:
                near.append((w_start + s, w_start + e_incl, cls, prob))
                continue
            g_start = words[w_start + s].start
            g_end = words[w_start + e_incl].end
            o_start, o_end = norm.to_original(g_start, g_end)
            out.append(
                RawFinding(
                    sde_id=self._sde_ids[cls],
                    start=o_start,
                    end=o_end,
                    score=prob,
                    source=DetectionSource.ML,
                )
            )
        return out, near

    def _rescore(
        self,
        near: Sequence[tuple[int, int, int, float]],
        words,
        norm: NormalizedText,
    ) -> list[RawFinding]:
        """Re-examine near-misses in a tight window around each one.

        A span's score depends on the window it was cut into, and a long window
        dilutes it: the same person name measured 0.246-0.274 inside a 5.5 KB
        transcript and 0.341-0.510 when re-scored with a few words either side.
        The information was there; the context buried it.

        This pass can only *add* findings -- a near-miss that fails again is
        simply dropped -- which is what makes it safe where re-chunking the
        primary pass is not. Every rejected optimization in
        `docs/performance.md` failed because it changed which spans a detector
        saw; this one changes nothing about the primary pass and re-examines
        only what that pass already declined.
        """
        pad = self.config.rescore_window
        out: list[RawFinding] = []
        for start, end_incl, cls, _prob in near:
            # Two window sizes, and the span has to clear its threshold in
            # both. A tight window inflates *every* score, not only the real
            # ones -- accepting on a single narrow re-score took multiwindow
            # precision from 0.794 to 0.512. Noise that only survives one
            # framing is noise; a name survives both.
            scores = [
                self._score_span(words, start, end_incl, cls, width)
                for width in (pad, pad * 3)
            ]
            if any(sc < self._thresholds[cls] for sc in scores):
                continue
            o_start, o_end = norm.to_original(words[start].start, words[end_incl].end)
            out.append(
                RawFinding(
                    sde_id=self._sde_ids[cls],
                    start=o_start,
                    end=o_end,
                    score=min(scores),
                    source=DetectionSource.ML,
                )
            )
        return out

    def _score_span(self, words, start: int, end_incl: int, cls: int, pad: int) -> float:
        """This exact span's score with ``pad`` words of context either side."""
        lo = max(0, start - pad)
        hi = min(len(words), end_incl + 1 + pad)
        inputs = build_batch_inputs(
            self._tokenizer, [[w.text for w in words[lo:hi]]], self._labels
        )
        (logits,) = self._get_session().run(None, inputs)
        want = (start - lo, end_incl - lo, cls)
        floor = self._thresholds * 0.0
        for s, e_incl, got_cls, prob in decode_logits(logits[0], hi - lo, floor):
            if (s, e_incl, got_cls) == want:
                return float(prob)
        return 0.0

    def _pool(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._concurrency, thread_name_prefix="amex-pii-window"
            )
        return self._executor

    def _get_session(self):
        # Double-checked under a lock: concurrent windows would otherwise each
        # build a 197 MB session on the first predict.
        if self._session is None:
            with self._session_lock:
                if self._session is None:
                    self._session = create_session(self._onnx_path, self.config)
        return self._session


def _best_near_misses(
    misses: Sequence[tuple[int, int, int, float]], *, limit: int
) -> list[tuple[int, int, int, float]]:
    """The near-misses worth a second inference, strongest first.

    Deduplicated by span and label, because overlapping windows propose the
    same near-miss repeatedly, and capped so that a pathological document
    cannot turn one pass into thousands. The cap is on the *strongest*
    candidates rather than the first ones found, so truncation drops what was
    least likely to survive re-scoring anyway.
    """
    best: dict[tuple[int, int, int], float] = {}
    for start, end_incl, cls, prob in misses:
        key = (start, end_incl, cls)
        if prob > best.get(key, 0.0):
            best[key] = prob
    ranked = sorted(best.items(), key=lambda kv: -kv[1])[:limit]
    return [(s, e, c, p) for (s, e, c), p in ranked]
