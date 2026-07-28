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
from .chunking import boundary_words, chunk_words
from .decode import decode_logits
from .labels import ML_DEFAULT_THRESHOLDS, ML_LABELS
from .prompt import MAX_SEQ_LEN, build_batch_inputs, build_prompt
from .session import create_session, resolve_model_files
from .spelled import fold_spelled_runs
from .splitter import Word, split_words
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
        per_window = self._score(words, norm)

        # ... and again with every spelled-out run rejoined, because
        # `E-L-E-A-N-O-R` is a shape the model never saw. Additive on purpose:
        # scored *instead* of the raw form the rejoin loses three surnames in
        # 120 that the raw form finds, so this pass may only add. See
        # :mod:`.spelled` for the whole measurement, and for why rejoining
        # words is not the same thing as reading a rewritten view.
        #
        # Identity, exactly as `_build_views` uses it: a document with no
        # spelled run in it gets the list it already had and pays for no second
        # inference at all.
        #
        # Its output is then narrowed to the runs themselves. Rejoining a run
        # shortens it, which moves every window edge after it, and a span
        # re-scored at a different framing is exactly what
        # `RedactorConfig.rescore_floor` documents as a measured precision loss
        # -- 71 false positives to 197 for no recall gain. Keeping only spans
        # that touch a rejoined run is what stops this pass becoming that one by
        # accident: everything else in the window is character-for-character the
        # text the first pass already scored.
        if self.config.dictation:
            folded, at = fold_spelled_runs(words, norm.text)
            if folded is not words:
                runs = [norm.to_original(folded[i].start, folded[i].end) for i in at]
                per_window += [
                    [f for f in found if _touches(f, runs)]
                    for found in self._score(folded, norm, touching=at)
                ]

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

    def _score(
        self,
        words: Sequence[Word],
        norm: NormalizedText,
        *,
        touching: tuple[int, ...] | None = None,
    ) -> list[list[RawFinding]]:
        """Window, run and (optionally) re-score one word list.

        ``touching`` restricts the pass to windows containing at least one of
        those word indices. It is how the rejoined pass stays about rejoined
        runs: a window holding none of them differs from the first pass only in
        where its edges fell, and accepting spans that survive a second framing
        is precisely what ``RedactorConfig.rescore_floor`` documents as a
        measured precision loss rather than a recall win.
        """
        counts = self._tokenizer.count_tokens_per_word([w.text for w in words])
        windows = [
            (s, e)
            for s, e in chunk_words(
                counts,
                self._budget,
                self.config.chunk_overlap_words,
                self.config.max_chunk_words,
                boundaries=self._boundaries(words, norm.text),
                snap_words=self.config.chunk_snap_words,
            )
            # a single word larger than the whole budget is an unsplittable
            # blob (base64 etc.) — the model cannot span it; skip
            if sum(counts[s:e]) <= self._budget
            and (touching is None or any(s <= i < e for i in touching))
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
                per_window.append(self._rescore(near, counts, words, norm))
        return per_window

    def _boundaries(self, words: Sequence[Word], text: str) -> frozenset[int] | None:
        """Sentence/paragraph starts for the snapping strategies, or ``None``.

        ``None`` when no strategy is configured, so the chunker takes the
        unsnapped path and pays nothing for a feature nobody asked for.
        """
        if self.config.chunk_snap is None or self.config.chunk_snap_words <= 0:
            return None
        return boundary_words(
            words, text, paragraphs_only=self.config.chunk_snap == "paragraph"
        )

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
        counts: Sequence[int],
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
                self._score_span(words, counts, start, end_incl, cls, width)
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

    def _context_window(
        self, counts: Sequence[int], start: int, end_incl: int, pad: int
    ) -> tuple[int, int]:
        """``pad`` words either side of the span, clipped to the token budget.

        ``pad`` is a count of *words*, and words-per-token swings by an order of
        magnitude between prose and GUID-shaped column data — the same reason
        :func:`~.chunking.chunk_words` is bounded by tokens as well as words.
        Padding by words alone builds windows the encoder rejects: 24 words of
        one GUID per line is 1020 tokens against a 512 limit, and
        ``build_batch_inputs`` raises. That is a crash on the packed-adapter
        path, reachable from any ``rescore_floor`` below 1.0.

        Context is shed from whichever side currently carries more, so the span
        stays as centred as the budget allows. On text dense enough for the
        clipping to bite, the two widths :meth:`_rescore` asks for can collapse
        to the same window; the agreement check then compares a framing with
        itself, which is weaker than on prose but still no worse than the
        single-framing behaviour this pass had before it was widened.
        """
        lo = max(0, start - pad)
        hi = min(len(counts), end_incl + 1 + pad)
        total = sum(counts[lo:hi])
        while total > self._budget and (lo < start or hi > end_incl + 1):
            if start - lo >= hi - (end_incl + 1) and lo < start:
                total -= counts[lo]
                lo += 1
            else:
                total -= counts[hi - 1]
                hi -= 1
        return lo, hi

    def _score_span(
        self, words, counts: Sequence[int], start: int, end_incl: int, cls: int, pad: int
    ) -> float:
        """This exact span's score with ``pad`` words of context either side."""
        lo, hi = self._context_window(counts, start, end_incl, pad)
        if sum(counts[lo:hi]) > self._budget:
            # the bare span alone overruns the encoder; it cannot be re-scored
            return 0.0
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


def _touches(finding: RawFinding, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether ``finding`` overlaps any of ``spans`` (original coordinates)."""
    return any(finding.start < end and finding.end > start for start, end in spans)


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
