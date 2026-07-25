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
            per_window = [self._run_window(w, words, norm) for w in windows]
        else:
            pool = self._pool()
            per_window = list(
                pool.map(lambda w: self._run_window(w, words, norm), windows)
            )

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
    ) -> list[RawFinding]:
        """Score one window. Pure: no shared state, safe to run concurrently."""
        w_start, w_end = window
        inputs = build_batch_inputs(
            self._tokenizer, [[w.text for w in words[w_start:w_end]]], self._labels
        )
        (logits,) = self._get_session().run(None, inputs)
        out: list[RawFinding] = []
        for s, e_incl, cls, prob in decode_logits(
            logits[0], w_end - w_start, self._thresholds
        ):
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
        return out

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
