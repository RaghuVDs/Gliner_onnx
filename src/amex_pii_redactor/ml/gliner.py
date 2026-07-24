"""GlinerOnnxModel: the full text -> RawFinding ML pipeline."""
from __future__ import annotations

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

_RUN_BATCH = 8  # windows per session.run call


class GlinerOnnxModel:
    def __init__(self, config: RedactorConfig) -> None:
        self.config = config
        self._onnx_path, tok_path = resolve_model_files(config)
        self._tokenizer = GlinerTokenizer(tok_path)
        self._session = None  # lazy: first predict pays the load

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
            for s, e in chunk_words(counts, self._budget, self.config.chunk_overlap_words)
            # a single word larger than the whole budget is an unsplittable
            # blob (base64 etc.) — the model cannot span it; skip
            if sum(counts[s:e]) <= self._budget
        ]
        if not windows:
            return []

        best: dict[tuple[str, int, int], RawFinding] = {}
        for i in range(0, len(windows), _RUN_BATCH):
            batch = windows[i:i + _RUN_BATCH]
            self._run_batch(batch, words, norm, best)
        return list(best.values())

    # ------------------------------------------------------------------

    def _run_batch(
        self,
        batch: list[tuple[int, int]],
        words,
        norm: NormalizedText,
        best: dict[tuple[str, int, int], RawFinding],
    ) -> None:
        inputs = build_batch_inputs(
            self._tokenizer, [[w.text for w in words[s:e]] for s, e in batch], self._labels
        )
        (logits,) = self._get_session().run(None, inputs)
        for row, (w_start, w_end) in enumerate(batch):
            num_words = w_end - w_start
            for s, e_incl, cls, prob in decode_logits(
                logits[row], num_words, self._thresholds
            ):
                g_start = words[w_start + s].start
                g_end = words[w_start + e_incl].end
                o_start, o_end = norm.to_original(g_start, g_end)
                sde_id = self._sde_ids[cls]
                key = (sde_id, o_start, o_end)
                cur = best.get(key)
                if cur is None or prob > cur.score:
                    best[key] = RawFinding(
                        sde_id=sde_id,
                        start=o_start,
                        end=o_end,
                        score=prob,
                        source=DetectionSource.ML,
                    )

    def _get_session(self):
        if self._session is None:
            self._session = create_session(self._onnx_path, self.config)
        return self._session
