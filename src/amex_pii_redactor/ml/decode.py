"""Decoding GLiNER span logits into non-overlapping word spans."""
from __future__ import annotations

from bisect import bisect_left, insort

import numpy as np


def decode_logits(
    logits: np.ndarray,
    num_words: int,
    thresholds: np.ndarray,
) -> list[tuple[int, int, int, float]]:
    """Decode one row of logits.

    ``logits``: [num_words_padded, max_width, C]; ``thresholds``: per-class
    vector [C]. Returns (start_word, end_word_inclusive, class_idx, prob)
    for a greedy flat-NER selection (no overlapping spans, highest
    probability first).
    """
    if num_words <= 0:
        return []
    window = logits[:num_words]
    probs = 1.0 / (1.0 + np.exp(-window))
    cand = np.argwhere(probs >= thresholds)  # (i, w, c) rows
    if cand.size == 0:
        return []
    i_idx, w_idx, c_idx = cand[:, 0], cand[:, 1], cand[:, 2]
    valid = i_idx + w_idx < num_words
    if not valid.any():
        return []
    i_idx, w_idx, c_idx = i_idx[valid], w_idx[valid], c_idx[valid]
    scores = probs[i_idx, w_idx, c_idx]
    order = np.argsort(-scores)

    selected: list[tuple[int, int, int, float]] = []
    starts: list[int] = []          # sorted starts of accepted spans
    ends_by_start: dict[int, int] = {}
    for k in order:
        s = int(i_idx[k])
        e = int(i_idx[k] + w_idx[k])  # inclusive
        j = bisect_left(starts, e + 1)
        overlaps = False
        if j > 0 and ends_by_start[starts[j - 1]] >= s:
            overlaps = True
        if overlaps:
            continue
        insort(starts, s)
        ends_by_start[s] = e
        selected.append((s, e, int(c_idx[k]), float(scores[k])))
    return selected
