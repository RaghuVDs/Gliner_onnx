"""Assembly of the six GLiNER ONNX input tensors.

Semantics validated against the real model in scripts/spike_onnx_io.py:

- sequence = [CLS] <<ENT>> label1 <<ENT>> label2 ... <<SEP>>' words... [SEP]
  (labels are single pretokenized items; ``<<SEP>>'`` is the GLiNER separator
  token 128002, distinct from the encoder's [SEP])
- ``words_mask``: sequential 1-based word index on the FIRST subtoken of each
  text word; 0 on prompt tokens, continuations, and specials
- ``text_lengths``: word count per row, shape [B, 1]
- ``span_idx``: (start_word, end_word_inclusive) pairs for all widths < 12
- ``span_mask``: bool validity of each span row
- output logits: [B, num_words, max_width, num_classes]
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MAX_WIDTH = 12
MAX_SEQ_LEN = 512


def build_prompt(labels: Sequence[str]) -> list[str]:
    prompt: list[str] = []
    for lbl in labels:
        prompt.append("<<ENT>>")
        prompt.append(lbl)
    prompt.append("<<SEP>>")
    return prompt


def build_batch_inputs(
    tokenizer,
    windows: Sequence[Sequence[str]],
    labels: Sequence[str],
    max_width: int = MAX_WIDTH,
) -> dict[str, np.ndarray]:
    """Build padded batch tensors for one or more word windows."""
    prompt = build_prompt(labels)
    prompt_len = len(prompt)

    encodings = [tokenizer.encode(prompt + list(w)) for w in windows]
    B = len(encodings)
    L = max(len(e.ids) for e in encodings)
    if L > MAX_SEQ_LEN:
        raise ValueError(
            f"window of {L} tokens exceeds encoder limit {MAX_SEQ_LEN}; "
            "chunking budget miscomputed"
        )
    word_counts = [len(w) for w in windows]
    W = max(word_counts) if word_counts else 0
    S = W * max_width

    input_ids = np.zeros((B, L), dtype=np.int64)
    attention_mask = np.zeros((B, L), dtype=np.int64)
    words_mask = np.zeros((B, L), dtype=np.int64)
    text_lengths = np.zeros((B, 1), dtype=np.int64)
    span_idx = np.zeros((B, S, 2), dtype=np.int64)
    span_mask = np.zeros((B, S), dtype=bool)

    for b, enc in enumerate(encodings):
        ids = enc.ids
        n = len(ids)
        input_ids[b, :n] = ids
        attention_mask[b, :n] = 1
        prev = None
        count = 0
        for t, wid in enumerate(enc.word_ids):
            if wid is not None and wid != prev and wid >= prompt_len:
                count += 1
                words_mask[b, t] = count
            prev = wid
        wc = word_counts[b]
        text_lengths[b, 0] = wc
        for i in range(wc):
            base = i * max_width
            hi = min(max_width, wc - i)
            for w in range(hi):
                span_idx[b, base + w, 0] = i
                span_idx[b, base + w, 1] = i + w
            span_mask[b, base:base + hi] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "words_mask": words_mask,
        "text_lengths": text_lengths,
        "span_idx": span_idx,
        "span_mask": span_mask,
    }
