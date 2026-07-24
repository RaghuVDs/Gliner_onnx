"""Step-0 spike: validate GLiNER ONNX input semantics against the real model.

Hand-builds the 6 ONNX inputs (input_ids, attention_mask, words_mask,
text_lengths, span_idx, span_mask) for a toy sentence, runs the session, and
decodes logits. Tries words_mask variants (sequential 1-based vs binary) so we
can confirm which convention the export expects before writing library code.

Run: ~/.venvs/gliner_onnx/bin/python scripts/spike_onnx_io.py
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).resolve().parent.parent / "gliner-pii-base"
MAX_WIDTH = 12

WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")

TEXT = (
    "My name is John Smith and my email is john.smith@example.com "
    "and I live at 221 Baker Street, London."
)
LABELS = ["person name", "email address", "street address"]
THRESHOLD = 0.3


def split_words(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def build_inputs(
    tok: Tokenizer,
    words: list[str],
    labels: list[str],
    words_mask_mode: str,
) -> dict[str, np.ndarray]:
    prompt: list[str] = []
    for lbl in labels:
        prompt.append("<<ENT>>")
        prompt.append(lbl)
    prompt.append("<<SEP>>")
    prompt_len = len(prompt)

    enc = tok.encode(prompt + words, is_pretokenized=True)
    ids = enc.ids
    word_ids = enc.word_ids

    L = len(ids)
    W = len(words)

    words_mask = np.zeros((1, L), dtype=np.int64)
    prev = None
    count = 0
    for t, wid in enumerate(word_ids):
        if wid is not None and wid != prev and wid >= prompt_len:
            count += 1
            words_mask[0, t] = count if words_mask_mode == "sequential" else 1
        prev = wid

    span_idx = np.zeros((1, W * MAX_WIDTH, 2), dtype=np.int64)
    span_mask = np.zeros((1, W * MAX_WIDTH), dtype=bool)
    for i in range(W):
        for w in range(MAX_WIDTH):
            k = i * MAX_WIDTH + w
            if i + w < W:
                span_idx[0, k] = (i, i + w)
                span_mask[0, k] = True

    return {
        "input_ids": np.array([ids], dtype=np.int64),
        "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        "words_mask": words_mask,
        "text_lengths": np.array([[W]], dtype=np.int64),
        "span_idx": span_idx,
        "span_mask": span_mask,
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def decode(
    logits: np.ndarray,
    words: list[tuple[str, int, int]],
    labels: list[str],
    threshold: float,
) -> list[tuple[str, str, float]]:
    W = len(words)
    probs = sigmoid(logits[0])  # expected [num_words(padded), max_width, C]
    out = []
    for i, w, c in np.argwhere(probs >= threshold):
        if i + w >= W:
            continue
        start, end = words[i][1], words[i + w][2]
        out.append((TEXT[start:end], labels[c], float(probs[i, w, c])))
    out.sort(key=lambda x: -x[2])
    return out


def main() -> None:
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    t1 = time.perf_counter()
    print(f"tokenizer load: {t1 - t0:.2f}s")

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(MODEL_DIR / "onnx" / "model_quint8.onnx"),
        so,
        providers=["CPUExecutionProvider"],
    )
    t2 = time.perf_counter()
    print(f"session load: {t2 - t1:.2f}s")

    print("\nmodel inputs:")
    for i in sess.get_inputs():
        print(f"  {i.name}: {i.type} {i.shape}")
    print("model outputs:")
    for o in sess.get_outputs():
        print(f"  {o.name}: {o.type} {o.shape}")

    words3 = split_words(TEXT)
    words = [w[0] for w in words3]
    print(f"\nwords ({len(words)}): {words}")

    # sanity: added tokens must encode to single ids
    probe = tok.encode(["<<ENT>>", "person name", "<<SEP>>"], is_pretokenized=True)
    print(f"probe ids: {probe.ids}")
    print(f"probe tokens: {probe.tokens}")
    print(f"probe word_ids: {probe.word_ids}")

    for mode in ("sequential", "binary"):
        inputs = build_inputs(tok, words, LABELS, mode)
        # cast span_mask to declared dtype if needed
        for inp in sess.get_inputs():
            if inp.name == "span_mask" and "bool" not in inp.type:
                inputs["span_mask"] = inputs["span_mask"].astype(np.int64)
        t3 = time.perf_counter()
        (logits,) = sess.run(None, inputs)
        t4 = time.perf_counter()
        print(f"\n=== words_mask mode: {mode} ===")
        print(f"logits shape: {logits.shape}, run: {(t4 - t3) * 1000:.0f}ms")
        ents = decode(logits, words3, LABELS, THRESHOLD)
        for text, label, score in ents[:10]:
            print(f"  {score:.3f}  {label:16s} {text!r}")
        if not ents:
            print("  (no entities above threshold)")


if __name__ == "__main__":
    main()
