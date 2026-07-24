"""Thin wrapper over the HF fast tokenizer for GLiNER pretokenized input."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


class GlinerTokenizer:
    """Pretokenized encoding + per-word token counting.

    The underlying tokenizer uses Metaspace with ``prepend_scheme="always"``,
    so a word's subtoken count is position-independent — counts computed once
    are valid in any window (verified in scripts/spike_onnx_io.py).
    """

    def __init__(self, tokenizer_path: Path) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_path))
        self._tok.no_truncation()
        self._tok.no_padding()

    def encode(self, words: Sequence[str]):
        """Encode a pretokenized word sequence WITH [CLS]/[SEP]."""
        return self._tok.encode(list(words), is_pretokenized=True)

    def count_tokens_per_word(self, words: Sequence[str]) -> list[int]:
        """Subtoken count for each word (no special tokens), one pass."""
        if not words:
            return []
        enc = self._tok.encode(list(words), is_pretokenized=True, add_special_tokens=False)
        counts = [0] * len(words)
        for wid in enc.word_ids:
            if wid is not None:
                counts[wid] += 1
        return counts

    def count_total(self, words: Sequence[str]) -> int:
        enc = self._tok.encode(list(words), is_pretokenized=True, add_special_tokens=False)
        return len(enc.ids)
