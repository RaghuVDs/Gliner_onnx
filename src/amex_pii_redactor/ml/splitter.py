"""Word splitting with GLiNER whitespace-splitter parity.

The model was trained on GLiNER's ``WhitespaceTokenSplitter``; character
spans produced by decoding inherit these word boundaries, so the regex must
match GLiNER's exactly: word characters (with internal - or _ joins) or any
single non-space symbol.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: int  # char offset in the normalized doc
    end: int


def split_words(text: str) -> list[Word]:
    return [Word(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
