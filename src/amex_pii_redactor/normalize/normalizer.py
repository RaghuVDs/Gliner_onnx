"""Text normalization with exact char-offset mapping back to the original.

Detection always runs over a :class:`NormalizedText`; every finding's span is
translated back to original-text offsets via ``to_original`` before it leaves
the engine, so redaction never corrupts unrelated characters.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from re import Pattern

import numpy as np

from .confusables import CONFUSABLES, STRIP_CHARS

# Runs of characters that can pass through untouched with an identity mapping.
# ASCII except: nothing — plain ASCII never needs normalization.
_ASCII_RUN = re.compile(r"[\x00-\x7f]+")

#: A lower-to-upper transition, i.e. a camelCase hump. Whether the document has
#: one at all decides which context matcher the recognizers use, so it is
#: computed once here rather than per candidate span.
_HUMP = re.compile(r"[a-z0-9][A-Z]")


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Normalized view of a text plus per-character origin mapping.

    ``to_orig_start[i]`` / ``to_orig_end[i]`` give the half-open original-text
    span that produced normalized character ``i``. Both arrays have
    ``len(text)`` entries.
    """

    original: str
    text: str
    text_lower: str
    to_orig_start: np.ndarray
    to_orig_end: np.ndarray
    has_camel_hump: bool = False
    """Whether ``text`` contains any lowercase-to-uppercase transition.

    Field names arrive as `accountNumber` far more often than as
    `account number`, and matching those costs a case-insensitive search that
    plain prose should not pay for. One scan here answers it for the whole
    document; see :class:`recognizers.context.ContextMatcher`.
    """

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open span in normalized space to original offsets."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError(f"invalid normalized span [{start}, {end})")
        return int(self.to_orig_start[start]), int(self.to_orig_end[end - 1])

    def derive(self, rules: Iterable[tuple[Pattern[str], str]]) -> NormalizedText:
        """Build a further-rewritten view whose offsets compose with this one.

        Each rule replaces every regex match with a literal string; every
        emitted character maps back to the ORIGINAL span covered by the whole
        match. Used for the de-obfuscation view (``(at)`` -> ``@``).

        Returns ``self`` when no rule matched anything. Callers use identity to
        decide whether the derived view is worth scanning at all, and the
        alternative — an equal-but-distinct copy — costs a second full pass
        over the document for every recognizer that reads both views.
        """
        text = self.text
        starts = self.to_orig_start
        ends = self.to_orig_end
        changed = False
        for pat, repl in rules:
            matches = list(pat.finditer(text))
            if not matches:
                continue
            changed = True
            parts: list[str] = []
            s_chunks: list[np.ndarray] = []
            e_chunks: list[np.ndarray] = []
            last = 0
            for m in matches:
                ms, me = m.span()
                if ms > last:
                    parts.append(text[last:ms])
                    s_chunks.append(starts[last:ms])
                    e_chunks.append(ends[last:ms])
                if repl:
                    parts.append(repl)
                    k = len(repl)
                    s_chunks.append(np.full(k, starts[ms], dtype=np.int32))
                    e_chunks.append(np.full(k, ends[me - 1], dtype=np.int32))
                last = me
            if last < len(text):
                parts.append(text[last:])
                s_chunks.append(starts[last:])
                e_chunks.append(ends[last:])
            text = "".join(parts)
            starts = np.concatenate(s_chunks) if s_chunks else np.empty(0, dtype=np.int32)
            ends = np.concatenate(e_chunks) if e_chunks else np.empty(0, dtype=np.int32)
        if not changed:
            return self
        return NormalizedText(
            original=self.original,
            text=text,
            text_lower=_lower_preserve_len(text),
            to_orig_start=starts,
            to_orig_end=ends,
            has_camel_hump=_HUMP.search(text) is not None,
        )


def _lower_preserve_len(text: str) -> str:
    """Length-preserving lowercase (str.lower can change length, e.g. 'İ')."""
    lowered = text.lower()
    if len(lowered) == len(text):
        return lowered
    return "".join(c if len(low := c.lower()) != 1 else low for c in text)


def _normalize_char(ch: str) -> str:
    """Normalized replacement for one non-ASCII char ('' to drop it)."""
    if ch in STRIP_CHARS:
        return ""
    mapped = CONFUSABLES.get(ch)
    if mapped is not None:
        return mapped
    if unicodedata.category(ch) == "Cf":  # any other invisible format char
        return ""
    return unicodedata.normalize("NFKC", ch)


def normalize(text: str) -> NormalizedText:
    """Build the standard normalized view of ``text`` in one O(n) pass.

    ASCII runs (the overwhelmingly common case) are copied with a vectorized
    identity mapping; only non-ASCII characters take the per-char path.
    """
    n = len(text)
    if text.isascii():
        idx = np.arange(n, dtype=np.int32)
        return NormalizedText(
            original=text,
            text=text,
            text_lower=text.lower(),
            to_orig_start=idx,
            to_orig_end=idx + 1,
            has_camel_hump=_HUMP.search(text) is not None,
        )

    parts: list[str] = []
    s_chunks: list[np.ndarray] = []
    e_chunks: list[np.ndarray] = []
    pos = 0
    for m in _ASCII_RUN.finditer(text):
        ms, me = m.span()
        if ms > pos:
            _append_non_ascii(text, pos, ms, parts, s_chunks, e_chunks)
        parts.append(m.group())
        idx = np.arange(ms, me, dtype=np.int32)
        s_chunks.append(idx)
        e_chunks.append(idx + 1)
        pos = me
    if pos < n:
        _append_non_ascii(text, pos, n, parts, s_chunks, e_chunks)

    norm = "".join(parts)
    starts = np.concatenate(s_chunks) if s_chunks else np.empty(0, dtype=np.int32)
    ends = np.concatenate(e_chunks) if e_chunks else np.empty(0, dtype=np.int32)
    return NormalizedText(
        original=text,
        text=norm,
        text_lower=_lower_preserve_len(norm),
        to_orig_start=starts,
        to_orig_end=ends,
        has_camel_hump=_HUMP.search(norm) is not None,
    )


def _append_non_ascii(
    text: str,
    start: int,
    end: int,
    parts: list[str],
    s_chunks: list[np.ndarray],
    e_chunks: list[np.ndarray],
) -> None:
    chars: list[str] = []
    starts: list[int] = []
    for i in range(start, end):
        repl = _normalize_char(text[i])
        for c in repl:
            chars.append(c)
            starts.append(i)
    if not chars:
        return
    parts.append("".join(chars))
    s_arr = np.asarray(starts, dtype=np.int32)
    s_chunks.append(s_arr)
    e_chunks.append(s_arr + 1)
