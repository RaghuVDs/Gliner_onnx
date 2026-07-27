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

from .confusables import CONFUSABLES, INVISIBLE_MARKS, STRIP_CHARS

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
    if ch in STRIP_CHARS or ch in INVISIBLE_MARKS:
        # `INVISIBLE_MARKS` is checked here, ahead of NFKC, and that is
        # sufficient rather than merely convenient: no character anywhere in
        # Unicode NFKC-normalizes *into* one of these, so none can appear after
        # this point. (U+FFA0 HALFWIDTH HANGUL FILLER does decompose to U+1160,
        # but both are members, so it is dropped before the question arises.)
        return ""
    mapped = CONFUSABLES.get(ch)
    if mapped is not None:
        return mapped
    category = unicodedata.category(ch)
    if category == "Cf":  # any other invisible format char
        return ""
    if category == "Nd":
        # Any decimal digit becomes its ASCII value. NFKC folds the fullwidth
        # and mathematical forms, but it leaves 610 of Unicode's 680 `Nd` code
        # points exactly as they are -- Arabic-Indic, Devanagari, Bengali, Thai
        # and every other script's own digits -- and those then fail the
        # `[0-9]` that every numeric recognizer is written with. An SSN typed
        # in Arabic-Indic digits was not redacted at all.
        #
        # Reading the replacement off the character's own decimal value closes
        # every script at once and cannot go stale as Unicode adds more: it is
        # derived from the property that makes the character a digit, not from
        # a list of the digits anyone had heard of. It also agrees with NFKC
        # wherever NFKC has an opinion -- of the 70 `Nd` code points NFKC does
        # rewrite, all 70 rewrite to exactly this digit -- so no existing
        # behaviour moves.
        #
        # 1 -> 1, so `normalize()` still hands back the identity offset map and
        # the leak surface is untouched.
        return str(unicodedata.decimal(ch))
    return unicodedata.normalize("NFKC", ch)


def _identity_view(original: str, text: str) -> NormalizedText:
    """A view whose every character came from exactly one original character.

    The offset map is then ``arange(n)`` and needs no per-character work at
    all. The condition is **one character in, one character out** — never
    ``len(normalized) == len(original)``, which a dropped zero-width character
    and an expanding ligature satisfy together while shifting every offset
    between them (``"\u200b\ufb01"`` -> ``"fi"`` maps to ``[1, 1]``, not ``[0, 1]``).
    Fuzzing found 183 of 477 equal-length cases with a non-identity map; a
    wrong map here redacts the wrong characters and leaks while appearing to
    redact, so the guard is the strong one.
    """
    idx = np.arange(len(text), dtype=np.int32)
    return NormalizedText(
        original=original,
        text=text,
        text_lower=_lower_preserve_len(text),
        to_orig_start=idx,
        to_orig_end=idx + 1,
        has_camel_hump=_HUMP.search(text) is not None,
    )


def normalize(text: str) -> NormalizedText:
    """Build the standard normalized view of ``text`` in one O(n) pass.

    Work is proportional to the number of characters that actually *change*,
    not to how many ASCII stretches the non-ASCII ones carve the document into
    — which is what used to cost 2.7 us per stretch and made scattered accents
    76x slower than plain ASCII. Text whose only non-ASCII characters normalize
    to themselves changes nothing at all, and that is what every accented name
    is (`é` is already NFKC).
    """
    if text.isascii():
        return _identity_view(text, text)

    # Distinct characters, not positions: `_normalize_char` is a pure function
    # of the character, so a document with 79 000 accents asks about 6 of them.
    # `set(text)` is a flat 2.8 ms/MB whatever the density; building the same
    # set from the non-ASCII characters alone is cheaper on a document with one
    # stray em-dash and materializes a list per character on a document written
    # in a non-Latin script, which is the worse failure.
    table = {ch: _normalize_char(ch) for ch in set(text) if not ch.isascii()}
    changed = {ch: repl for ch, repl in table.items() if repl != ch}
    if not changed:
        return _identity_view(text, text)

    changed_re = re.compile("[" + re.escape("".join(changed)) + "]")
    if all(len(repl) == 1 for repl in changed.values()):
        # Every character maps 1->1, so nothing after a rewrite shifts and the
        # map is still the identity. Only the text has to be spliced.
        return _identity_view(text, _splice(text, changed_re, changed))

    return _remapped(text, changed_re, changed)


def _splice(text: str, changed_re: Pattern[str], changed: dict[str, str]) -> str:
    """``text`` with each changed character replaced, unchanged runs sliced.

    ``str.translate`` would be the obvious tool and is the wrong one: it does a
    dict lookup for every character in the document, which costs 37 ms per MB
    against the 7 ms this costs when 1.7 % of the characters change.
    """
    parts: list[str] = []
    pos = 0
    for m in changed_re.finditer(text):
        i = m.start()
        parts.append(text[pos:i])
        parts.append(changed[m.group()])
        pos = i + 1
    parts.append(text[pos:])
    return "".join(parts)


def _remapped(
    text: str, changed_re: Pattern[str], changed: dict[str, str]
) -> NormalizedText:
    """The general case: at least one character is dropped or expands.

    Offsets shift from the first such character onward, so the map is built
    explicitly. Unchanged stretches are *views* into one shared ``arange`` —
    allocating a fresh ``np.arange`` per stretch was the whole cost of this
    function on accented text (~2.7 us per stretch, tens of thousands of them).
    """
    n = len(text)
    ar = np.arange(n, dtype=np.int32)
    parts: list[str] = []
    chunks: list[np.ndarray] = []
    pos = 0
    for m in changed_re.finditer(text):
        i = m.start()
        if i > pos:
            parts.append(text[pos:i])
            chunks.append(ar[pos:i])
        repl = changed[m.group()]
        if repl:
            parts.append(repl)
            chunks.append(np.full(len(repl), i, dtype=np.int32))
        pos = i + 1
    if pos < n:
        parts.append(text[pos:])
        chunks.append(ar[pos:])

    norm = "".join(parts)
    starts = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
    return NormalizedText(
        original=text,
        text=norm,
        text_lower=_lower_preserve_len(norm),
        to_orig_start=starts,
        # Every normalized character comes from exactly one original character
        # -- a dropped character contributes none and an expansion maps all of
        # its output back to the same single source -- so the end map is the
        # start map shifted by one, never an independently accumulated array.
        to_orig_end=starts + 1,
        has_camel_hump=_HUMP.search(norm) is not None,
    )
