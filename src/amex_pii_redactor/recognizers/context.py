"""Context-word enhancement (Presidio-style) for pattern recognizers.

A recognizer's context words are compiled once; at match time only a bounded
window around the candidate span is searched, so cost is O(window) per
candidate regardless of text size.

The same field is written a dozen ways across CSV headers, JSON keys, form
labels and prose — `account number`, `account_number`, `ACCOUNT-NUMBER`,
`accountNumber`, `acct.no`. A context miss on a ``context_required``
recognizer is a *silent non-detection*, so all of them have to hit. Two
mechanisms cover them:

1. **Separator flexibility.** Each phrase is split into words and rejoined with
   a bounded run of the separators real data uses, so one catalog entry covers
   every punctuation style — including none at all.
2. **camelCase awareness.** `accountNumber` is one word to ``\\b``, so a
   single-word term like `routing` can never reach the `routing` inside
   `routingNumber`. A second pattern treats a lower-to-upper hump as a word
   boundary.

The camel pattern needs ``IGNORECASE`` over the cased text, which costs about
twice the plain lowercase search, so it runs only when the plain search fails
*and* the window actually contains a hump. Prose therefore pays close to
nothing for it.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from re import Pattern

from ..normalize import NormalizedText

#: Characters that may stand between the words of a context phrase in real
#: data. Bounded repetition keeps the alternation linear-time.
_JOINER = r"[ \t_\-.]{0,3}"

#: How a phrase is split into its words before rejoining with `_JOINER`.
_PHRASE_SPLIT = re.compile(r"[\s_\-.]+")

# Boundaries for the camel-aware pattern. Both are `(?-i:...)` so they stay
# case-sensitive inside the IGNORECASE pattern carrying the terms.
#
#   lead : preceded by a non-alphanumeric, or sitting on a lower->upper hump
#   trail: not followed by a lowercase letter or digit, and if followed by an
#          uppercase letter, this match must itself end lowercase
#
# That trailing clause is what stops `BANKRUPTCY` from supplying `bank`: an
# all-caps run has no hump, so splitting it would be an invention.
_LEAD = r"(?-i:(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z])))"
_TRAIL = r"(?-i:(?![a-z0-9])(?:(?![A-Z])|(?<=[a-z0-9])))"


def _phrase_pattern(phrase: str) -> str:
    """One context phrase, tolerant of how its words are joined in the wild."""
    tokens = [re.escape(t) for t in _PHRASE_SPLIT.split(phrase.lower()) if t]
    return _JOINER.join(tokens)


@dataclass(frozen=True, slots=True)
class ContextMatcher:
    """A recognizer's context terms, compiled for both spellings.

    ``plain`` searches the lowercased text; ``camel`` searches the cased text
    with ``IGNORECASE`` and treats a lower-to-upper hump as a word boundary.
    ``camel`` matches a strict superset, so choosing between them costs no
    recall — but ``IGNORECASE`` roughly doubles the per-window cost, so the
    choice is made from the document's own ``has_camel_hump`` flag rather than
    paid for on every candidate. A document with no hump anywhere cannot
    contain a camelCase field name.
    """

    plain: Pattern[str]
    camel: Pattern[str]

    def search(self, view: NormalizedText, lo: int, hi: int) -> bool:
        if view.has_camel_hump:
            return self.camel.search(view.text, lo, hi) is not None
        return self.plain.search(view.text_lower, lo, hi) is not None


def compile_context(words: Sequence[str]) -> ContextMatcher | None:
    """Compile context words/phrases into one case-insensitive matcher."""
    parts = [p for p in (_phrase_pattern(w) for w in words) if p]
    if not parts:
        return None
    # longest-first so multiword phrases win over their prefixes
    parts.sort(key=len, reverse=True)
    alternation = "|".join(parts)
    return ContextMatcher(
        plain=re.compile(r"(?<![a-z0-9])(?:" + alternation + r")(?![a-z0-9])"),
        camel=re.compile(
            _LEAD + r"(?:" + alternation + r")" + _TRAIL, re.IGNORECASE
        ),
    )


def has_context(
    view: NormalizedText,
    start: int,
    end: int,
    matcher: ContextMatcher | None,
    window_before: int,
    window_after: int,
) -> bool:
    """Whether any context word occurs near the [start, end) candidate span."""
    if matcher is None:
        return False
    lo = max(0, start - window_before)
    hi = min(len(view.text), end + window_after)
    return matcher.search(view, lo, hi)
