"""What a speaker puts between saying a thing and saying its value.

`The temporary passcode is... let me see... it's "X"` and `my Social Security
is... hold on... it's 000-12-3401` are the same utterance with a different noun
in it: a connector, then a stall, then the value. More than one part of this
package has to recognize that stall, so the atoms are defined once, here, and
:mod:`.global_.credentials` — which is where they were built and measured —
imports them.

Every constant below is a fragment, not a compiled pattern: what a caller wraps
around them is the part that differs, and it is the part that carries the
guards.
"""
from __future__ import annotations

#: Whitespace inside a hesitation: bounded, and crossing at most one newline.
#:
#: Bounded because it sits between two other runs, which is the shape that
#: backtracks quadratically on a long space run. One newline because a
#: transcript wraps a spoken sentence mid-hesitation — `passcode is...\nlet me
#: see...` is one utterance — while a blank line is a paragraph break and a
#: second speaker turn begins with a timestamp, so neither can be crossed.
#: Measured for the credential bridge: allowing the single newline recovers two
#: of twelve positives and adds zero findings across 114k generated negatives.
SP = r"[^\S\n]{0,4}\n?[^\S\n]{0,4}"

#: A pause mark. Never a bare `.`: an ellipsis is a hesitation, a full stop is a
#: sentence boundary, and no hesitation may cross one. `The password is fine.
#: Um, "Hello" was all he said.` is the sentence that requires the distinction.
PAUSE = r"(?:\.{2,4}|…|,|-{1,2}|–|—)"

#: Discourse fillers, each a fixed run of literal words — the same shape as the
#: `_AUX`/`_TO` connectors in the credential grammar, and for the same reason:
#: the *frame* may be a list of literals, the *value* never is. Words that
#: merely happen to sit in a hesitation slot (`right`, `well`, `so`, `okay`,
#: `actually`, `now`, `just`) are deliberately absent; they are ordinary
#: sentence adverbs and would widen the frame towards an "any words" gap.
#:
#: `\b` on both ends measured as a no-op over 114k generated negatives — a gap
#: always starts at a determined offset, and the tail of a partly-matched word
#: is never a quote, a pause mark or another filler — but it is what separates a
#: filler *token* from a filler *substring* (`umum`), and it prunes the
#: backtracking of `u[mh]+` on a long run to O(1).
HESITATION = (
    r"\b(?:let\s+me\s+(?:see|check|look)|hold\s+on|hang\s+on|bear\s+with\s+me|"
    r"one\s+(?:sec|second|moment)|just\s+a\s+(?:sec|second|moment)|"
    r"give\s+me\s+a\s+(?:sec|second|moment)|here\s+we\s+go|"
    r"u[mh]+|erm?|hm+|sorry|wait)\b"
)

#: The copula that re-opens the value after the digression: `...it's "X"`.
RESTATE = r"\b(?:it'?s|that'?s|it\s+is|that\s+is)\b"
