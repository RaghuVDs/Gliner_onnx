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

A third mechanism answers the other half of "the label did not reach": not
*how* it was spelled but *how far away* it was. A speaker who hesitates between
naming a thing and reading its value pushes the value out of the window, and
the arms that need the label most are the shape arms, which have no checksum
behind them. See :data:`_BRIDGE`.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from re import Pattern

from ..normalize import NormalizedText
from .hesitation import HESITATION, PAUSE, RESTATE, SP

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


#: The two things the *distance* rule counts as filler that the *value* rule
#: does not. Both are departures from :data:`HESITATION`, and both are measured.
#:
#: `credentials.py` keeps ordinary sentence adverbs out because its bridge
#: reaches a **value**: whatever follows the hesitation is reported as the
#: secret, so a frame carrying `okay` and `so` reaches into ordinary English and
#: reports a word from the sentence. Nothing here reports anything — the context
#: word must already be in the catalog and the candidate must already have
#: matched a shape, so an atom can only shorten a distance, never invent either
#: half of a finding. Only the acknowledgement tokens are taken; `so`, `well`,
#: `right`, `now`, `just` and `actually` stay out, because nothing measured
#: needs them.
#:
#: `let me grab my wallet` is admitted for the same reason `hold on` is: it is a
#: stated *delay*, and its object is a thing a caller physically holds rather
#: than a thing carrying a number of its own. `invoice`, `total`, `receipt` and
#: `roster` are deliberately absent — those name a new subject, and the number
#: after them belongs to the new subject.
#:
#: Measured over 820,800 generated `context phrase x connector x gap x ordinary
#: number` documents and 2,087 gold values a spoken stall really does push out
#: of reach. Neither addition produces a single finding across a real sentence:
#:
#:     credentials set verbatim            438 recovered,  4,669 new, 0 across
#:     + acknowledgement tokens            441             4,699     0
#:     + retrieval clause                  438             4,669     0
#:     + both (this)                       864             6,163     0
#:     + `let me <any four words>`         864            11,539     0
#:
#: The two only pay together, which is not a coincidence: the transcript this
#: exists for is `hang on, let me grab my wallet... okay, it's`, and one atom
#: out of the set breaks the whole gap. The general `let me <any four words>`
#: recovers **nothing** further and doubles the new findings, and the hand-
#: written negatives it fails are the argument against it — `The policy
#: number... um... hold on... let me check the invoice total, 4850.00` is
#: indistinguishable from the transcript by shape, and a regex cannot tell a
#: caller fetching the thing the number is written on from a caller naming a
#: different thing that has a number of its own.
_ADVERB = r"okay|ok|alright"
_RETRIEVE = (
    r"let\s+me\s+(?:go\s+)?(?:grab|get|find|fetch|dig\s+out|pull\s+out|look\s+for)"
    r"\s+(?:my|the|his|her|that)\s+"
    r"(?:wallet|purse|handbag|bag|pocketbook|billfold|card|phone|glasses|"
    r"folder|paperwork|statement|file|letter|envelope|passport|licen[cs]e|"
    r"documents?|papers)"
)
_FILLER = rf"(?:{HESITATION}|\b(?:{_ADVERB})\b|\b(?:{_RETRIEVE})\b)"

#: A connector between the context word and the hesitation: `ssn is... um...`.
#: The same fixed run of literal words the credential grammar uses, and optional
#: here because `ssn ... 000-12-3401` has no verb at all.
_AUX = r"(?:is|was|are|were|has\s+been|have\s+been|will\s+be)"
_CONNECT = rf"[^\S\n]{{0,4}}(?:{_AUX}(?:[^\S\n]{{0,4}}[:=])?|[:=])?{SP}"

#: Everything a speaker may put between the context word and the value without
#: the distance counting: a connector, then one to eight atoms, each a pause
#: mark or one closed-set filler, optionally closed by a restating copula.
#:
#: The ``fullmatch`` is the whole design, and it is what separates this from the
#: naive reading of "a hesitation is not distance". A rule that merely
#: *discounted* the filler run adjacent to the value credits `Iban. The engineer
#: replaced the compressor, and — um — 985412300`: the `— um —` is adjacent, and
#: the sentence in front of it is never examined. Measured, that rule recovers
#: 1,309 of the 1,408 gold values a stall pushes out of reach and produces 4,938
#: new findings across a real sentence. This one recovers 864 and produces 0,
#: and the difference is the ``fullmatch``.
#:
#: Eight atoms, not the credential bridge's four. The transcript this exists for
#: is `is / ... / hang on / , / let me grab my wallet / ... / okay / , / it's`,
#: which is seven, and the recovery is a step function in exactly that place —
#: 6 gold values at four atoms, 18 at six, 864 at seven, 864 at twelve. Eight is
#: one above the observed maximum, and it is a ceiling rather than a guard:
#: :data:`BRIDGE_REACH` and the ``fullmatch`` are what hold the false positives
#: at zero, and a longer stall is a documented miss.
_BRIDGE = re.compile(
    rf"{_CONNECT}(?:(?:{PAUSE}|{_FILLER}){SP}){{1,8}}(?:{RESTATE}{SP})?",
    re.IGNORECASE,
)

#: How much further back a context word may sit when a hesitation is what
#: separates it from the candidate. *Added* to the recognizer's own
#: ``context_window`` rather than substituted for it: how far a label can
#: legitimately be from its value is a measured decision per recognizer, and
#: this only says that a stall does not count against it.
#:
#: 32 characters is where the curve flattens — 669 gold values recovered at 16,
#: 843 at 24, 864 at 32, 870 at 48, 870 at 96. The last six cost a reach twice
#: as long, and reach is the only bound on how far a label can travel.
#:
#: ``adapters/driver.CONTEXT_CARRY`` must cover the widest window *plus* this;
#: ``test_carry_covers_every_backward_context_window`` pins it.
BRIDGE_REACH = 32


class ContextTier(IntEnum):
    """How close the nearest context word sits. Ordered weakest to strongest.

    ``IntEnum`` and ascending-by-strength so that ``tier >= ContextTier.MEDIUM``
    reads as "at least medium", which is the shape a minimum-tier gate needs,
    and so that :data:`ContextTier.NONE` is falsey.

    The tiers are a *grading of the same reach*, not a widening of it. Every
    tier boundary sits inside a recognizer's own ``context_window``, so a word
    that counted before still counts; it is only worth less when it is far.
    """

    NONE = 0
    FAR = 1
    MEDIUM = 2
    NEAR = 3


#: Tier boundaries in characters, ``(near_max, medium_max)``: a gap of
#: ``<= near_max`` is :data:`ContextTier.NEAR`, ``<= medium_max`` is
#: :data:`ContextTier.MEDIUM`, and anything further that is still inside the
#: recognizer's window is :data:`ContextTier.FAR`.
#:
#: **Absolute characters, shared by both directions, and that is the deliberate
#: choice about asymmetry.** The window is already asymmetric — ``(48, 24)`` by
#: default — so the backward direction reaches a far tier that the forward
#: direction never has room for: at ``medium_max`` 28 a forward window of 24
#: has no far band at all. Expressing the edges as a *fraction* of each
#: direction's own window would have flattened exactly that: a word 20
#: characters after the value would grade the same as one 40 characters before
#: it, which is the opposite of what the window says. The asymmetry stays where
#: it already lives, in the window, and grading does not touch it.
#:
#: The stronger alternative — demote a *forward* hit by one tier on top of that
#: — was built and measured over all eight pattern corpora in both matching
#: modes: **not one cell moves**. It is inert because the forward window is 24
#: and the near band is 12, so the only forward hits it could demote are the
#: handful in 13..24, and none of them is contested. The simpler rule is kept
#: because the more complicated one buys nothing, not because it was not tried.
#:
#: The numbers are read off the corpora rather than chosen. Of the 1,533
#: context-promoted gold findings in the eight pattern corpora, 1,438 (93.8 %)
#: have their context word within 12 characters and 1,284 within 4 — the mode
#: is a gap of **one**, which is `label: value`. 53 sit in 13..28 and 25 beyond
#: 28. Grading at 12/28 therefore leaves 93.8 % of correct findings at exactly
#: the score their per-recognizer boost was calibrated to produce, and puts the
#: 1.6 % tail where a rival recognizer's nearer word can outbid it.
#:
#: ``(4, 28)`` was measured and **not** taken: it removes two more mislabels
#: (P 0.9986 -> 0.9991, tp 3486 -> 3488) and is never worse at any threshold
#: tried, but the two documents it wins are values that are redacted either
#: way — only the recorded SDE changes — and it rescales 154 findings whose
#: boosts were calibrated flat. The knob is per recognizer if a follow-up wants
#: it. See ``docs/recognizers.md``.
DEFAULT_TIER_EDGES = (12, 28)

#: Multipliers on a recognizer's ``context_boost``, ``(near, medium, far)``.
#: ``near`` is 1.0 so that a label beside its value scores exactly what it
#: scored before grading; the other two are the graded discount.
#:
#: **0.75 and 0.5, and the reason they are that mild is measured rather than
#: cautious.** A steeper discount is not a stronger version of the same thing;
#: it changes sign. At ``(1, 0.6, 0.25)`` the corpora record no net movement —
#: and that is a wash hiding two opposite flips: it recovers an SSN that a JSON
#: key `"Account Number"` 32 characters away was claiming as SDE_02, and it
#: loses a second SSN whose *own* label was far while a rival's was near.
#: ``0.75/0.5`` wins the first without losing the second, because a discounted
#: near word must still outrank a discounted far one.
#:
#: At these values no arm can lose a finding to grading at the default
#: threshold: the weakest pair, the bare-nine-digit SSN and the bare-ten-digit
#: phone arms, sit at ``0.35 + 0.5 x 0.30 = 0.50`` exactly.
#: ``test_no_arm_loses_a_finding_to_the_far_tier`` pins that, and it is a
#: ceiling rather than slack — the margin there is zero.
DEFAULT_TIER_SCALE = (1.0, 0.75, 0.5)


def has_context(
    view: NormalizedText,
    start: int,
    end: int,
    matcher: ContextMatcher | None,
    window_before: int,
    window_after: int,
    *,
    bridge: bool = False,
) -> bool:
    """Whether any context word occurs near the [start, end) candidate span.

    With ``bridge``, a context word up to :data:`BRIDGE_REACH` characters
    further back also counts, but *only* when everything between it and the
    candidate is spoken filler — see :data:`_BRIDGE`. A speaker who stalls
    before reading a number has not changed the subject, and the recognizer
    that needs the context most is the shape arm, which has no checksum behind
    it and fires only when context is present. So a hesitation turns a
    redaction into a leak, and this is what stops it.

    Off by default, and never passed for the *negative* channel: a longer reach
    there would suppress more findings, which is the failure that matters.

    Kept as a bool, and kept short-circuiting, because the negative channel is
    its only remaining caller: negative context is deliberately **not** graded,
    since a graded suppressor would suppress *less*, and a finding that should
    have been suppressed is the failure that matters. It is also the cheaper
    shape — ``search`` stops at the first hit where :func:`context_distance`
    must find the nearest one — and ``test_reach_is_identical_to_has_context``
    pins the two to the same reach so the two spellings cannot drift.
    """
    if matcher is None:
        return False
    lo = max(0, start - window_before)
    hi = min(len(view.text), end + window_after)
    if matcher.search(view, lo, hi):
        return True
    if not bridge or lo == 0:
        return False
    return _bridged(view, start, matcher, lo) is not None


def context_distance(
    view: NormalizedText,
    start: int,
    end: int,
    matcher: ContextMatcher | None,
    window_before: int,
    window_after: int,
    *,
    bridge: bool = False,
) -> int | None:
    """Characters between [start, end) and the nearest context word, or None.

    The gap to the nearest **edge** of the candidate, never between centres: a
    label sits beside a value, and how long the value happens to be is not
    evidence about the label. `ssn 123-45-6789` and `iban GB33BUKB2020155555
    5555` both have a gap of one, and a centre-to-centre measure would call the
    second four times further away.

    A context word overlapping the candidate scores 0. Reach — which words are
    considered at all — is exactly :func:`has_context`'s, including the
    hesitation bridge, so grading can never find a word the flat boost missed.
    """
    hit = _nearest(view, start, end, matcher, window_before, window_after, bridge)
    return None if hit is None else hit[0]


def context_tier(
    view: NormalizedText,
    start: int,
    end: int,
    matcher: ContextMatcher | None,
    window_before: int,
    window_after: int,
    *,
    bridge: bool = False,
    edges: tuple[int, int] = DEFAULT_TIER_EDGES,
) -> ContextTier:
    """:func:`context_distance`, graded into :class:`ContextTier`.

    **A bridged hit is NEAR whatever its raw distance.** The bridge's entire
    premise is that the characters between the label and the value are a stall
    rather than a subject change, so the character count is precisely the
    measure it already refused; grading it by distance would re-impose the
    thing it was built to remove, and would do so silently — the arms it
    protects are the shape arms, which have no checksum behind them.
    ``test_a_bridged_hit_grades_near_at_every_reach`` pins it.
    """
    hit = _nearest(view, start, end, matcher, window_before, window_after, bridge)
    if hit is None:
        return ContextTier.NONE
    distance, bridged = hit
    if bridged or distance <= edges[0]:
        return ContextTier.NEAR
    return ContextTier.MEDIUM if distance <= edges[1] else ContextTier.FAR


def _nearest(
    view: NormalizedText,
    start: int,
    end: int,
    matcher: ContextMatcher | None,
    window_before: int,
    window_after: int,
    bridge: bool,
) -> tuple[int, bool] | None:
    """``(distance, bridged)`` for the nearest context word, or None.

    One bounded ``finditer`` where :func:`has_context` runs one bounded
    ``search``: the *first* match in the window is the nearest one only in the
    forward direction — scanning backwards, the first match found is the
    furthest away. Backward matches arrive in decreasing distance and forward
    ones in increasing distance, so the scan stops at the first forward match
    and at any overlap, and the window bounds the rest.

    ``bridged`` is true when the whole gap behind the candidate is spoken
    filler, and it is answered for a word **inside** the window as well as for
    one the bridge had to reach out for. That distinction is invisible to the
    speaker and it must be invisible here: `Social Security is... hang on...
    one second... it's 000-12-3401` has a 29-character gap that the ordinary
    window already covers, and `... let me grab my wallet... okay, it's` has a
    52-character gap that only the bridge covers. Both are one stall, and
    grading the first by its character count while calling the second near
    would make the boost depend on how long the caller hesitated.
    """
    if matcher is None:
        return None
    lo = max(0, start - window_before)
    hi = min(len(view.text), end + window_after)
    pattern = matcher.camel if view.has_camel_hump else matcher.plain
    text = view.text if view.has_camel_hump else view.text_lower
    best: int | None = None
    backward = False
    for m in pattern.finditer(text, lo, hi):
        if m.end() <= start:
            # Backward matches arrive furthest-first, so each overwrites.
            best, backward = start - m.end(), True
            continue
        # The first match reaching the candidate is the nearest forward one,
        # and nothing after it can be closer.
        forward = 0 if m.start() < end else m.start() - end
        if best is None or forward < best:
            best, backward = forward, False
        break
    if best is not None:
        # Only a *backward* gap can be a stall, and only a non-empty one is
        # worth the fullmatch — an adjacent word is already the top tier.
        stalled = bool(
            bridge
            and backward
            and best > 0
            and _BRIDGE.fullmatch(view.text_lower, start - best, start)
        )
        return best, stalled
    if not bridge or lo == 0:
        return None
    bridged = _bridged(view, start, matcher, lo)
    return None if bridged is None else (bridged, True)


def _bridged(
    view: NormalizedText, start: int, matcher: ContextMatcher, lo: int
) -> int | None:
    """The gap to the nearest context word sitting just outside the window
    behind a hesitation, or None if none does.

    Only matches *ending* before ``start`` are candidates, and the whole gap
    from the end of the match to ``start`` has to be filler, so the cost is one
    bounded scan plus one bounded ``fullmatch`` per hit. It runs only when the
    ordinary window has already missed.

    The loop keeps the *last* bridging match rather than returning at the
    first, because the last one is the nearest and this reports a distance.
    Two matches can both bridge — the retrieval clause names a `card`, a
    `statement` and a `file`, each of which is some recognizer's context word —
    so "at most one" would have been an assumption rather than a fact. It costs
    nothing measurable: the ``fullmatch`` runs only over a gap that is already
    known to hold a context word, and only when the window has already missed.
    """
    pattern = matcher.camel if view.has_camel_hump else matcher.plain
    text = view.text if view.has_camel_hump else view.text_lower
    best: int | None = None
    for m in pattern.finditer(text, max(0, lo - BRIDGE_REACH), start):
        if _BRIDGE.fullmatch(view.text_lower, m.end(), start):
            best = start - m.end()
    return best
