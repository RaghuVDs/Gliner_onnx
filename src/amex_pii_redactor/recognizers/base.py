"""Recognizer abstractions shared by all pattern recognizers."""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from re import Pattern

from ..normalize import NormalizedText
from ..result import DetectionSource
from .context import (
    DEFAULT_TIER_EDGES,
    DEFAULT_TIER_SCALE,
    ContextTier,
    compile_context,
    context_tier,
    has_context,
)

STD_VIEW = "std"
DEOBF_VIEW = "deobf"
DICTATION_VIEW = "dictation"


#: Characters that ``re.IGNORECASE`` folds onto a lowercase ASCII letter but
#: ``str.lower`` does not, so an anchor searched over ``text_lower`` has to
#: spell them out or it would be stricter than the pattern it gates. Exhaustive
#: over every code point — regenerated and checked by
#: ``test_anchor_prefilter.py::test_the_case_equivalence_table_is_complete``.
#: ``ſ`` is listed for completeness; NFKC already folds it to ``s`` upstream,
#: but the anchor must not depend on the normalizer's inventory to be correct.
_CASE_EQUIVALENTS = {"i": "ıİ", "s": "ſ"}
_ANCHOR_CLASSES = {ch: f"[{ch}{extra}]" for ch, extra in _CASE_EQUIVALENTS.items()}


@dataclass(frozen=True, slots=True)
class AnchorMatcher:
    """A recognizer's mandatory literals, compiled for both alphabets.

    ``ascii_only`` is a plain lowercase alternation; ``folded`` spells out the
    characters ``re.IGNORECASE`` folds onto an ASCII letter that ``str.lower``
    leaves alone. Every such character is non-ASCII, so a document whose
    lowered view is pure ASCII — nearly all of them — cannot contain one, and
    that is the version that runs. The character classes ``folded`` needs cost
    5x, because they stop the engine using its literal prescan.

    Same shape as :class:`~.context.ContextMatcher` and for the same reason:
    one property of the whole document decides which matcher is correct *and*
    which is cheap, so it is answered once rather than per candidate.
    """

    ascii_only: Pattern[str]
    folded: Pattern[str]

    def search(self, view: NormalizedText) -> bool:
        text = view.text_lower
        matcher = self.ascii_only if text.isascii() else self.folded
        return matcher.search(text) is not None


def compile_anchor(literals: Sequence[str]) -> AnchorMatcher | None:
    """Compile a recognizer's mandatory literals into one skip probe.

    An *anchor* is a literal that every one of a recognizer's patterns must
    match — ``ending in`` for the partial-PAN pair, ``pass``/``pwd``/``pin``
    for credentials. If it appears nowhere in a view, that view cannot yield a
    single candidate, so one search replaces every pattern pass over it.

    Deliberately **not** a :class:`~.context.ContextMatcher`, which would be
    the wrong tool twice over. A context word is evidence *near* a candidate,
    matched with word boundaries and separator flexibility so that
    `account_number` and `accountNumber` both count; an anchor is a substring
    of the candidate itself, and the recognizer's own pattern already says
    where its boundaries are. Boundaries here could only make the probe
    stricter than the pattern it gates, which is the one failure mode that
    matters: a silent non-detection.

    The patterns being gated are ``IGNORECASE``, but running the probe that way
    costs 8 ms per 200 KB against the ~29 ms of scanning it saves — a
    case-insensitive alternation cannot use the engine's literal prescan. So
    the probe runs case-sensitively over the precomputed ``text_lower`` at
    0.5 ms, and closes the gap between ``str.lower`` and ``re.IGNORECASE``
    explicitly rather than assuming it away.
    """
    if not literals:
        return None
    plain, folded = [], []
    for lit in sorted(literals):
        low = lit.lower()
        if len(low) != len(lit):
            raise ValueError(
                f"anchor {lit!r} changes length when lowercased; it cannot be "
                f"searched over NormalizedText.text_lower"
            )
        plain.append(re.escape(low))
        folded.append("".join(_ANCHOR_CLASSES.get(ch, re.escape(ch)) for ch in low))
    return AnchorMatcher(
        ascii_only=re.compile("|".join(plain)), folded=re.compile("|".join(folded))
    )


@dataclass(frozen=True, slots=True)
class RawFinding:
    """Recognizer output. Offsets are in ORIGINAL text coordinates."""

    sde_id: str
    start: int
    end: int
    score: float
    source: DetectionSource


@dataclass(frozen=True)
class PatternDef:
    """One regex with its base confidence."""

    regex: str
    base_score: float
    flags: int = 0

    def compiled(self) -> Pattern[str]:
        return re.compile(self.regex, self.flags)


@dataclass(frozen=True, slots=True)
class AmbientContext:
    """Context that belongs to a *region* of the text rather than a window.

    A CSV column header sits one line above the first cell and thousands of
    characters above the last, so a distance-based context window can only ever
    reach a few rows of it. The column name applies to every cell equally, and
    the format adapter is the only layer that knows so. It supplies that name
    here, attached to the original-coordinate range the column's cells occupy,
    and every candidate inside the range sees it regardless of distance.

    ``bounds`` are half-open ORIGINAL-text ranges, sorted and non-overlapping;
    ``texts`` are the matching context blobs, cased as the schema wrote them
    so that `accountNumber` still reads as two words. Original coordinates deliberately:
    the de-obfuscation view is derived from the standard one and its findings
    are already mapped back before this is consulted, so no view needs its own
    copy and no new offset arithmetic enters the codebase.
    """

    bounds: tuple[tuple[int, int], ...] = ()
    texts: tuple[str, ...] = ()
    vocabulary: str = field(init=False, default="", repr=False, compare=False)
    """Every distinct blob, newline-joined — the whole-document trigger check.

    A column name repeats once per row, so the deduplicated form is what the
    recognizer prefilter searches: a 500-row file asks one question, not 500.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "vocabulary", "\n".join(sorted(set(self.texts))))
        if len(self.bounds) != len(self.texts):
            raise ValueError(
                f"AmbientContext has {len(self.bounds)} bounds and "
                f"{len(self.texts)} texts; they must be parallel"
            )
        prev_end = 0
        for start, end in self.bounds:
            if start < prev_end or end < start:
                raise ValueError(
                    f"AmbientContext bounds must be sorted and non-overlapping, "
                    f"got {self.bounds}"
                )
            prev_end = end

    def __bool__(self) -> bool:
        return bool(self.bounds)

    def for_span(self, start: int, end: int) -> str | None:
        """The context blob covering ``[start, end)``, if one contains it."""
        if not self.bounds:
            return None
        i = max(0, bisect_right(self.bounds, (start, end)) - 1)
        lo, hi = self.bounds[i]
        return self.texts[i] if lo <= start and end <= hi else None


#: Shared empty instance — plain text has no ambient context.
NO_AMBIENT = AmbientContext()


@dataclass(frozen=True, slots=True)
class ScanInput:
    """Everything a recognizer scans: the views, plus any ambient context."""

    views: Mapping[str, NormalizedText]
    ambient: AmbientContext = NO_AMBIENT
    _passes: dict[tuple[str, int, str], list[re.Match[str]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    """Memo for patterns that more than one recognizer holds — see
    :meth:`shared_pass`. One scan's worth of state, so a shared ``Redactor``
    stays thread-safe: each call builds its own ``ScanInput``."""

    def shared_pass(
        self, pattern: Pattern[str], view_name: str, text: str
    ) -> list[re.Match[str]]:
        """The matches of ``pattern`` over ``text``, computed at most once.

        Two recognizers can legitimately need the identical candidate pass and
        differ only in what they do with it — the Amex and other-network PAN
        recognizers share one 13-19 digit candidate grammar and split on the
        IIN. Running it twice is pure waste, and the second pass is guaranteed
        to yield exactly the first one's matches, so the result is shared.
        Opt in with ``share_scan=True``; anything else keeps the lazy iterator,
        because materializing a list is only free when it is reused.

        Keyed by regex *source* and flags rather than by the compiled object:
        equal source and flags is what makes the two passes provably identical,
        and ``re``'s compile cache — which is what happens to hand both
        recognizers one object today — is not a guarantee it can rely on.
        """
        key = (pattern.pattern, pattern.flags, view_name)
        hit = self._passes.get(key)
        if hit is None:
            hit = self._passes[key] = list(pattern.finditer(text))
        return hit


class Recognizer:
    """Anything that can scan normalized views and emit raw findings."""

    sde_id: str
    views: tuple[str, ...] = (STD_VIEW,)

    def analyze(self, scan: ScanInput) -> list[RawFinding]:
        raise NotImplementedError


class PatternRecognizer(Recognizer):
    """Regex + validator + context-word recognizer.

    Subclasses (or instances) supply patterns and optionally override
    ``validate``. The validate hook returns:

    - ``True``  – accept at the pattern's base score
    - ``False`` – reject the candidate
    - ``float`` – accept with this score instead of the base score
    """

    def __init__(
        self,
        sde_id: str,
        patterns: Sequence[PatternDef],
        *,
        context_words: Sequence[str] = (),
        context_boost: float = 0.35,
        context_window: tuple[int, int] = (48, 24),
        context_tier_edges: tuple[int, int] = DEFAULT_TIER_EDGES,
        context_tier_scale: tuple[float, float, float] = DEFAULT_TIER_SCALE,
        context_min_tier: ContextTier = ContextTier.FAR,
        context_required: bool = False,
        anchors: Sequence[str] = (),
        negative_context_words: Sequence[str] = (),
        negative_context_window: tuple[int, int] = (24, 0),
        views: tuple[str, ...] = (STD_VIEW,),
        match_group: int | str = 0,
        ocr_aggressive: bool = False,
        share_scan: bool = False,
    ) -> None:
        if context_required and not context_words:
            raise ValueError(f"{sde_id}: context_required without context_words")
        # The de-obfuscation and dictation views are rewrites of the standard
        # one, and the engine omits each of them entirely when no rule fired. A
        # recognizer that read only a rewritten view would then see nothing at
        # all, so it has to read the view the rewrite was derived from too.
        for derived in (DEOBF_VIEW, DICTATION_VIEW):
            if derived in views and STD_VIEW not in views:
                raise ValueError(
                    f"{sde_id}: a recognizer reading {derived!r} must also read "
                    f"{STD_VIEW!r}; a derived view is only present when a "
                    f"rewrite actually happened"
                )
        # Aggressive OCR letter substitution (B/S/G/Z/q) may only be enabled
        # where a gate can reject the false positives it invites: either a
        # required context word, or a real structural/checksum validator
        # (i.e. a subclass that overrides validate()).
        if ocr_aggressive and not (
            context_required or type(self).validate is not PatternRecognizer.validate
        ):
            raise ValueError(
                f"{sde_id}: ocr_aggressive requires context_required or a validator gate"
            )
        self.ocr_aggressive = ocr_aggressive
        self.sde_id = sde_id
        self.patterns = tuple(patterns)
        self._compiled = tuple(p.compiled() for p in self.patterns)
        self.context_words = tuple(context_words)
        self._context_re = compile_context(context_words)
        self.anchors = tuple(anchors)
        self._anchor_re = compile_anchor(self.anchors)
        self.context_boost = context_boost
        self.context_window = context_window
        self.context_tier_edges = context_tier_edges
        self.context_tier_scale = context_tier_scale
        self.context_min_tier = context_min_tier
        # The three invariants that make grading a *removal-only* change, so
        # that a score can never rise and the boost is never larger than the
        # flat one it replaced. Checked at construction because a recognizer is
        # built once and scored millions of times, and because an inverted pair
        # would be a silent scoring change rather than an error.
        near, medium, far = context_tier_scale
        if not 1.0 >= near >= medium >= far >= 0.0:
            raise ValueError(
                f"{sde_id}: context_tier_scale must be non-increasing within "
                f"[0, 1] — a more distant context word may not be worth more "
                f"than a nearer one; got {context_tier_scale}"
            )
        if not 0 <= context_tier_edges[0] <= context_tier_edges[1]:
            raise ValueError(
                f"{sde_id}: context_tier_edges must be a non-decreasing "
                f"(near_max, medium_max) pair, got {context_tier_edges}"
            )
        if context_min_tier is ContextTier.NONE:
            raise ValueError(
                f"{sde_id}: context_min_tier NONE would boost a candidate with "
                f"no context word at all"
            )
        #: ``ContextTier`` -> multiplier, indexed rather than branched: this is
        #: read once per context-scored candidate in the project.
        self._tier_boost = (0.0, far * context_boost, medium * context_boost,
                            near * context_boost)
        self.negative_context_window = negative_context_window
        self._negative_re = compile_context(negative_context_words)
        self.context_required = context_required
        self.views = views
        self.match_group = match_group
        self.share_scan = share_scan
        # One pattern over one view can still repeat an ORIGINAL span — an
        # expanding normalization folds two normalized spans onto one original
        # one ('fi' from a single ligature) — but only into the *immediately*
        # preceding emission, because finditer's spans are ordered and
        # non-overlapping and to_original is monotonic. Two patterns or two
        # views interleave arbitrarily and need the dict.
        self._interleaves = len(self.patterns) > 1 or len(views) > 1

    def validate(self, match: re.Match[str]) -> bool | float:
        return True

    def analyze(self, scan: ScanInput) -> list[RawFinding]:
        if self.context_required and not self._any_trigger(scan):
            # A context-required recognizer emits nothing without a context
            # word, so if none appears anywhere in the document, the entire
            # scan is provably empty. One search replaces every pattern pass.
            return []
        out: list[RawFinding] = []
        # orig span -> index into out; None when a repeat can only ever be the
        # previous emission, which `out[-1]` answers without the bookkeeping.
        seen: dict[tuple[int, int], int] | None = {} if self._interleaves else None
        before, after = self.context_window
        ambient = scan.ambient if self._context_re is not None else NO_AMBIENT
        for view_name in self.views:
            view = scan.views.get(view_name)
            if view is None:
                continue
            if self._anchor_re is not None and not self._anchor_re.search(view):
                # Per view, not per document, and ambient context is not
                # consulted: an anchor is a substring the *pattern* needs, and
                # a field name outside the text cannot supply one. Ambient can
                # only promote a candidate that already matched.
                continue
            for pat_def, pat in zip(self.patterns, self._compiled):
                matches = (
                    scan.shared_pass(pat, view_name, view.text)
                    if self.share_scan
                    else pat.finditer(view.text)
                )
                for m in matches:
                    s, e = m.span(self.match_group)
                    if s == e:
                        continue
                    verdict = self.validate(m)
                    if verdict is False:
                        continue
                    if self._negative_re is not None and has_context(
                        view, s, e, self._negative_re, *self.negative_context_window
                    ):
                        continue
                    score = pat_def.base_score if verdict is True else float(verdict)
                    source = DetectionSource.PATTERN
                    o_start, o_end = view.to_original(s, e)
                    tier = context_tier(
                        view, s, e, self._context_re, before, after,
                        bridge=True, edges=self.context_tier_edges,
                    )
                    # Ambient context has no distance to grade — a column name
                    # labels its whole column, and row 1 and row 500 are the
                    # same evidence. It is consulted only when the window has
                    # not already produced the top tier, both because it cannot
                    # improve on NEAR and because the search costs a regex over
                    # the blob.
                    if (
                        tier is not ContextTier.NEAR
                        and ambient
                        and self._ambient_hit(ambient, o_start, o_end)
                    ):
                        tier = ContextTier.NEAR
                    if tier >= self.context_min_tier:
                        score = min(1.0, score + self._tier_boost[tier])
                        source = DetectionSource.PATTERN_CONTEXT
                    elif self.context_required:
                        continue
                    key = (o_start, o_end)
                    if seen is not None:
                        prev = seen.get(key)
                    elif out and (out[-1].start, out[-1].end) == key:
                        prev = len(out) - 1
                    else:
                        prev = None
                    if prev is not None:
                        if score > out[prev].score:
                            out[prev] = RawFinding(self.sde_id, o_start, o_end, score, source)
                        continue
                    if seen is not None:
                        seen[key] = len(out)
                    out.append(RawFinding(self.sde_id, o_start, o_end, score, source))
        return out

    def _any_trigger(self, scan: ScanInput) -> bool:
        """Whether any context word occurs anywhere this recognizer can see.

        The prefilter's safety condition. It must consider every source the
        per-candidate check would later consult — each scanned view *and* the
        ambient vocabulary — or a recognizer would be skipped over text whose
        context arrived from the other channel.
        """
        matcher = self._context_re
        assert matcher is not None  # context_required implies context_words
        for view_name in self.views:
            view = scan.views.get(view_name)
            if view is not None and matcher.search(view, 0, len(view.text)):
                return True
        vocabulary = scan.ambient.vocabulary
        return bool(vocabulary) and matcher.camel.search(vocabulary) is not None

    def _ambient_hit(self, ambient: AmbientContext, start: int, end: int) -> bool:
        """Whether the region containing this candidate names a context word.

        Only the positive channel consults ambient context. A field name that
        does *not* mention a context word already suppresses a weak candidate by
        leaving it below threshold; treating an unrecognized name as an active
        suppressor would mean a column called `notes` could veto a PAN that its
        own checksum confirmed.
        """
        blob = ambient.for_span(start, end)
        if blob is None:
            return False
        assert self._context_re is not None  # guarded by the caller
        # The camel-aware pattern, unconditionally: a blob is a field name or
        # two, so the IGNORECASE cost is nothing, and `accountNumber` is exactly
        # the shape schemas produce.
        return self._context_re.camel.search(blob) is not None
