"""Recognizer abstractions shared by all pattern recognizers."""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from re import Pattern

from ..normalize import NormalizedText
from ..result import DetectionSource
from .context import compile_context, has_context

STD_VIEW = "std"
DEOBF_VIEW = "deobf"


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
        context_required: bool = False,
        negative_context_words: Sequence[str] = (),
        negative_context_window: tuple[int, int] = (24, 0),
        views: tuple[str, ...] = (STD_VIEW,),
        match_group: int | str = 0,
        ocr_aggressive: bool = False,
        share_scan: bool = False,
    ) -> None:
        if context_required and not context_words:
            raise ValueError(f"{sde_id}: context_required without context_words")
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
        self.context_boost = context_boost
        self.context_window = context_window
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
                    if has_context(view, s, e, self._context_re, before, after) or (
                        ambient and self._ambient_hit(ambient, o_start, o_end)
                    ):
                        score = min(1.0, score + self.context_boost)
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
