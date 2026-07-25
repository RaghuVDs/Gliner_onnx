"""Recognizer abstractions shared by all pattern recognizers."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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


class Recognizer:
    """Anything that can scan normalized views and emit raw findings."""

    sde_id: str
    views: tuple[str, ...] = (STD_VIEW,)

    def analyze(self, views: Mapping[str, NormalizedText]) -> list[RawFinding]:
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

    def validate(self, match: re.Match[str]) -> bool | float:
        return True

    def analyze(self, views: Mapping[str, NormalizedText]) -> list[RawFinding]:
        out: list[RawFinding] = []
        seen: dict[tuple[int, int], int] = {}  # orig span -> index into out
        before, after = self.context_window
        for view_name in self.views:
            view = views.get(view_name)
            if view is None:
                continue
            for pat_def, pat in zip(self.patterns, self._compiled):
                for m in pat.finditer(view.text):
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
                    if has_context(view, s, e, self._context_re, before, after):
                        score = min(1.0, score + self.context_boost)
                        source = DetectionSource.PATTERN_CONTEXT
                    elif self.context_required:
                        continue
                    o_start, o_end = view.to_original(s, e)
                    key = (o_start, o_end)
                    prev = seen.get(key)
                    if prev is not None:
                        if score > out[prev].score:
                            out[prev] = RawFinding(self.sde_id, o_start, o_end, score, source)
                        continue
                    seen[key] = len(out)
                    out.append(RawFinding(self.sde_id, o_start, o_end, score, source))
        return out
