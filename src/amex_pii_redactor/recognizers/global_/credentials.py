"""SDE_09 (password/PIN) and SDE_04 (security question/answer).

These patterns are self-contextual: the credential keyword is part of the
match, so no separate context window is needed.
"""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer

_I = re.IGNORECASE


class PasswordRecognizer(PatternRecognizer):
    """SDE_09: password / passcode / PIN value following its keyword.

    Anchors: every keyword arm below starts with ``pass`` (password, passwd,
    pass code, pass phrase, passphrase) except ``pwd``, and the second pattern
    needs ``pin``. No keyword, no match.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_09",
            [
                PatternDef(
                    r"(?:password|passwd|pwd|pass\s?code|pass\s?phrase|passphrase)"
                    r"\s*(?:is|was|[:=])\s*"
                    r"(\S{3,64})",
                    0.90,
                    _I,
                ),
                PatternDef(
                    r"\bpin(?:\s?(?:number|code))?\s*(?:is|was|[:=])\s*"
                    r"([0-9OoIl][0-9OoIl \-]{2,14}[0-9OoIl])",
                    0.90,
                    _I,
                ),
            ],
            anchors=("pass", "pwd", "pin"),
            match_group=1,
        )


class SecurityQaRecognizer(PatternRecognizer):
    """SDE_04: challenge/security question and answer values.

    Anchors: the first two patterns need one of security/secret/challenge; the
    third needs one of the seven canned prompts, of which ``mother's maiden
    name`` contributes the literal ``maiden name`` (the apostrophe is
    optional, the rest is not).
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_04",
            [
                # the answer value after "security answer:" etc.
                PatternDef(
                    r"(?:security|secret|challenge)\s+answer\s*(?:is|was|[:=])\s*"
                    r"(\S(?:[^\n.;]{0,60}?\S)?)(?=[\n.;]|$)",
                    0.85,
                    _I,
                ),
                # the question text after "security question:" etc.
                PatternDef(
                    r"(?:security|secret|challenge)\s+question\s*[:=]\s*"
                    r"(\S(?:[^\n]{0,100}?\S)?)(?=\n|$|\?)",
                    0.80,
                    _I,
                ),
                # inline Q&A: "mother's maiden name: Smith" style prompts
                PatternDef(
                    r"(?:mother'?s maiden name|first pet|city of birth|"
                    r"favorite teacher|childhood friend|first car|first school)"
                    r"\s*(?:is|was|[:=])\s*"
                    r"(\S(?:[^\n.;,]{0,40}?\S)?)(?=[\n.;,]|$)",
                    0.80,
                    _I,
                ),
            ],
            anchors=(
                "security", "secret", "challenge", "maiden name", "first pet",
                "city of birth", "favorite teacher", "childhood friend",
                "first car", "first school",
            ),
            match_group=1,
        )
