"""SDE_09 (password/PIN) and SDE_04 (security question/answer).

These patterns are self-contextual: the credential keyword is part of the
match, so no separate context window is needed.
"""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer

_I = re.IGNORECASE


class PasswordRecognizer(PatternRecognizer):
    """SDE_09: password / passcode / PIN value following its keyword."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_09",
            [
                PatternDef(
                    r"(?:password|passwd|pwd|pass\s?code|pass\s?phrase|passphrase)"
                    r"\s*(?:is|was|[:=])\s*"
                    # A password may well end in '!' or '#', but not in the
                    # punctuation that ends a sentence — `passcode =
                    # m1dnight_Harbor!, valid for` was capturing the comma.
                    r"(\S{2,63}[^\s,;:.]|\S{3})",
                    0.90,
                    _I,
                ),
                PatternDef(
                    r"\bpin(?:\s?(?:number|code))?\s*(?:is|was|[:=])\s*"
                    # The OCR digit tolerance accepts O/o/I/l as digits, which
                    # let `pin is 4333 on the file` run into the next word and
                    # capture `4333 o`. The value must end at a word boundary.
                    r"([0-9OoIl][0-9OoIl \-]{2,14}[0-9OoIl])(?!\w)",
                    0.90,
                    _I,
                ),
            ],
            match_group=1,
        )


class SecurityQaRecognizer(PatternRecognizer):
    """SDE_04: challenge/security question and answer values."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_04",
            [
                # the answer value after "security answer:" etc. A comma ends
                # the answer, as it does for the inline prompts below: without
                # it, `secret answer was Bakersfield, matching what we hold on
                # file` redacted the whole clause. The cost is an answer that
                # genuinely contains a comma, which is truncated rather than
                # missed — over-redaction is not the failure mode that matters.
                PatternDef(
                    r"(?:security|secret|challenge)\s+answer\s*(?:is|was|[:=])\s*"
                    r"(\S(?:[^\n.;,]{0,60}?\S)?)(?=[\n.;,]|$)",
                    0.85,
                    _I,
                ),
                # the question text after "security question:" etc. The label
                # is rarely adjacent to the colon in prose — "the secret
                # question on the profile is:" was not matching at all — so a
                # bounded run of intervening words is allowed.
                PatternDef(
                    r"(?:security|secret|challenge)\s+question\b[^:=\n]{0,40}?[:=]\s*"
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
            match_group=1,
        )
