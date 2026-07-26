"""SDE_56: insurance policy / certificate numbers.

A weak shape by construction. `INS-POL-881920-A` is a hyphenated alphanumeric
token, and so is half of every part number, invoice and build tag, so this is
built the way the other weak shapes here are built and carries the guards that
were retro-fitted to them after they redacted `merchant` and `unusually`:

- **Context required**, on the multi-word terms only. Bare `policy` and bare
  `insurance` are deliberately absent: "our refund policy" and "the insurance
  team" are ordinary English, and a context word that common turns the
  recognizer loose on the sentence describing the value instead of the value.
- **A value guard beyond the shape**: the token must contain a digit *and* a
  letter. The digit is the rule that took the generic identifier shapes from
  0.882 to 0.982 precision. The letter is what rejects `2026-07-24` — a date
  sitting next to `policy number` — which the digit rule alone cannot do,
  because a date is nothing but digits and hyphens.

Bare all-digit policy numbers are the accepted gap, and are pinned as a test
rather than left to be discovered. They exist in the world, but a 6-14 digit
run promoted by a nearby context word is the precise shape that produced 80
false positives the last time it was tried, and this element is P3.
"""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer

#: `INS-POL-881920-A`, `POL-2026-4471`, `HLTH-88192-B`. Every repetition must
#: consume its own hyphen and at least one character, so there is nothing
#: ambiguous for the engine to backtrack through, and the {1,4} bound is what
#: keeps a long hyphenated run linear rather than exponential.
_POLICY_HYPHENATED = (
    r"(?<![A-Za-z0-9\-])[A-Za-z0-9]{1,20}(?:-[A-Za-z0-9]{1,20}){1,4}(?![A-Za-z0-9\-])"
)

#: A letter prefix glued to digits: `POL8819204`, `WPH00477120`.
_POLICY_PREFIXED = r"(?<![A-Za-z0-9\-])[A-Za-z]{2,6}[0-9]{5,14}(?![A-Za-z0-9\-])"


class InsurancePolicyRecognizer(PatternRecognizer):
    """SDE_56: insurance policy number — weak shape, context required."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_56",
            [
                PatternDef(_POLICY_HYPHENATED, 0.45),
                PatternDef(_POLICY_PREFIXED, 0.45),
            ],
            context_words=(
                "policy number", "policy no", "policy #", "policy id",
                "policy num", "insurance policy", "insurance id",
                "insurance number", "insurer", "policyholder",
                "coverage number", "certificate number", "group number",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        value = match.group()
        if len(value) < 6:
            return False
        has_digit = has_alpha = False
        for ch in value:
            if ch.isdigit():
                has_digit = True
            elif ch.isalpha():
                has_alpha = True
            if has_digit and has_alpha:
                return True
        return False
