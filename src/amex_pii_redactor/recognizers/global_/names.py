"""SDE_55: a person's name where an explicit field label announces it.

Person names are otherwise ML-only, and the model is weakest exactly where a
name has no sentence around it. Measured on the ML corpus, failures group by
**sentence template rather than by name**: `Cardmember <name> called about...`
is found every time, while a bare `Name: <name>` line is found once in three —
under *every* model export, including unquantized fp32. Benchmarking fp16,
static QDQ and fp32 showed the gap is not reachable by a better export
(`docs/performance.md`), so the label is the signal to use.

That matters beyond the three spans, because the model's margin here is thin: a
person-name score of 0.3015 against a 0.30 threshold, while quantization noise
alone moves logits by ~0.96 mean-abs. Which labelled names redact should not
depend on the CPU the library happens to run on.
"""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer

_I = re.IGNORECASE

#: A name value: one to three capitalised tokens. The first must be a capital
#: followed by a *lowercase* letter, which is what separates `Tomas` from the
#: placeholders that fill these fields in real data — `TBD`, `N/A`, `NONE`.
#: Later tokens are looser so `O'Rourke` and `Mendez-Ortiz` still qualify.
#: `(?-i:)` throughout because the patterns are IGNORECASE and would otherwise
#: let `[A-Z]` match anything at all.
_NAME = (
    r"((?-i:[A-Z][a-z])[A-Za-z'’-]{0,29}"
    r"(?:[^\S\n]{1,2}(?-i:[A-Z])[A-Za-z'’-]{1,30}){0,2})"
)

#: Labels that name a person and nothing else. A bare `name` is deliberately
#: not here: `file name:`, `field name:`, `host name:` and `brand name:` are all
#: ordinary, and redacting a filename as a person is worse than missing one.
_PERSON_LABEL = (
    r"(?:full|first|last|given|customer|cardmember|member|primary|contact|"
    r"account\s*holder|accountholder|authorized\s*user|beneficiary|"
    r"applicant|employee|patient|surname)"
    r"(?:[^\S\n]*name)?"
)


class NameFieldRecognizer(PatternRecognizer):
    """SDE_55: a name introduced by an explicit field label.

    Two arms, because `name` on its own is only trustworthy at the start of a
    line — where it is a form field — and not mid-sentence, where it is
    usually qualified by something that is not a person.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_55",
            [
                # `Name: Tomas Bergstrom` as its own field, at a line start.
                PatternDef(
                    rf"(?m)^[^\S\n]*name[^\S\n]*[:=][^\S\n]*{_NAME}",
                    0.80,
                    _I,
                ),
                # `Cardmember name: ...`, `account holder = ...` anywhere.
                PatternDef(
                    rf"{_PERSON_LABEL}[^\S\n]*[:=][^\S\n]*{_NAME}",
                    0.80,
                    _I,
                ),
            ],
            anchors=(
                "name", "holder", "beneficiary", "applicant", "employee",
                "patient", "surname", "authorized user",
            ),
            match_group=1,
        )
