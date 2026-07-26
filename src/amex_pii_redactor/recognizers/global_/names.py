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

#: Role words that name a person and nothing else. A bare `name` is
#: deliberately not here: `file name:`, `field name:`, `host name:` and `brand
#: name:` are all ordinary, and redacting a filename as a person is worse than
#: missing one.
_PERSON_ROLE = (
    r"(?:full|first|last|given|customer|cardmember|member|primary|contact|"
    r"account\s*holder|accountholder|authorized\s*user|beneficiary|"
    r"applicant|employee|patient|surname)"
)

#: The role as a *form field*, where the word `name` is optional: `Beneficiary:`
#: heading a column is already a person field.
_PERSON_LABEL = rf"{_PERSON_ROLE}(?:[^\S\n]*name)?"

#: Who a spoken name belongs to — a possessive pronoun, or one of the same role
#: words. `the` is not here: `the name of the file is Report` is ordinary, and
#: nothing after `the` bounds how far the label can reach.
_NAME_OWNER = rf"(?:my|his|her|your|our|their|{_PERSON_ROLE})"

#: Qualifiers a speaker puts between the owner and `name`. Bounded and explicit,
#: so `my file name is Report.xlsx` cannot reach the value: `file` is not here,
#: so the pattern needs `name` immediately and does not find it.
#: `maiden` is deliberately absent — `MaidenNameRecognizer` owns SDE_64, and a
#: second recognizer claiming the same span only gives resolution a tie to break.
_NAME_QUALIFIER = r"(?:full|legal|given|first|last|preferred|complete)"


class NameFieldRecognizer(PatternRecognizer):
    """SDE_55: a name introduced by an explicit field label.

    Three arms, because `name` on its own is only trustworthy at the start of a
    line — where it is a form field — and not mid-sentence, where it is
    usually qualified by something that is not a person.

    The third arm is the spoken form of the same field: `my name is Aisha
    Patel`. It requires the word `name` even though the field arms do not,
    because a role noun followed by a copula is a sentence about status rather
    than about a person — `the beneficiary is Trust`, `the applicant is
    Pending`, `the contact is Unknown`, `the employee is Active`. Measured on
    eight such sentences, dropping the `name` requirement produced eight
    findings, every one an ordinary capitalised word.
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
                # `My name is Aisha Patel`, `her legal name was Maria Lopez`,
                # `cardmember name is Priya Raghunathan`. Every run is bounded:
                # the connector is two fixed words, not a gap, so the label
                # cannot reach a capitalised word in the next clause.
                PatternDef(
                    rf"{_NAME_OWNER}[^\S\n]{{1,3}}"
                    rf"(?:{_NAME_QUALIFIER}[^\S\n]{{1,3}})?"
                    rf"name[^\S\n]{{0,3}}(?:is|was)"
                    rf"(?:[^\S\n]{{0,3}}[:=])?[^\S\n]{{1,3}}{_NAME}",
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
