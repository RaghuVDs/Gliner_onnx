"""SDE_02: IBAN — the international form of a bank account number.

Two recognizers over one candidate grammar, split by what gets to vouch for
the value. That split is the whole design:

- :class:`IbanRecognizer` is **checksum-gated**. ISO 7064 MOD-97-10 plus the
  IBAN registry's per-country length is a real validator, so the pattern is
  free to cast a wide net — grouping spaces and all — and needs no context
  word. This is the same trade `AmexPanRecognizer` makes with Luhn and
  `RoutingNumberRecognizer` makes with the ABA weighted sum, and it is the
  strongest shape of recognizer this codebase has.
- :class:`IbanShapeRecognizer` is **context-gated**, for tokens that are
  written as an IBAN but cannot pass MOD-97. It exists because that is what
  real traffic contains: every IBAN in the reference call transcript is a
  `US..` value, and the United States issues no IBANs, so all five fail the
  checksum. Redaction still has to remove them.

The two never both claim a candidate — the shape arm rejects anything the
checksum arm accepts — so a value has exactly one score and one explanation.

They deliberately do **not** use ``share_scan``. It would memoize only the
compact pattern, and the shape arm is context-required, so on a document with
no IBAN wording it short-circuits before scanning at all — there is nothing to
share. ``share_scan`` stays what its tests say it is: the PAN pair's
optimization.
"""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer
from ..validators import iban_country_exists, iban_valid

#: Upper-case only, deliberately. An IBAN is printed upper case by every
#: standard that describes one, and a case-insensitive 15-34 character
#: alphanumeric run is precisely the "generic shape" that this codebase has
#: twice had to retro-fit guards onto.
_IBAN_COMPACT = r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}(?![A-Za-z0-9])"

#: The printed form: four-character groups. Each repetition must consume its
#: own separator *and* exactly four characters, so there is no ambiguity for
#: the engine to backtrack through — the bound is what keeps this linear.
_IBAN_GROUPED = (
    r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}"
    r"(?:[ \-][A-Z0-9]{4}){2,7}(?:[ \-][A-Z0-9]{1,3})?"
    r"(?![A-Za-z0-9])"
)

#: Grouping separators only. Deliberately not ``charset.SEPARATOR_CHARS``: an
#: IBAN is written with spaces or hyphens, and admitting ``.`` or ``/`` here
#: would let a candidate reach across a sentence boundary for no recall.
_GROUP_SEPARATORS = str.maketrans("", "", " -")

_IBAN_CONTEXT = (
    "iban", "international bank account", "international bank account number",
    "bank account", "account number", "wire", "swift",
)


def _canonical(match: re.Match[str]) -> str:
    return match.group().translate(_GROUP_SEPARATORS)


class IbanRecognizer(PatternRecognizer):
    """IBAN with a valid MOD-97-10 check — no context word required.

    Scored at 0.90 like the other checksum-gated elements. The span is the
    whole IBAN including its country code and check digits, which is the point:
    `BankAccountRecognizer` already claims the digit tail of
    `US33CHEM00000012345678` and leaves `US33CHEM` in the clear. Both findings
    are SDE_02 and therefore the same P1 risk, so overlap resolution breaks the
    tie on span length and this one wins the whole token.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            [PatternDef(_IBAN_COMPACT, 0.90), PatternDef(_IBAN_GROUPED, 0.90)],
            context_words=_IBAN_CONTEXT,
            context_boost=0.10,
            context_window=(48, 12),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        return iban_valid(_canonical(match))


class IbanShapeRecognizer(PatternRecognizer):
    """IBAN-shaped token that fails MOD-97 — context required.

    The weak half of the pair, and it is scored and gated like every other weak
    shape here: base below ``pattern_threshold`` so only a context word
    promotes it, and a value guard beyond the shape — the leading pair must be
    a real ISO 3166-1 country code.

    Only the compact pattern. The grouped one is safe for the checksum arm
    precisely because MOD-97 rejects the wrong spans it collects; without a
    checksum, letting a candidate span grouping spaces would be the wide net
    with nothing underneath it.

    The context list is this element's existing one. `iban` is a rare and
    unambiguous word and carries every value in the reference transcript on its
    own; `bank account`, `account number`, `wire` and `swift` are already
    SDE_02's context words on the domestic arms, and they are what a document
    that writes an IBAN without naming it uses instead. They are safe here
    because they cannot promote anything the shape and the country code have
    not already accepted.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            [PatternDef(_IBAN_COMPACT, 0.45)],
            context_words=_IBAN_CONTEXT,
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        value = _canonical(match)
        # The checksum arm owns anything it can prove. Rejecting it here keeps
        # one candidate to one recognizer, so a valid IBAN can never be
        # reported at the weak arm's score.
        return iban_country_exists(value) and not iban_valid(value)
