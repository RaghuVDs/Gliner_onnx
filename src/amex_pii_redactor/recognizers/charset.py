"""Messy-tolerant matching primitives shared by all pattern recognizers.

Two layers cooperate to stay both robust and precise on OCR'd / transcript
text:

1. A regex-level **digit class** casts a wide net over OCR and separator noise
   (e.g. ``S`` for ``5``, ``!`` between groups).
2. A validator-level **canonicalizer** collapses that noise back to plain
   digits so a checksum / structural gate can accept or reject the candidate.

The aggressive letter map (``B S G Z q``) is deliberately NOT part of the
global normalizer (``normalize/confusables.py``): rewriting every ``B`` to
``8`` in free text would be catastrophic. It lives only inside recognizer
patterns that are gated by a checksum or a required context word.
"""
from __future__ import annotations

# --- lookalike inventories -------------------------------------------------
# ALWAYS-ON conservative map: shapes that are digits far more often than
# letters, safe to accept even without a checksum gate.
CONSERVATIVE_MAP: dict[str, str] = {"O": "0", "o": "0", "l": "1", "I": "1"}

# GATED aggressive map: only legal when a checksum or required-context gate
# follows. Upper B/S/G/Z are the canonical OCR<->digit confusions; lower q for
# 9. Vowels (A/E/U) and most letters are deliberately EXCLUDED so an English
# word cannot form a digit-shaped run.
AGGRESSIVE_MAP: dict[str, str] = {"B": "8", "S": "5", "G": "6", "Z": "2", "q": "9"}

# Separators tolerated *between* digit groups of an obfuscated identifier.
# Superset of the historical validator separators plus "!" (OCR noise, e.g.
# the transcript form "456!12..7890").
SEPARATOR_CHARS: frozenset[str] = frozenset(" \t.-_/\\!")

# The same list plus a pipe and a tilde -- "it can be any special char" was the
# user's phrasing, and `3782 | 822463 | 10005` and `3782~822463~10005` reached
# the recognizers as three unrelated numbers.
#
# **This set is legal only inside a checksum-gated arm**, and that is not
# stylistic. A wider separator class buys recall by letting a candidate reach
# further, which is the same thing as letting it reach into the *next* number;
# Luhn is what rejects a wrong join, and where there is no checksum a wrong
# join is a false positive with nothing behind it. So no context-only shape arm
# gets this, and `canonicalize_digits` keeps it behind an explicit `wide=`
# rather than folding it into the default table -- a recognizer has to ask.
#
# **The comma is deliberately absent, and it was tried.** `3782, 822463, 10005`
# was reported alongside the other three and it is the one that cannot be made
# safe, because in the data where it appears most it is not a separator at all
# -- it is the field delimiter. Admitting it cost `corpus_tabular.jsonl` eight
# true positives and eight false positives in one measurement:
#
#     4063222519459677,584      a 16-digit PAN joined to the next CSV column,
#                               19 digits, valid Visa length, passes Luhn --
#                               and it *wins* the overlap on span length, so
#                               the correct 16-digit finding is deleted
#     533-7126,267-97-4646      the tail of a phone number joined across the
#                               delimiter to an SSN, reported as SDE_03
#     -40-3012                  what was left of that SSN afterwards
#
# exact P 0.994 -> 0.978, R 0.705 -> 0.693. The checksum is not enough: about
# one arbitrary sixteen-digit run in forty-six satisfies a real BIN, a real
# length and Luhn together, and a column boundary produces far more than
# forty-six candidates in a file. Every other widening here left all ten
# corpora unchanged; this one did not, so it is not shipped.
WIDE_SEPARATOR_CHARS: frozenset[str] = SEPARATOR_CHARS | frozenset("|~")

# --- regex fragments (spliced into recognizer patterns) --------------------
DIGIT_CONS = "0-9OoIl"  # char-class BODY (no brackets)
DIGIT_AGGR = "0-9OoIlBSGZq"  # char-class BODY (no brackets)
LOOKALIKE_CONS = "OoIl"  # the same bodies with the real digits removed —
LOOKALIKE_AGGR = "OoIlBSGZq"  # i.e. only the letters that stand in for digits
SEP = r"[ \t.\-_/\\!]"  # exactly one separator char
SEP_RUN = r"[ \t.\-_/\\!]{0,3}"  # BOUNDED optional run (0..3) between digit groups
SEP_REQ = r"[ \t.\-_/\\!]{1,3}"  # BOUNDED required run (1..3) — where a separator must exist

#: The wide run: `WIDE_SEPARATOR_CHARS`, and **four** rather than three.
#: `3782 -- 822463 -- 10005` joins with space-hyphen-hyphen-space, which is four
#: characters, so the bound is what that form needs and not the class.
#: Checksum-gated arms only — see `WIDE_SEPARATOR_CHARS`.
#:
#: Still bounded, and the class is still disjoint from every digit class, so
#: there is no string the engine can split two ways and nothing to backtrack
#: through. `test_separator_widening.py` asserts that as a scaling property
#: rather than as a claim about the regex.
SEP_RUN_WIDE = r"[ \t.\-_/\\!|~]{0,4}"

# Separator deletion and lookalike mapping fold into ONE table because the two
# key sets are disjoint: no separator is a lookalike and no lookalike is a
# separator. str.translate then does the whole canonicalization in C, on the
# hot path of every checksum-gated recognizer.
_DROP_SEPARATORS: dict[int, str | None] = dict.fromkeys(map(ord, SEPARATOR_CHARS))
_DROP_WIDE: dict[int, str | None] = dict.fromkeys(map(ord, WIDE_SEPARATOR_CHARS))


def _table(lookalikes: dict[str, str], *, wide: bool = False) -> dict[int, str | None]:
    return {
        **(_DROP_WIDE if wide else _DROP_SEPARATORS),
        **{ord(k): v for k, v in lookalikes.items()},
    }


_AGGRESSIVE_ALL = {**CONSERVATIVE_MAP, **AGGRESSIVE_MAP}
#: Four tables rather than a branch per character: the choice is made once per
#: candidate, and `str.translate` then does the whole canonicalization in C.
_TABLES: dict[tuple[bool, bool], dict[int, str | None]] = {
    (False, False): _table(CONSERVATIVE_MAP),
    (True, False): _table(_AGGRESSIVE_ALL),
    (False, True): _table(CONSERVATIVE_MAP, wide=True),
    (True, True): _table(_AGGRESSIVE_ALL, wide=True),
}
_CONS_TT = _TABLES[(False, False)]
_AGGR_TT = _TABLES[(True, False)]


def digit_class(aggressive: bool) -> str:
    """Bracketed digit char class, e.g. ``[0-9OoIl]``.

    ``aggressive=True`` adds ``B S G Z q`` and is ONLY valid inside a pattern
    whose recognizer is checksum- or required-context-gated (the gate is
    enforced in ``PatternRecognizer.__init__``).
    """
    return f"[{DIGIT_AGGR if aggressive else DIGIT_CONS}]"


def digit_class_body(aggressive: bool) -> str:
    """Un-bracketed class body, for splicing into a lookbehind/lookahead."""
    return DIGIT_AGGR if aggressive else DIGIT_CONS


def lookalike_class_body(aggressive: bool) -> str:
    """Un-bracketed class body of the *letters only*, e.g. ``OoIl``."""
    return LOOKALIKE_AGGR if aggressive else LOOKALIKE_CONS


def lookalikes_of(digits: str, aggressive: bool) -> str:
    """Class body of the lookalike letters that canonicalize into ``digits``.

    A recognizer that knows which digits can legally *start* its identifier can
    narrow its edge-tolerant class to the letters that stand for those digits.
    That is free precision — the validator rejects the rest either way — but it
    is bought for the scan cost, which is the reason it exists: a pattern whose
    first character class contains ``o`` and ``l`` is attempted at roughly one
    English character in eight instead of one in fifty.

    Order follows the inventory constants so the generated class is stable
    across runs, which keeps ``ScanInput.shared_pass`` keyed on regex source
    able to recognise two recognizers' patterns as the same pass.
    """
    table = {**CONSERVATIVE_MAP, **AGGRESSIVE_MAP} if aggressive else CONSERVATIVE_MAP
    body = "".join(ch for ch in lookalike_class_body(aggressive) if table[ch] in digits)
    if not body:
        raise ValueError(
            f"no {'aggressive' if aggressive else 'conservative'} lookalike letter "
            f"canonicalizes into any of {digits!r}; the caller has no tolerant edge "
            f"to build and should not ask for one"
        )
    return body


def head_lookalike(aggressive: bool, *, letters: str | None = None, guard: str = "") -> str:
    """A lookalike letter allowed as a candidate's FIRST character.

    Two conditions, and both are load-bearing — dropping either re-opens a
    failure that has already been measured:

    - ``(?<![A-Za-z0-9…])`` — the letter must *begin a token*. This is the
      "card no 4111111111111111" defence: the ``o`` of "no" is preceded by a
      letter, so it cannot donate itself to the number. Without it the leftmost
      match starts at that ``o``, canonicalizes to a 17-digit string, fails
      Luhn, and — because ``finditer`` resumes past a match the validator
      rejected — the real PAN is never re-tried. Front glue is a recall bug
      before it is ever a precision bug.
    - ``(?=[digit class])`` — the letter must be *joined* to the number with no
      separator. A number does not start "O 4111 1111"; a standalone lookalike
      word ("I", "Is", "SO") sitting before a number is not its first digit.

    ``letters`` narrows the class — see :func:`lookalikes_of`; the default is
    every lookalike in the tier. ``guard`` adds characters the caller also
    refuses to be preceded by, so a recognizer's own boundary rule (the routing
    number's ``-`` and ``.``) still applies to this branch.
    """
    body = lookalike_class_body(aggressive) if letters is None else letters
    return rf"(?<![A-Za-z0-9{guard}])[{body}](?=[{digit_class_body(aggressive)}])"


def tail_lookalike(aggressive: bool, *, guard: str = "") -> str:
    """A lookalike letter allowed as a candidate's LAST character.

    The mirror of :func:`head_lookalike`, and the reason a previous attempt at
    edge tolerance failed. Relaxing the last character to the plain digit class
    let the greedy separator run cross ``". "`` and take the ``l`` of "logged"
    or the ``S`` of "See", inflating a valid 16-digit PAN to an invalid
    17-digit candidate that then swallowed it: structured F1 1.000 -> 0.998 and
    OCR recall 0.986 -> 0.871, both from *false negatives*.

    ``(?<=[digit class])`` is what fixes it: the trailing letter must be
    adjacent to the previous digit, so no separator run can reach into the next
    word. ``(?![A-Za-z0-9…])`` then requires it to *end* a token, so a letter
    taken from inside a word cannot terminate the match either.
    """
    return rf"(?<=[{digit_class_body(aggressive)}])[{lookalike_class_body(aggressive)}](?![A-Za-z0-9{guard}])"


def canonicalize_digits(
    s: str, *, aggressive: bool = False, wide: bool = False
) -> str | None:
    """Strip tolerated separators and map OCR lookalikes to digits.

    Returns the all-digit string, or ``None`` if any non-separator character
    survives that is not a digit after mapping. This is the precision floor:
    the pattern casts a wide net, and this plus a downstream checksum /
    length / structural gate is what makes the result strict.

    ``wide`` additionally drops ``, | ~``. It is the canonicalizer half of
    ``SEP_RUN_WIDE`` and carries the same restriction: **checksum-gated arms
    only**. Passing it where no pattern admits those characters is a no-op, so
    a recognizer that scans both a strict and a wide pattern can use one
    validator for both.
    """
    digits = s.translate(_TABLES[(aggressive, wide)])
    return digits if digits.isdigit() else None
