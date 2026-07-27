"""Homoglyph / confusable character mappings that NFKC does not cover.

Only characters whose NFKC form differs from the intended Latin/ASCII
equivalent are listed (NFKC already handles fullwidth forms, ligatures and
most compatibility characters). Escapes are used throughout so the file
contains no invisible or visually ambiguous literals.

NOTE: OCR letter<->digit confusions (B->8, S->5, G->6, Z->2, q->9) are
deliberately NOT mapped here. This module runs globally on all text, and
rewriting every ``B`` to ``8`` in free prose would be catastrophic. Those
substitutions live only inside checksum/context-gated recognizer patterns
(see ``recognizers/charset.py``), where a validator rejects the false
positives they invite.
"""
from __future__ import annotations

CONFUSABLES: dict[str, str] = {
    # Cyrillic lowercase lookalikes
    "а": "a",  # CYRILLIC SMALL A
    "е": "e",  # CYRILLIC SMALL IE
    "ё": "e",  # CYRILLIC SMALL IO
    "о": "o",  # CYRILLIC SMALL O
    "с": "c",  # CYRILLIC SMALL ES
    "р": "p",  # CYRILLIC SMALL ER
    "х": "x",  # CYRILLIC SMALL HA
    "у": "y",  # CYRILLIC SMALL U
    "і": "i",  # CYRILLIC SMALL BYELORUSSIAN-UKRAINIAN I
    "ј": "j",  # CYRILLIC SMALL JE
    "һ": "h",  # CYRILLIC SMALL SHHA
    "ѕ": "s",  # CYRILLIC SMALL DZE
    "к": "k",  # CYRILLIC SMALL KA
    "м": "m",  # CYRILLIC SMALL EM
    "т": "t",  # CYRILLIC SMALL TE
    # Cyrillic uppercase lookalikes
    "А": "A",
    "В": "B",
    "Е": "E",
    "К": "K",
    "М": "M",
    "Н": "H",
    "О": "O",
    "Р": "P",
    "С": "C",
    "Т": "T",
    "Х": "X",
    "У": "Y",
    "І": "I",
    "Ѕ": "S",
    "Ј": "J",
    # Greek lookalikes
    "α": "a",  # alpha
    "ο": "o",  # omicron
    "ν": "v",  # nu
    "ι": "i",  # iota
    "κ": "k",  # kappa
    "ρ": "p",  # rho
    "τ": "t",  # tau
    "υ": "u",  # upsilon
    "Α": "A",
    "Β": "B",
    "Ε": "E",
    "Ζ": "Z",
    "Η": "H",
    "Ι": "I",
    "Κ": "K",
    "Μ": "M",
    "Ν": "N",
    "Ο": "O",
    "Ρ": "P",
    "Τ": "T",
    "Υ": "Y",
    "Χ": "X",
    # Punctuation NFKC leaves alone
    "‘": "'",  # left single quote
    "’": "'",  # right single quote
    "‚": "'",  # single low-9 quote
    "‛": "'",  # single high-reversed-9 quote
    "“": '"',  # left double quote
    "”": '"',  # right double quote
    "„": '"',  # double low-9 quote
    "‐": "-",  # hyphen
    "‑": "-",  # non-breaking hyphen
    "‒": "-",  # figure dash
    "–": "-",  # en dash
    "—": "-",  # em dash
    "―": "-",  # horizontal bar
    "−": "-",  # minus sign
    "·": ".",  # middle dot (digit-separator obfuscation)
    "•": ".",  # bullet
}

# Characters removed entirely (invisible / directionality controls).
STRIP_CHARS: frozenset[str] = frozenset(
    "\u200b\u200c\u200d\u200e\u200f"  # zero-width space/non-joiner/joiner, LRM, RLM
    "\u2060\ufeff\u00ad"              # word joiner, BOM/ZWNBSP, soft hyphen
    "\u202a\u202b\u202c\u202d\u202e"  # bidi embedding/override controls
    "\u2066\u2067\u2068\u2069"        # bidi isolate controls
)

#: Characters that take up a position in the string and render as nothing, and
#: that are NOT format characters (`Cf`), so the category test above misses
#: them. `U+FE0F`, `U+034F` and `U+3164` inserted mid-value each defeated
#: redaction while leaving the line pixel-identical to the reader.
#:
#: **Not a hand-picked list**: these are exactly the code points the Unicode
#: character database names as a variation selector, the combining grapheme
#: joiner, or a Hangul filler -- the assigned, non-`Cf` half of Unicode's
#: `Default_Ignorable_Code_Point` property. The derivation is
#:
#:     name.startswith("VARIATION SELECTOR-")
#:     or "FREE VARIATION SELECTOR" in name          # the Mongolian four
#:     or name == "COMBINING GRAPHEME JOINER"
#:     or ("HANGUL" in name and name.endswith("FILLER"))
#:
#: and `tests/adversarial/test_unicode_evasion.py` re-runs it against the live
#: `unicodedata` on every test run and asserts it produces exactly this set. So
#: the table cannot go stale silently: a Unicode upgrade that adds a member
#: fails the suite instead of quietly leaving a hole. It is written out rather
#: than derived at import because deriving it costs 142 ms of `unicodedata.name`
#: calls against 51 us to build these ranges -- 2800x -- and this package
#: promises that `import amex_pii_redactor` costs nothing.
#:
#: The `HANGUL` guard in that last clause is load-bearing, not decoration:
#: `endswith("FILLER")` alone also matches DEVANAGARI GAP FILLER, NEWA GAP
#: FILLER, KAWI PUNCTUATION SPACE FILLER and three more, which are visible
#: characters.
#:
#: **Two broader predicates were rejected**, both with measured false
#: positives, and both rejections are pinned as tests:
#:   - every `Mn`/`Me` (1998 code points) turns decomposed `Jos\u00e9` into `Jose`
#:     and mangles Thai, Devanagari, Arabic, Hebrew and Khmer prose;
#:   - `Mn` with combining class 0 (1089 code points) spares Latin, Arabic and
#:     Hebrew but still eats Thai vowel signs (`\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a` -> `\u0e2a\u0e27\u0e2a\u0e14\u0e04\u0e23\u0e1a`),
#:     the Devanagari `\u0940` matra and 20 Khmer marks.
_INVISIBLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x034F, 0x034F),    # COMBINING GRAPHEME JOINER
    (0x115F, 0x1160),    # HANGUL CHOSEONG FILLER, HANGUL JUNGSEONG FILLER
    (0x180B, 0x180D),    # MONGOLIAN FREE VARIATION SELECTOR ONE..THREE
    (0x180F, 0x180F),    # MONGOLIAN FREE VARIATION SELECTOR FOUR
    (0x3164, 0x3164),    # HANGUL FILLER
    (0xFE00, 0xFE0F),    # VARIATION SELECTOR-1..16
    (0xFFA0, 0xFFA0),    # HALFWIDTH HANGUL FILLER
    (0xE0100, 0xE01EF),  # VARIATION SELECTOR-17..256
)

INVISIBLE_MARKS: frozenset[str] = frozenset(
    chr(cp) for lo, hi in _INVISIBLE_RANGES for cp in range(lo, hi + 1)
)
