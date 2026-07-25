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
