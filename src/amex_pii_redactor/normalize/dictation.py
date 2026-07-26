"""Dictation view: rewrites data the way people read it aloud.

Call transcripts and dictated records spell things out and pause mid-number, and
neither survives a pattern grammar written for typed text::

    e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m
    That's E-L-E-A-N-O-R... Vance, V-A-N-C-E
    the card number is 3782... 822463... 10005

Both are **surface noise around an intact value**, so both are fixed the way the
de-obfuscation view fixes ``(at)``: derive a rewritten view through
:meth:`NormalizedText.derive`, which carries an exact character map back to the
original, and leave the recognizers alone.

Every rule here **removes or shortens a separator**; not one of them invents a
character. That is deliberate, and it is the property that bounds the damage a
wrong rewrite can do: a rule that only deletes separators can glue two values
together, which the validators reject, but it can never manufacture the digits
or the ``@`` that an entity is made of.

Composition matters and is load-bearing. The engine derives the de-obfuscated
view **from this one**, so the spelled-out address above collapses to
``eleanor dot vance at example dot com`` here and only then becomes
``eleanor.vance@example.com``. Neither view alone reaches it.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from re import Pattern

from .normalizer import NormalizedText

#: One separator between two dictated letters -- hyphen or dot, deliberately
#: **not** space.
#:
#: Space is how people spell aloud too (`E L E A N O R`), and an earlier version
#: allowed it. But a space-separated run cannot be told apart from ordinary
#: prose that happens to have short words: `I a m fine` collapsed to `Iam fine`
#: and `we go t o t h e shop` to `we go tothe shop`. That was harmless only
#: because four recognizers read this view, and the standard view is always
#: scanned as well -- meaning the next recognizer added to `DICTATION_VIEW`
#: would silently inherit the hazard.
#:
#: Dropping space costs nothing measured: the transcript that motivated this
#: view spells with hyphens, and every corpus number is unchanged without it.
#: A latent trap that buys nothing is not a trade.
#:
#: Single characters only: the
#: lookarounds that decide whether a separator sits inside a spelled-out run
#: have to be fixed-width, and every form the transcripts actually contain
#: (``e-l-e-a-n-o-r``, ``E L E A N O R``, ``e.l.e.a.n.o.r``) uses one. ``E. L.
#: E.``, whose separator is two characters, is a known gap rather than a silent
#: one. Dash variants are already ASCII ``-`` by the time this runs -- the
#: standard view maps them -- so listing the ASCII hyphen is exhaustive.
_LETTER_SEP = r"[\-.]"

#: What may not sit against a letter for that letter to be a token of its own.
#: The apostrophe is in here because of ``That's E-L-E-A-N-O-R``: without it the
#: ``s`` of a possessive reads as a lone letter, the space after it reads as a
#: separator, and the run swallows the word in front of it to give
#: ``That'sELEANOR``. ``O'Rourke`` is the same shape from the other side.
_GLUE = r"A-Za-z0-9'’"

#: A single letter, and the assertions that make it *single*, written from the
#: position **after** the separator (see :data:`_SPELLED_SEPARATOR` for why).
#: ``(?<=[A-Za-z]…)`` alone would accept the ``a`` of ``Coca-Cola``; the negative
#: lookbehind is what requires the neighbouring character to be none of
#: :data:`_GLUE`.
_LONE_LEFT = rf"(?<=[A-Za-z]{_LETTER_SEP})(?<![{_GLUE}][A-Za-z]{_LETTER_SEP})"
_LONE_RIGHT = rf"(?=[A-Za-z](?![{_GLUE}]))"

#: A separator inside a run of **three or more** single letters, which is the
#: whole rule: two single letters is every hyphenated word in the language
#: (``e-mail``, ``X-Ray``, ``T-Mobile``, ``A-1``, ``Coca-Cola``), three is
#: somebody spelling a name.
#:
#: **The separator is consumed first and every assertion reads from behind it.**
#: That ordering is worth 3.4x and nothing else: a pattern that opens with a
#: lookbehind has no first character, so the engine walks the document position
#: by position, while one that opens with a character class prescans for it in C
#: and lands only on the ~2-18% of positions that could possibly match. Written
#: the natural way round this pass cost 3.49 ms per 200 KB of prose; this way it
#: costs 1.13 ms, and on field-name data 3.36 -> 0.91 ms. The two forms were
#: checked identical over 200 000 random strings before the swap.
#:
#: The third letter may be on either side, so a run collapses from either end.
#: Both branches are still evaluated against the position *left* of the
#: separator -- which is what the extra ``_LETTER_SEP`` in each lookbehind pays
#: for. Reading one character too far right instead leaves the last separator of
#: every run in place: ``e-l-e-a-n-o-r`` came out as ``eleano-r``, which is worse
#: than not collapsing at all, because it is a shape no recognizer expects and no
#: test would have thought to assert.
#:
#: The third letter has to be lone as well, which is the whole of the second
#: assertion in each branch. Checking only that *a* letter sits there counts the
#: ``d`` of ``and`` as the third member of a run, so ``and a T-Mobile`` collapsed
#: to ``and aT-Mobile``: two ordinary words and a brand, rewritten because one
#: article stood between them.
#:
#: Note what is matched: the separator alone, replaced by the empty string. The
#: letters are never touched, so ``derive`` maps each surviving letter back to
#: the one original character it came from and only the deleted separators fold.
_SPELLED_SEPARATOR = re.compile(
    rf"{_LETTER_SEP}"
    rf"{_LONE_LEFT}"
    rf"{_LONE_RIGHT}"
    rf"(?:(?<=[A-Za-z]{_LETTER_SEP}[A-Za-z]{_LETTER_SEP})"
    rf"(?<![{_GLUE}][A-Za-z]{_LETTER_SEP}[A-Za-z]{_LETTER_SEP})"
    rf"|(?=[A-Za-z]{_LETTER_SEP}[A-Za-z](?![{_GLUE}])))"
)

#: An interrupted digit group: ``3782... 822463... 10005``.
#:
#: This is fixed **in the view and not in** ``charset.SEP_RUN`` because widening
#: that class is exactly what caused a measured leak. A greedy run crossed
#: ``". logged"``, built an over-long candidate that failed Luhn, and -- because
#: ``finditer`` resumes past a match the validator rejected -- deleted the valid
#: PAN inside it. Recall got *worse*; see ``docs/recognizers.md``. A view cannot
#: do that, because the standard view is scanned as well and still yields every
#: span it yielded before, so a rewritten view can only ever add candidates.
#:
#: Three conditions, and each one is a false positive that would otherwise be
#: invited:
#:
#: - **Four or more characters.** ``SEP_RUN`` already crosses one to three, so
#:   anything shorter is handled and rewriting it would change results on text
#:   this rule is not aimed at. ``"... "`` is four, which is the whole gap.
#: - **A dot in the run.** A dot is the pause; four or more *spaces* is column
#:   alignment, and gluing two fixed-width columns into one candidate is how a
#:   report becomes a false PAN. Because the run is drawn from ``[ \t.]``,
#:   everything before its first dot is whitespace, so ``(?=[ \t]{0,8}\.)`` says
#:   exactly "there is a dot in here" and says it without a second scan.
#: - **Three digits on each side.** People dictate numbers in groups of three or
#:   more. ``at 14:32... 5551234`` is a clock and ``1.2.3... 456`` is a version
#:   string; both are refused because the group before the pause is too short to
#:   be a dictated one.
#:
#: Newlines are excluded deliberately: a line break between two numbers says they
#: are different numbers, which is the opposite of a pause.
#:
#: The replacement is a single space rather than the empty string. It stays
#: inside ``SEP_RUN`` so the existing candidate grammar crosses it unchanged, and
#: it does not assert an adjacency the speaker never uttered.
_DIGIT_PAUSE = re.compile(r"(?<=[0-9]{3})(?=[ \t]{0,8}\.)[ \t.]{4,24}(?=[0-9]{3})")

#: ``(pattern, replacement, required literals)`` -- the same shape as
#: ``deobfuscate._DEOBF_RULES``. At least one literal occurs in every match of
#: its pattern, so a document containing none of them cannot be rewritten by
#: that rule and the pass over it is skipped.
#:
#: This literal set is a weaker filter than the de-obfuscation view's
#: ``" dot "``, and it earns its place somewhere else: on the ``redact_file``
#: tabular path ``analyze`` is called per *cell*, and a cell holding
#: ``378282246310005`` or ``Eleanor`` contains no separator at all. That is
#: thousands of documents per file skipping the pass, not one.
_DICTATION_RULES: tuple[tuple[Pattern[str], str, tuple[str, ...]], ...] = (
    (_SPELLED_SEPARATOR, "", ("-", ".", " ")),
    (_DIGIT_PAUSE, " ", (".",)),
)


def _applicable(norm: NormalizedText) -> Iterator[tuple[Pattern[str], str]]:
    """The rules whose required literal is present, in declaration order."""
    low = norm.text_lower
    for pattern, repl, literals in _DICTATION_RULES:
        # A pure optimization: a rule whose literal is absent could not have
        # matched anyway, so skipping it cannot change a single finding.
        if not any(lit in low for lit in literals):
            continue
        yield pattern, repl


def dictate(norm: NormalizedText) -> NormalizedText:
    """Derive the dictation view from the standard normalized view.

    Returns ``norm`` itself when no rule rewrote anything, so the caller can
    tell a view that adds nothing from one that does -- and so a document with
    no dictated construct in it is provably unaffected by this module.
    """
    return norm.derive(_applicable(norm))
