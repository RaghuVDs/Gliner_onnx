"""Score a spelled-out run rejoined as well as hyphen by hyphen.

``E-L-E-A-N-O-R`` is out of distribution. GLiNER never saw a name written that
way, and its answer is wrong in three separate respects at once. Measured
through ``analyze`` over 24 names spelled out in 5 transcript-shaped framings,
each stated **nowhere else in its document** so propagation has nothing to
propagate from and the model is the only thing that can find them:

=========================  ==========  =========
                           before      after
=========================  ==========  =========
found at all               105 / 120   120 / 120
labelled as a person name   39          70
span covers the whole run   86         120
=========================  ==========  =========

The 66 "before" hits that are *not* a person name are nearly all
``SOCIAL_MEDIA_PROFILE``, and they are the same firing that puts a finding on
``Y-E-S``, ``T-H-A-N-K-S`` and ``C-L-O-S-E-D``: the model maps a hyphenated
letter run to a handle more or less regardless of what the letters spell. The
raw form's recall on spelled names is therefore substantially a blanket rather
than a detector, and the blanket is also the defect.

**The blanket is not removed, and that is the honest half of this.** Scored on
its own the rejoined form fires on 161 of 740 documents pairing real PII with a
spelled acronym, against 436 for the raw form -- so replacing the raw pass would
cut that hole by nearly two thirds. It would also lose ``O-K-O-N-K-W-O``,
``D-E-L-A-C-R-O-I-X`` and ``R-O-S-S-I``: three surnames of the 120 that the
unmodified code redacts and the replacement would leave in the clear. Every
other rewrite in this library is additive for exactly this reason and says so
(:data:`~..recognizers.global_.payment_card._NUMERIC_VIEWS`,
:func:`~..recognizers.global_.payment_card._pan_patterns`) -- the original is
still scanned, so the rewrite can only add -- and ``RedactorConfig``'s
``max_chunk_words`` was rejected outright for leaking two names it also found.
Making the ML path the first pass in the library that can subtract, in exchange
for precision on acronyms, is a trade this library declines everywhere else.

So the pass is additive, and the acronym hole grows with it: **436 of those 740
documents before, 492 after.** ``tests/adversarial/test_spelled_ml.py`` pins
that number as a ceiling so it cannot be read as closed.

**Case is left exactly as the document wrote it**, and that too is measured.
Title-casing the rejoined run (``ELEANOR`` -> ``Eleanor``) scores names higher
and was rejected: on the same 740 documents it fires on **201** against **161**
for the plain rejoin, it turns ``A-T-M``, ``N-O-C`` and ``F-B-I`` into
*stronger* person-name findings than the raw form rather than clean ones, and
scored on its own it loses eight of the 120 names against the plain rejoin's
three.

**Where** the rewrite happens is the rest of the design, and it is deliberately
not a view. A rewritten view is read back through
:meth:`NormalizedText.to_original`, and that offset map is this library's leak
surface -- which is why ``_NUMERIC_VIEWS`` lets only checksum-gated recognizers
near one, and why :func:`~..propagate.restated` restates the rule before
explaining what it puts in place of a checksum. The ML path has no validator and
could not take that exception.

It does not need one. The model is never handed characters: it is handed the
**word list** :func:`~.splitter.split_words` produced, and every span it returns
is a pair of *word indices*. A run is therefore rejoined by rewriting the
``text`` of the words it covers and leaving their ``start`` and ``end`` exactly
as the splitter set them. No new offset map exists, ``to_original`` is called on
the same normalized offsets as before, and ``original[f.start:f.end] ==
f.matched_text`` holds by the mechanism it already held by. What the model reads
changed; what a finding *means* did not.

Three properties keep that checkable, and each has a test:

* **The rule is not restated here.** A run is derived from the matches of
  :data:`~..normalize.dictation._SPELLED_SEPARATOR` itself -- the object the
  dictation view rewrites with -- so this module cannot drift from it, and that
  rule's two documented gaps (a space separator, a two-letter run) are inherited
  rather than re-argued. ``N-O`` is not a spelled run and is not folded.
* **Word boundaries are never invented.** A run is folded only when it begins
  where a word begins and ends where a word ends. ``mrs_V-A-N-C-E`` is one word
  to the splitter and the run inside it is not, so it is left alone rather than
  split: the splitter matches GLiNER's training-time splitter exactly, and a
  fold that disagreed with it would move every word index in the window.
* **Nothing is invented, only joined.** The replacement is the run's own letters
  in order, taken from the document. The property that bounds a wrong rewrite in
  the dictation view -- *no rule invents a character* -- holds here for the same
  reason, and additionally no replacement can contain whitespace, which is what
  keeps one folded word one word to the model as well as to us.
"""
from __future__ import annotations

from ..normalize.dictation import _SPELLED_SEPARATOR
from .splitter import Word


def spelled_runs(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, rejoined)`` for every spelled-out run in ``text``.

    Derived from :data:`_SPELLED_SEPARATOR`'s own matches rather than from a
    pattern of this module's. Each match is exactly one separator character with
    a lone letter either side -- that is what its lookarounds assert and why its
    first possible match position is 1 -- so a run is a maximal chain of matches
    two characters apart, its letters sit at ``m.start() - 1`` and
    ``m.start() + 1``, and it spans ``[first.start() - 1, last.start() + 2)``.
    """
    out: list[tuple[int, int, str]] = []
    letters: list[str] = []
    start = -1
    prev = -3
    for m in _SPELLED_SEPARATOR.finditer(text):
        i = m.start()
        if i != prev + 2:  # a gap wider than one letter starts a new run
            if letters:
                out.append((start, prev + 2, "".join(letters)))
            letters = [text[i - 1]]
            start = i - 1
        letters.append(text[i + 1])
        prev = i
    if letters:
        out.append((start, prev + 2, "".join(letters)))
    return out


def fold_spelled_runs(
    words: list[Word], text: str
) -> tuple[list[Word], tuple[int, ...]]:
    """``words`` with each spelled run rejoined into one word, and where.

    Returns ``(words, ())`` -- the very list it was handed -- when nothing was
    folded, so a caller can tell a document this pass changed from one it did
    not by identity, exactly as :meth:`NormalizedText.derive` does. That is what
    makes this module provably inert on a document containing no spelled run:
    no second inference happens at all.

    The second element is the indices, in the returned list, of the words that
    were folded. The caller needs them because a window containing none of them
    would re-score the document at a different framing for no reason -- and a
    span re-scored at a second framing is exactly the near-miss re-scoring
    ``RedactorConfig.rescore_floor`` documents as a measured precision loss.

    ``start``/``end`` are carried across untouched, so a folded word covers the
    whole run *including its separators* and a finding on it redacts the run
    rather than the letters inside it.
    """
    runs = spelled_runs(text)
    if not runs:
        return words, ()
    # A run is foldable exactly when it begins where a word begins and ends
    # where a word ends; the words between are then contiguous by construction.
    by_start = {w.start: i for i, w in enumerate(words)}
    by_end = {w.end: i for i, w in enumerate(words)}
    folds: list[tuple[int, int, Word]] = []
    for run_start, run_end, joined in runs:
        i = by_start.get(run_start)
        j = by_end.get(run_end)
        if i is None or j is None or j < i:
            # A run inside a word the splitter drew wider -- `mrs_V-A-N-C-E`.
            # Folding it would need a split the model was not trained on.
            continue
        folds.append((i, j, Word(text=joined, start=run_start, end=run_end)))
    if not folds:
        return words, ()
    out: list[Word] = []
    at: list[int] = []
    pos = 0
    for i, j, word in folds:
        out.extend(words[pos:i])
        at.append(len(out))
        out.append(word)
        pos = j + 1
    out.extend(words[pos:])
    return out, tuple(at)
