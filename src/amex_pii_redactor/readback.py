"""A value read back one character at a time.

    it's "<PASSWORD>". Capital T, r, zero, p, one, c, a, l, pound sign,
    2026, exclamation mark.

The credential is masked and then dictated in full in the next breath. This is
the third form of restatement the transcripts contain, after the spelled letter
run (`E-L-E-A-N-O-R`) and the interrupted digit group (`3782... 822463...`), and
it is the one neither of the others can reach: a spelled run only ever produces
letters, and this construct names digits and symbols in English words. `zero`
and `pound sign` are not separators to be deleted -- they are characters that
appear nowhere in the source. :mod:`~.normalize.dictation` may not produce them,
and says so: every rule there removes or shortens a separator and **not one of
them invents a character**, which is the property that bounds the damage a wrong
rewrite can do.

So this is not a view, and that is the whole design. It is a propagation pass
over the original text, gated the same way :func:`~.propagate.restated` is: it
must reconstruct, exactly and in order, a value some recognizer already
confirmed elsewhere in this document. It identifies nothing, invents nothing,
and -- because it never leaves original coordinates -- adds no offset map to the
leak surface at all.

Three structural properties do the safety work, and each is worth stating
because none of them is a threshold anybody has to tune:

* **No multi-letter word is ever read as itself.** A token is a single letter, a
  run of digits, or a word from the vocabulary below. Nothing else matches. So
  `Highsmith` cannot be reconstructed out of `the high smith`, and a plain
  occurrence of a value cannot be re-claimed here -- `propagate` owns those.
* **The whole value or nothing.** A readback that stops halfway matches nothing,
  because the alignment only succeeds having consumed every character. There is
  no partial credit and therefore no way to redact a prefix of some prose that
  happened to start well.
* **Somebody has to have said something.** At least one character must come
  from a spoken token — a single letter, a digit word, a symbol name — and not
  from a run of digits sitting there as digits. Without that rule the pass also
  claims `98,7201938210`, three cells of a CSV whose digits happen to
  concatenate into a confirmed account number, and `12 34 56` for `123456`. It
  is what separates "this was read out" from "these numbers are adjacent", and
  the cost is that a purely regrouped number — `987 201 938 210` — is left to
  the recognizers, which is where it already was.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from .propagate import MIN_PROPAGATION_LENGTH, _identity_bearing, is_distinctive
from .recognizers.base import NO_AMBIENT, AmbientContext
from .result import DetectionSource, Finding

#: Every way one token position may be read: ``(characters, tokens consumed,
#: whether anybody said a character out loud)``.
Reading = tuple[tuple[str, int, bool], ...]

#: How a digit is said.
_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "naught": "0", "nought": "0", "one": "1",
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9",
}

#: A letter whose spoken name is not the letter. Only one, and it is the reason
#: the matcher below is a search and not a scan: `oh` is a zero *and* it is the
#: letter `o`, and nothing local tells the two apart -- only whether the rest of
#: the value goes on to fit. The other spoken letter names (`ex`, `why`, `see`,
#: `are`) are ordinary English words and are deliberately left out; an
#: unrecognized reading loses a readback, an over-eager one claims prose.
_LETTER_WORDS = {"oh": "o"}

#: How a symbol is said in one word. Deliberately excludes the ones that are
#: ordinary English on their own -- `at`, `and`, `bar`, `mark`, `sign`, `point`
#: -- which are reachable only through the two-word phrases below. A vocabulary
#: this small is not a coverage claim; it is what the transcripts actually
#: contain, and an unrecognized word fails the alignment rather than corrupting
#: it.
_SYMBOL_WORDS = {
    "dot": ".", "period": ".", "dash": "-", "hyphen": "-", "underscore": "_",
    "asterisk": "*", "star": "*", "slash": "/", "backslash": "\\",
    "colon": ":", "semicolon": ";", "comma": ",", "apostrophe": "'",
    "percent": "%", "ampersand": "&", "plus": "+", "caret": "^",
    "tilde": "~", "pipe": "|", "hash": "#", "hashtag": "#", "pound": "#",
    "bang": "!", "exclamation": "!", "backtick": "`", "tick": "`",
    "dollar": "$", "equals": "=", "space": " ",
}

#: How a symbol is said in two words. Tried before the one-word reading, so
#: `pound sign` is `#` and never `#` followed by a failed `sign`.
_SYMBOL_PHRASES = {
    ("pound", "sign"): "#", ("hash", "sign"): "#", ("number", "sign"): "#",
    ("exclamation", "mark"): "!", ("exclamation", "point"): "!",
    ("question", "mark"): "?", ("at", "sign"): "@", ("at", "symbol"): "@",
    ("dollar", "sign"): "$", ("percent", "sign"): "%",
    ("plus", "sign"): "+", ("minus", "sign"): "-", ("equals", "sign"): "=",
    ("forward", "slash"): "/", ("back", "slash"): "\\",
    ("double", "quote"): '"', ("single", "quote"): "'",
    ("open", "paren"): "(", ("close", "paren"): ")",
    ("open", "parenthesis"): "(", ("close", "parenthesis"): ")",
    ("open", "bracket"): "[", ("close", "bracket"): "]",
    ("open", "brace"): "{", ("close", "brace"): "}",
    ("less", "than"): "<", ("greater", "than"): ">",
}

#: Words that say something about the *next* character rather than being one.
#: They are skipped, not interpreted: the value being reconstructed already
#: records its own case, so `Capital` has nothing to add and only has to be
#: stepped over. Interpreting it would be a second place for the answer to
#: disagree with itself.
_CASE_WORDS = frozenset(
    {"capital", "cap", "caps", "uppercase", "upper", "lowercase", "lower",
     "small", "big"}
)

#: A token is a run of letters or digits. Everything between tokens is
#: punctuation and space -- the commas of `T, r, zero` -- and is skipped
#: wholesale, which is why no rule here has to enumerate a separator.
_TOKEN = re.compile(r"[^\W_]+")

#: Most punctuation a speaker's commas and pauses can put between two spoken
#: characters, and no more. A newline says the readback ended; a longer gap says
#: whatever follows is a new thought, not the next letter. This bounds the span
#: a successful alignment can claim, which is the only way this pass can
#: over-redact at all.
_MAX_GAP = 16

#: Most tokens one readback may consume, as a multiple of the value's length.
#: Every token either contributes a character or is one of the nine case words,
#: so the bound is generous and exists only to stop a pathological document
#: turning one alignment into a long one.
_TOKEN_BUDGET = 4

#: Alignment steps this pass may spend on one document before it stops looking.
#:
#: The cost is confirmed values x places a readback of each could start, and
#: :func:`_openers` cuts the second term to almost nothing on real text — a
#: 440 KB document of spelled digits costs 0.28 s. What it cannot cut is a
#: document that is *both* full of single-letter tokens and carries hundreds of
#: distinct confirmed values: 300 values over 20 000 such tokens costs 4.3 s
#: unbounded, and no shape of the input makes that impossible.
#:
#: So it is bounded, on the same reasoning as ``rescore_limit``: this bounds the
#: worst case rather than letting a pathological document turn one pass into
#: thousands. Exhausting it degrades to the behaviour before this pass existed,
#: which is the safe direction only because everything found here is a
#: restatement of something already masked — never the sole cover for a value.
#: The realistic documents above use under 1 % of it.
_STEP_BUDGET = 1_000_000


def readback(
    text: str,
    findings: Sequence[Finding],
    *,
    ambient: AmbientContext = NO_AMBIENT,
    min_length: int = MIN_PROPAGATION_LENGTH,
) -> list[Finding]:
    """Every dictated readback, in ``text``, of a value already identified.

    Offsets index ``text`` directly. Returns the new findings only; the caller
    merges and re-resolves, exactly as for :func:`~.propagate.propagate`.
    """
    if not text or not findings:
        return []
    values = _confirmed(findings, min_length)
    if not values:
        return []
    tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]
    if len(tokens) < 2:
        return []
    readings = [_readings(tokens, ti) for ti in range(len(tokens))]
    openers = _openers(readings)
    if not openers:
        return []

    covered = bytearray(len(text))
    for f in findings:
        covered[f.start:f.end] = b"\x01" * (f.end - f.start)

    out: list[Finding] = []
    budget = [_STEP_BUDGET]
    # Longest value first, so a value containing another claims the larger span
    # -- the same ordering, and the same reason, as `propagate`.
    for value, source in sorted(
        values.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        for start_token in openers.get(value[0].lower(), ()):
            if budget[0] <= 0:
                break
            end_token = _align(text, tokens, readings, start_token, value, budget)
            if end_token is None:
                continue
            start = tokens[_with_case_words(text, readings, tokens, start_token)][1]
            end = tokens[end_token - 1][2]
            if end - start <= len(value):
                # Not a readback: the same characters in the same order and no
                # longer than the value is a plain occurrence, and `propagate`
                # claims those under rules this pass does not apply to them.
                continue
            if any(covered[start:end]):
                continue
            if ambient and _different_field(ambient, source, start, end):
                continue
            covered[start:end] = b"\x01" * (end - start)
            out.append(
                Finding(
                    sde_id=source.sde_id,
                    mask=source.mask,
                    start=start,
                    end=end,
                    score=source.score,
                    source=DetectionSource.PROPAGATED,
                    matched_text=text[start:end],
                )
            )
    out.sort(key=lambda f: f.start)
    return out


def _confirmed(
    findings: Sequence[Finding], min_length: int
) -> dict[str, Finding]:
    """Whole values only -- a readback restates all of one, never part.

    No word decomposition, unlike :func:`~.propagate.restated`: a spelled letter
    run is one word by construction, so a word is the only thing it *can*
    restate, while a readback names every character and therefore always has the
    whole value to be checked against. Searching for parts here would loosen the
    gate for nothing.
    """
    best: dict[str, Finding] = {}
    for f in findings:
        value = f.matched_text
        if not _identity_bearing(f.sde_id):
            continue
        if not is_distinctive(value, min_length=min_length):
            continue
        current = best.get(value)
        if current is None or f.score > current.score:
            best[value] = f
    return best


def _align(
    text: str,
    tokens: Sequence[tuple[str, int, int]],
    readings: Sequence[Reading],
    start_token: int,
    value: str,
    budget: list[int],
) -> int | None:
    """Index just past the last token that reads ``value``, or ``None``.

    A memoized search over ``(token, character, spoken)`` rather than a greedy
    scan, because the readings genuinely overlap: `oh` is a zero and it is also
    the letter `o`, and `one` is a digit while `o`, `n`, `e` spelled in a row is
    three letters. Greedy would commit to the first reading and lose a real
    readback to a coin flip. The state space is bounded by tokens x characters,
    so memoizing turns the search from exponential into a table.

    ``spoken`` is in the state rather than checked afterwards because it is a
    property of the *path*: the same tokens can often be read more than one way,
    and only some of those ways involve anybody having said a character out
    loud.
    """
    target = value.lower()
    reach = start_token + _TOKEN_BUDGET * len(value) + len(_CASE_WORDS)
    limit = min(len(tokens), reach)
    failed: set[tuple[int, int, bool]] = set()

    def walk(ti: int, vi: int, spoken: bool) -> int | None:
        if vi == len(target):
            return ti if spoken else None
        budget[0] -= 1
        if budget[0] <= 0 or ti >= limit or (ti, vi, spoken) in failed:
            return None
        if ti > start_token:
            gap = tokens[ti][1] - tokens[ti - 1][2]
            if gap > _MAX_GAP or "\n" in text[tokens[ti - 1][2]:tokens[ti][1]]:
                failed.add((ti, vi, spoken))
                return None
        for produced, width, said in readings[ti]:
            if not target.startswith(produced, vi):
                continue
            hit = walk(ti + width, vi + len(produced), spoken or said)
            if hit is not None:
                return hit
        failed.add((ti, vi, spoken))
        return None

    return walk(start_token, 0, False)


def _readings(tokens: Sequence[tuple[str, int, int]], ti: int) -> Reading:
    """``(characters, tokens consumed, spoken)`` for each reading of token ``ti``.

    Ordered most specific first, so a two-word symbol name is tried before the
    one-word reading of its first half.

    ``spoken`` is false for exactly one reading — a run of digits read as
    itself. Those are the characters that were already there; everything else
    is somebody naming a character in English.

    Computed once per token for the whole document rather than per candidate
    alignment: with 300 confirmed values and 20 000 tokens the inner loop is
    entered six million times, and recomputing five dict lookups there was the
    whole cost of this pass.
    """
    token = tokens[ti][0].lower()
    out: list[tuple[str, int, bool]] = []
    if ti + 1 < len(tokens):
        phrase = _SYMBOL_PHRASES.get((token, tokens[ti + 1][0].lower()))
        if phrase is not None:
            out.append((phrase, 2, True))
    if len(token) == 1 and token.isalpha():
        out.append((token, 1, True))
    elif token.isdigit():
        # A whole run: people read `2026` as a year, not as four digits. This is
        # the one reading that is not evidence of anybody having spoken.
        out.append((token, 1, False))
    digit = _DIGIT_WORDS.get(token)
    if digit is not None:
        out.append((digit, 1, True))
    letter = _LETTER_WORDS.get(token)
    if letter is not None:
        out.append((letter, 1, True))
    symbol = _SYMBOL_WORDS.get(token)
    if symbol is not None:
        out.append((symbol, 1, True))
    if token in _CASE_WORDS:
        out.append(("", 1, False))
    return tuple(out)


def _openers(readings: Sequence[Reading]) -> dict[str, list[int]]:
    """First character -> the token positions that can produce it.

    Without this the pass is ``values x tokens`` alignments, and a document with
    300 confirmed values and 20 000 tokens took 18 seconds. A readback has to
    *start* somewhere, and the character it starts with is known, so nearly
    every one of those pairs can be dismissed without an alignment at all.

    Only characters count, so a case word is not an opener — `Capital` says
    something about the next character and produces none of its own. The span
    of a successful alignment is widened back over it afterwards by
    :func:`_with_case_words`, which is exact and costs nothing per candidate.
    """
    openers: dict[str, list[int]] = {}
    for ti, reading in enumerate(readings):
        for produced, _, _ in reading:
            if produced:
                openers.setdefault(produced[0], []).append(ti)
    return openers


def _with_case_words(
    text: str,
    readings: Sequence[Reading],
    tokens: Sequence[tuple[str, int, int]],
    start_token: int,
) -> int:
    """``start_token``, moved back over any `Capital` immediately before it.

    The modifier belongs to the readback it introduces, and leaving it outside
    the span prints `Capital <PASSWORD>` — which is not a leak, but is a worse
    answer than the one the alignment already knows.

    Bounded by the same gap rule the alignment itself uses, so this can only
    ever widen a span across what a speaker's comma could hold.
    """
    ti = start_token
    while ti > 0 and readings[ti - 1] == (("", 1, False),):
        between = text[tokens[ti - 1][2]:tokens[ti][1]]
        if len(between) > _MAX_GAP or "\n" in between:
            break
        ti -= 1
    return ti


def _different_field(
    ambient: AmbientContext, source: Finding, start: int, end: int
) -> bool:
    """As in :mod:`~.propagate`: only a disagreement blocks a claim."""
    here = ambient.for_span(start, end)
    there = ambient.for_span(source.start, source.end)
    return here is not None and there is not None and here != there
