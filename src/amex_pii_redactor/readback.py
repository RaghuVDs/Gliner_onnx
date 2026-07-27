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

* **No multi-letter word is read as itself on its own evidence.** A token is a
  single letter, a run of digits, or a word from the vocabulary below. Nothing
  else matches. So `Highsmith` cannot be reconstructed out of `the high smith`,
  and a plain occurrence of a value cannot be re-claimed here -- `propagate`
  owns those. The one word read as its own letters is a month name, and it is
  read the way a run of digits is: as characters that were already sitting
  there, never as evidence anybody spoke. So `May 2026` cannot claim the
  credential `May2026` either — the third property below refuses it, and refuses
  it for the same reason it refuses three cells of a CSV.
* **The whole value or nothing.** A readback that stops halfway matches nothing,
  because the alignment only succeeds having consumed every character. There is
  no partial credit and therefore no way to redact a prefix of some prose that
  happened to start well. The one relaxation is that an *interior grouping
  separator* need not be said aloud — nobody reads the hyphens of an SSN out —
  and it is bounded to two characters and to positions inside the value, so a
  readback still starts and ends exactly where the value does. See
  :data:`_GROUPING_SEPARATORS`.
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
from typing import NamedTuple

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

#: A number word that names more than one digit. `twelve` is `12`, and
#: `thirty-four` is `34` -- the tokenizer splits on the hyphen, so that compound
#: is two tokens and is read as one in :func:`_readings`.
#:
#: This is how a call centre reads an SSN, a PIN, a phone number or a card back,
#: and it is the whole reason a character-at-a-time pass could not reach
#: `triple zero, twelve, thirty-four, zero one`.
#:
#: Note what is deliberately absent. `thousand` and `million` compose into
#: arbitrarily long spoken *quantities* -- `one thousand two hundred and six` --
#: and a readback names a value's digits rather than computing a number. `and`
#: is left out for the reason the symbol table leaves it out: it is ordinary
#: English, and an unrecognized word ends an alignment rather than corrupting
#: one. No word here is ever read as its own letters; `twelve` produces `12` and
#: never `twelve`, so the "no multi-letter word is read as itself" property is
#: untouched by this table.
_NUMBER_WORDS = {
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}

#: The tens that take a unit digit after them, as that leading digit: `thirty`
#: then `four` is `34`. `ten` is absent because `ten four` is not a number, and
#: `zero` is absent from the units below for the same reason.
_TENS_WORDS = {
    "twenty": "2", "thirty": "3", "forty": "4", "fifty": "5",
    "sixty": "6", "seventy": "7", "eighty": "8", "ninety": "9",
}

#: How many times a multiplier repeats the character named after it. `triple
#: zero` is `000`, `double eight` is `88`, `double dollar sign` is `$$`.
#:
#: Only a reading that produces exactly **one** character may be repeated, and
#: that restriction is what stops this becoming arithmetic: `double twelve` has
#: no reading at all, because `1212` is not what anybody means by it. A
#: multiplier also reads the *base* readings of what follows and never the
#: multiplied ones, so `double triple zero` does not nest.
#:
#: A multiplied reading counts as spoken even when what it repeats is a bare
#: digit — `double 5` is `55` — because somebody said `double`. That is exactly
#: what the spoken rule asks: not "were these characters already here" but "did
#: anybody read them out".
_MULTIPLIERS = {"double": 2, "triple": 3, "treble": 3}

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

#: The digit words that may follow a ten or precede `hundred`. Zero does
#: neither, so it is excluded rather than filtered at the call site.
_UNIT_WORDS = {word: d for word, d in _DIGIT_WORDS.items() if d != "0"}

#: Month names, read as their own letters. The only multi-letter word that is,
#: and the exception is narrower than it looks.
#:
#: `Pa$$w0rd_May2026!` is dictated `...underscore, May, 2026, exclamation mark`.
#: Nobody spells a month out, for the same reason nobody reads `2026` as four
#: separate digits -- so a month is read exactly the way a run of digits is,
#: **including the part that does the safety work: it is not evidence anybody
#: spoke.**
#:
#: That is the whole defence of this table, and it is testable rather than
#: rhetorical. `May 2026` in prose reconstructs the credential `May2026`
#: character for character, and is still refused, because no character of it was
#: said out loud -- the third structural property turns it down exactly as it
#: turns down three CSV cells whose digits concatenate into an account number.
#: A month can therefore only ever appear *inside* a readback somebody else
#: proved was spoken, which is what `underscore` and `exclamation mark` do in
#: the line above.
#:
#: Closed and enumerable at 24 entries, which is the other half of the argument.
#: The general form -- any word read as its own letters, marked unspoken -- was
#: measured and rejected; see the commit for what it claimed.
_MONTH_WORDS = frozenset({
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sept", "sep",
    "oct", "nov", "dec",
})

#: Characters of the *value* a readback is allowed not to say out loud.
#:
#: `My Social Security is 000-12-3401` is read back `triple zero, twelve,
#: thirty-four, zero one` -- nobody says the hyphens, because they are how the
#: number is printed and not part of it. Without this the alignment demands a
#: `dash` that was never spoken and the whole readback is refused.
#:
#: Two characters only, and they are the two that *group* an identifier: the
#: hyphen of an SSN or a card number and the space of `3782 822463 10005`. A
#: dot, a slash and a colon are deliberately excluded -- they carry meaning
#: inside an email, an IP and a MAC address rather than formatting a group, and
#: nothing in scope needs them elided. `@`, `_`, `#` and the rest are characters
#: of a credential that a speaker does say, and eliding one would let a readback
#: skip a character of the value it claims to reconstruct.
#:
#: This is the mirror of the rule :mod:`~.normalize.dictation` is bound by.
#: There, every rule removes or shortens a separator and none invents a
#: character. Here the elision is on the *target* rather than the source, which
#: is the safer side of the same trade: the value is fixed and already
#: confirmed, so relaxing it cannot glue two pieces of prose together -- it can
#: only excuse a speaker from reading punctuation aloud.
_GROUPING_SEPARATORS = frozenset("- ")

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
#:
#: Re-measured after the number vocabulary landed, on the same two shapes and
#: the same machine: 0.31 s -> 0.36 s and 0.53 s -> 0.62 s. Several readings are
#: now live at one token (`thirty` is `30` and the first half of `34`), and the
#: memo table absorbs that — the cost is about 15 %, not a different curve.
#: `test_the_new_readings_do_not_backtrack` asserts the curve rather than the
#: constant.
_STEP_BUDGET = 1_000_000


class _Target(NamedTuple):
    """A confirmed value, prepared once for every alignment against it.

    ``elidable`` and ``reach`` are functions of the value alone, and a value is
    tried from every opener position in the document — hundreds of them on a
    long transcript. Recomputing them per candidate is the same mistake
    :func:`_readings` documents avoiding.
    """

    #: The value, lowercased. Readings are matched against this.
    text: str
    #: Positions in ``text`` a readback need not say aloud — see
    #: :data:`_GROUPING_SEPARATORS`.
    elidable: frozenset[int]
    #: Tokens past the opener this value may reach, from :data:`_TOKEN_BUDGET`.
    reach: int


def _target(value: str) -> _Target:
    return _Target(value.lower(), _elidable_positions(value), _reach(value))


def _reach(value: str) -> int:
    return _TOKEN_BUDGET * len(value) + len(_CASE_WORDS)


def _elidable_positions(value: str) -> frozenset[int]:
    """Interior grouping separators of ``value``, by index.

    **Interior** is the whole of the restriction, and it is what keeps the rest
    of the pass unchanged. The first and last characters of a value are never
    elidable, so a readback still has to start and end exactly where the value
    does — which is what :func:`_openers` keys on, and what stops a value like
    `-4471` being claimed by a bare `four four seven one`.
    """
    letters = [i for i, ch in enumerate(value) if ch.isalnum()]
    if len(letters) < 2:
        return frozenset()
    return frozenset(
        i
        for i in range(letters[0] + 1, letters[-1])
        if value[i] in _GROUPING_SEPARATORS
    )


def _consume(target: _Target, vi: int, produced: str) -> int | None:
    """Index past ``produced`` in ``target.text`` from ``vi``, or ``None``.

    A character of the value is matched literally wherever it can be; an
    elidable one is stepped over only when the reading does not say it. The
    preference cannot lose an alignment: eliding a separator and matching it
    literally both advance exactly one position, so the two paths differ only
    when the literal match is impossible.
    """
    for ch in produced:
        while vi < len(target.text) and target.text[vi] != ch and vi in target.elidable:
            vi += 1
        if vi >= len(target.text) or target.text[vi] != ch:
            return None
        vi += 1
    return vi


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
    readings = _all_readings(tokens)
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
        target = _target(value)
        for start_token in openers.get(value[0].lower(), ()):
            if budget[0] <= 0:
                break
            end_token = _align(text, tokens, readings, start_token, target, budget)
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
    target: _Target,
    budget: list[int],
) -> int | None:
    """Index just past the last token that reads ``target``, or ``None``.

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
    limit = min(len(tokens), start_token + target.reach)
    failed: set[tuple[int, int, bool]] = set()

    def walk(ti: int, vi: int, spoken: bool) -> int | None:
        if vi == len(target.text):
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
            nvi = _consume(target, vi, produced)
            if nvi is None:
                continue
            hit = walk(ti + width, nvi, spoken or said)
            if hit is not None:
                return hit
        failed.add((ti, vi, spoken))
        return None

    return walk(start_token, 0, False)


def _readings(tokens: Sequence[tuple[str, int, int]], ti: int) -> Reading:
    """``(characters, tokens consumed, spoken)`` for each reading of token ``ti``.

    Ordered most specific first, so a two-word symbol name is tried before the
    one-word reading of its first half.

    ``spoken`` is false for exactly two readings — a run of digits read as
    itself, and a month name read as its own letters. Those are the characters
    that were already there; everything else is somebody naming a character in
    English.

    Computed once per token for the whole document rather than per candidate
    alignment: with 300 confirmed values and 20 000 tokens the inner loop is
    entered six million times, and recomputing five dict lookups there was the
    whole cost of this pass.
    """
    token = tokens[ti][0].lower()
    out: list[tuple[str, int, bool]] = []
    if ti + 1 < len(tokens):
        following = tokens[ti + 1][0].lower()
        phrase = _SYMBOL_PHRASES.get((token, following))
        if phrase is not None:
            out.append((phrase, 2, True))
        # `thirty` `four` is `34`, and `eight` `hundred` is `800`. Both are two
        # tokens producing one group, and both are listed before the one-token
        # readings of their first word so the longer number is tried first.
        # Neither is exclusive: `thirty` alone is still `30`, and the search
        # goes on to try that if `34` does not fit.
        tens = _TENS_WORDS.get(token)
        unit = _UNIT_WORDS.get(following)
        if tens is not None and unit is not None:
            out.append((tens + unit, 2, True))
        hundreds = _UNIT_WORDS.get(token)
        if hundreds is not None and following == "hundred":
            out.append((hundreds + "00", 2, True))
    if len(token) == 1 and token.isalpha():
        out.append((token, 1, True))
    elif token.isdigit():
        # A whole run: people read `2026` as a year, not as four digits. This is
        # the one reading that is not evidence of anybody having spoken.
        out.append((token, 1, False))
    digit = _DIGIT_WORDS.get(token)
    if digit is not None:
        out.append((digit, 1, True))
    number = _NUMBER_WORDS.get(token)
    if number is not None:
        out.append((number, 1, True))
    letter = _LETTER_WORDS.get(token)
    if letter is not None:
        out.append((letter, 1, True))
    symbol = _SYMBOL_WORDS.get(token)
    if symbol is not None:
        out.append((symbol, 1, True))
    if token in _MONTH_WORDS:
        # The second reading nobody spoke. A month inside a credential is read
        # the way a run of digits is -- characters that were already sitting
        # there -- and :data:`_MONTH_WORDS` is where that is argued.
        out.append((token, 1, False))
    if token in _CASE_WORDS:
        out.append(("", 1, False))
    return tuple(out)


def _all_readings(tokens: Sequence[tuple[str, int, int]]) -> list[Reading]:
    """Every token's readings, with the multiplied ones folded in.

    Two passes, because a multiplier is the one construct whose reading is a
    function of the *next* token's readings rather than of its own text.
    Reading them from the base pass and not from the result is what stops
    `double triple zero` nesting into nine zeros: a multiplier repeats a
    character somebody named, and `triple zero` is not a character.
    """
    base = [_readings(tokens, ti) for ti in range(len(tokens))]
    out = list(base)
    for ti, (raw, _, _) in enumerate(tokens):
        times = _MULTIPLIERS.get(raw.lower())
        if times is None or ti + 1 >= len(tokens):
            continue
        repeated = tuple(
            (produced * times, 1 + width, True)
            for produced, width, _ in base[ti + 1]
            if len(produced) == 1
        )
        if repeated:
            out[ti] = repeated + base[ti]
    return out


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
