"""SDE_09 (password/PIN) and SDE_04 (security question/answer).

These patterns are self-contextual: the credential keyword is part of the
match, so no separate context window is needed.
"""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer

_I = re.IGNORECASE

#: A quoted value, matched as a *conditional* pair rather than two optional
#: quotes. Transcripts write `the temporary password is: "Tr0p1cal#2026!"`, and
#: the quotes are the sentence's punctuation, not part of the secret — masking
#: them produces `password is: <PASSWORD>` where the reader can no longer see
#: that a literal was quoted there.
#:
#: ``(?(q)...)`` requires the closing quote *only* when an opening one was
#: taken, so an unterminated quote falls back to the bare grammar and keeps
#: today's span instead of losing the value entirely. The closing set is a
#: class rather than a backreference because a curly pair opens with ``“`` and
#: closes with ``”``.
_OPEN_QUOTE = "(?P<q>[\"'“‘])?"
_CLOSE_QUOTE = "(?(q)[\"'”’])"

#: An unquoted password may not be a bare run of lowercase letters.
#:
#: `password` is a word people write sentences about, and the connector is a
#: verb, so the grammar reaches straight into ordinary English: `The password
#: was changed yesterday` reported `changed`, `Your password is expired`
#: reported `expired`, `password is not set` reported `not`. Six of twelve
#: realistic password sentences produced a finding, every one of them a word
#: from the sentence rather than a secret.
#:
#: A password is not shaped like a word. Every SDE_09 gold value in the corpora
#: carries a digit, a capital or a separator — `Copper#Kettle9`, `Tr0ub4dor&3`,
#: `correct-horse-battery` — and none of the six false positives carries any.
#: That is read off the value, so it needs no list of English words.
#:
#: `(?-i:)` because the pattern is IGNORECASE, which would otherwise let
#: `[a-z]` match `CHANGED` — and, far worse, `Copper#Kettle9`'s leading
#: capital, silently deleting the recognizer. This is the same trap the
#: maiden-name guard fell into; the test below is the one that catches it.
#:
#: Skipped inside quotes: `password: "sunflower"` is a literal by construction,
#: because the writer marked where it starts and ends. That holds where the
#: quote is adjacent to the connector; across a hesitation it does not, and
#: `_BRIDGED_VALUE_IS_NOT_A_PLAIN_WORD` reinstates the test there.
_NOT_A_PLAIN_WORD = r"(?(q)|(?!(?-i:[a-z]{1,63})(?![^\s,;:.])))"

#: What stands between a credential keyword and its value.
#:
#: `password: X` is what a config file writes. Speech does not: it says `the
#: PIN is set to 4920`, `the passcode was reset to X`, `the password is:
#: "X"` — a connector *and* a colon, where the old `(?:is|was|[:=])` accepted
#: exactly one of the two and so matched nothing at all.
#:
#: Explicit phrases, each a fixed run of literal words. A general "any words"
#: gap would let `password` reach a value three clauses away, and a bounded
#: alternation of literals has nothing to backtrack into — the ReDoS tests
#: below hold the ceiling.
_AUX = r"(?:is|was|has\s+been|have\s+been|will\s+be)"
_TO = r"(?:(?:re)?set|changed|updated|rotated)\s+to"
_VERB = rf"(?:{_AUX}\s+{_TO}|{_TO}|{_AUX}\s+now|{_AUX})"

#: Verb, punctuation, or verb-then-punctuation — never neither, so the keyword
#: can still not run straight into an unrelated token. The punctuation run is
#: bounded rather than `\s*` because two adjacent unbounded whitespace runs is
#: the shape that backtracks quadratically on a long space run.
_CONNECT = rf"\s*(?:{_VERB}(?:[^\S\n]{{0,4}}[:=])?|[:=])\s*"

#: Whitespace inside the bridge: bounded, and crossing at most one newline.
#:
#: Bounded because it sits between two other runs, which is the quadratic shape
#: the comment above describes. One newline because a transcript wraps a spoken
#: sentence mid-hesitation — `passcode is...\nlet me see...` is one utterance —
#: while a blank line is a paragraph break and a second speaker turn begins with
#: a timestamp, so neither can be crossed. Measured: allowing the single newline
#: recovers two of twelve positives and adds zero findings across 114k generated
#: negatives; forbidding it loses the transcript case this exists for.
_SP = r"[^\S\n]{0,4}\n?[^\S\n]{0,4}"

#: A pause mark. Never a bare `.`: an ellipsis is a hesitation, a full stop is a
#: sentence boundary, and the bridge may not cross one. `The password is fine.
#: Um, "Hello" was all he said.` is the sentence that requires the distinction.
_PAUSE = r"(?:\.{2,4}|…|,|-{1,2}|–|—)"

#: Discourse fillers, each a fixed run of literal words — the same shape as
#: `_AUX`/`_TO` above, and for the same reason: the *frame* may be a list of
#: literals, the *value* never is. Words that merely happen to sit in a
#: hesitation slot (`right`, `well`, `so`, `okay`, `actually`, `now`, `just`)
#: are deliberately absent; they are ordinary sentence adverbs and would widen
#: the frame towards the "any words" gap that `_VERB`'s comment rejects.
#:
#: `\b` on both ends measured as a no-op over 114k generated negatives — a gap
#: always starts at a determined offset, and the tail of a partly-matched word
#: is never a quote, a pause mark or another filler — but it is what separates a
#: filler *token* from a filler *substring* (`umum`), and it prunes the
#: backtracking of `u[mh]+` on a long run to O(1).
_HESITATION = (
    r"\b(?:let\s+me\s+(?:see|check|look)|hold\s+on|hang\s+on|bear\s+with\s+me|"
    r"one\s+(?:sec|second|moment)|just\s+a\s+(?:sec|second|moment)|"
    r"give\s+me\s+a\s+(?:sec|second|moment)|here\s+we\s+go|"
    r"u[mh]+|erm?|hm+|sorry|wait)\b"
)

#: The copula that re-opens the value after the digression: `...it's "X"`.
_RESTATE = r"\b(?:it'?s|that'?s|it\s+is|that\s+is)\b"

#: The hesitation bridge: what a speaker may put between the connector and the
#: value. `The temporary passcode is... let me see... it's "Tr0p1cal#2026!"`
#: left the secret in the clear, because `_CONNECT` consumes `is` and the value
#: then has to start on the ellipsis.
#:
#: Four atoms, each a pause mark or one closed-set filler, optionally closed by
#: a restating copula. The observed hesitation is three atoms (`...`, `let me
#: see`, `...`); the ceiling is one above it and is a *ceiling*, not a tuned
#: optimum — the new-finding count over 114k generated negatives is identical at
#: 2, 3, 4 and 5 atoms, so the bound is not what buys the safety. The two guards
#: below are. A longer hesitation is a documented miss.
_BRIDGE = (
    rf"(?P<gap>(?:(?:{_PAUSE}|{_HESITATION}){_SP}){{1,4}}(?:{_RESTATE}{_SP})?)?"
)

#: Guard 1: a bridged value must be **quoted**, and the quote must actually have
#: been taken — `(?<=)` rather than a lookahead, because `_OPEN_QUOTE` is
#: optional and will hand the quote back on backtracking, which would report
#: `"fine"` (quotes included) for exactly the sentences this rejects.
#:
#: A quote is the writer marking where the secret starts and ends, which is the
#: same reasoning `_NOT_A_PLAIN_WORD` already uses. Measured over 114k generated
#: negatives: without it the bridge adds 66,574 findings, with it 39,690 — it
#: alone removes every `password is... "Choosing a passphrase"` shape, because a
#: multi-word quoted title cannot close its quote after one `\S` run. It costs
#: the unquoted bridged value: `passcode is... um... Copper#Kettle9` is a miss,
#: and an unquoted value still has the tight connector available.
_BRIDGED_VALUE_IS_QUOTED = "(?(gap)(?<=[\"'“‘])|)"

#: Guard 2: a bridged value may not be a bare lowercase word either.
#:
#: `_NOT_A_PLAIN_WORD` is skipped inside quotes, and across a bridge that is too
#: generous: `The password is... "expired" according to the log` reported
#: `expired`. Quoting is weaker evidence at a distance than it is adjacent to
#: the connector, so the word test is reinstated for bridged values only —
#: strictly narrower than the tight connector, which is the point.
#:
#: The terminator set adds the closing quotes. `_NOT_A_PLAIN_WORD` ends its run
#: at whitespace or sentence punctuation, and inside quotes a run always ends at
#: the quote instead, so the guard is a no-op there without them. With this,
#: the 39,690 above becomes 5,292, and every one of those is `password is...
#: "INC-88213"` — a value with a digit or a separator, which is the class the
#: tight connector already reports today and not a new one.
_BRIDGED_VALUE_IS_NOT_A_PLAIN_WORD = (
    "(?(gap)(?!(?-i:[a-z]{1,63})(?![^\\s,;:.\"'”’]))|)"
)


class PasswordRecognizer(PatternRecognizer):
    """SDE_09: password / passcode / PIN value following its keyword.

    Anchors: every keyword arm below starts with ``pass`` (password, passwd,
    pass code, pass phrase, passphrase) except ``pwd``, and the second pattern
    needs ``pin``. No keyword, no match.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_09",
            [
                PatternDef(
                    r"(?:password|passwd|pwd|pass\s?code|pass\s?phrase|passphrase)"
                    + _CONNECT + _BRIDGE + _OPEN_QUOTE
                    + _BRIDGED_VALUE_IS_QUOTED + _NOT_A_PLAIN_WORD
                    + _BRIDGED_VALUE_IS_NOT_A_PLAIN_WORD +
                    # A password may well end in '!' or '#', but not in the
                    # punctuation that ends a sentence — `passcode =
                    # m1dnight_Harbor!, valid for` was capturing the comma.
                    # ...and it is never *only* punctuation. `The temporary
                    # passcode is... let me see... it's "Tr0p1cal#2026!"`
                    # matched the ellipsis and reported `...` as the password.
                    # Refusing the ellipsis was correct but left the real
                    # passcode in the clear, because the value had to start
                    # where the hesitation did; `_BRIDGE` is what now carries
                    # the grammar across it to the quote.
                    r"(?P<value>(?=\S*[^\W_])\S{2,63}[^\s,;:.]"
                    r"|(?=\S*[^\W_])\S{3})"
                    + _CLOSE_QUOTE,
                    0.90,
                    _I,
                ),
                PatternDef(
                    r"\bpin(?:\s?(?:number|code))?"
                    # The same hesitation, and the same quote guard. Guard 2 is
                    # not applied and would be vacuous: this value grammar is
                    # digits-only, so it can never be a lowercase word. What
                    # replaces it is the grammar itself — measured over 5,040
                    # generated `pin x connector x bridge x number` negatives,
                    # an unguarded bridge adds 2,156 findings in six classes
                    # (`2026 policy`, `1234 5678 is a card`, `10 21 30 are the
                    # retry windows`); with the quote guard, 308 findings in
                    # one class, `pin is... "0000" is not allowed` — which the
                    # tight connector already reports today.
                    + _CONNECT + _BRIDGE + _OPEN_QUOTE
                    + _BRIDGED_VALUE_IS_QUOTED +
                    # The OCR digit tolerance accepts O/o/I/l as digits, which
                    # let `pin is 4333 on the file` run into the next word and
                    # capture `4333 o`. The value must end at a word boundary.
                    r"(?P<value>[0-9OoIl][0-9OoIl \-]{2,14}[0-9OoIl])(?!\w)"
                    + _CLOSE_QUOTE,
                    0.90,
                    _I,
                ),
            ],
            anchors=("pass", "pwd", "pin"),
            match_group="value",
        )


class SecurityQaRecognizer(PatternRecognizer):
    """SDE_04: challenge/security question and answer values.

    Anchors: the first two patterns need one of security/secret/challenge; the
    third needs one of the seven canned prompts, of which ``mother's maiden
    name`` contributes the literal ``maiden name`` (the apostrophe is
    optional, the rest is not).
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_04",
            [
                # the answer value after "security answer:" etc. A comma ends
                # the answer, as it does for the inline prompts below: without
                # it, `secret answer was Bakersfield, matching what we hold on
                # file` redacted the whole clause. The cost is an answer that
                # genuinely contains a comma, which is truncated rather than
                # missed — over-redaction is not the failure mode that matters.
                PatternDef(
                    r"(?:security|secret|challenge)\s+answer\s*(?:is|was|[:=])\s*"
                    r"(\S(?:[^\n.;,]{0,60}?\S)?)(?=[\n.;,]|$)",
                    0.85,
                    _I,
                ),
                # the question text after "security question:" etc. The label
                # is rarely adjacent to the colon in prose — "the secret
                # question on the profile is:" was not matching at all — so a
                # bounded run of intervening words is allowed.
                PatternDef(
                    r"(?:security|secret|challenge)\s+question\b[^:=\n]{0,40}?[:=]\s*"
                    r"(\S(?:[^\n]{0,100}?\S)?)(?=\n|$|\?)",
                    0.80,
                    _I,
                ),
                # inline Q&A: "mother's maiden name: Smith" style prompts
                PatternDef(
                    r"(?:mother'?s maiden name|first pet|city of birth|"
                    r"favorite teacher|childhood friend|first car|first school)"
                    r"\s*(?:is|was|[:=])\s*"
                    r"(\S(?:[^\n.;,]{0,40}?\S)?)(?=[\n.;,]|$)",
                    0.80,
                    _I,
                ),
            ],
            anchors=(
                "security", "secret", "challenge", "maiden name", "first pet",
                "city of birth", "favorite teacher", "childhood friend",
                "first car", "first school",
            ),
            match_group=1,
        )


class MaidenNameRecognizer(PatternRecognizer):
    """SDE_64: mother's maiden name, the classic verification secret.

    Self-contextual like the recognizers above: the phrase is part of the
    match. `SecurityQaRecognizer` already carries "mother's maiden name" as an
    inline prompt, but only where a colon or `is`/`was` follows it, and real
    case notes write "gave her mother's maiden name as Abernathy", "the maiden
    name on the profile reads Kowalczyk", "maiden name, Delgado, and it
    matched". A bounded run of intervening words plus an explicit connector
    covers those without letting the phrase reach an unrelated capitalised
    word: "the maiden name field in Salesforce was empty" does not match,
    because `in` is not a connector and `empty` is not capitalised.

    Exists because the model does not reliably emit this label: measured before
    this recognizer, only 6 of 9 maiden names were redacted at all.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_64",
            [
                PatternDef(
                    r"(?:mother'?s\s+)?maiden\s+name\b"
                    r"[^\n]{0,25}?(?:\bas\b|\bis\b|\bwas\b|\breads\b|[:=,])\s+"
                    # (?-i:) because the pattern is IGNORECASE, which would
                    # otherwise let [A-Z] match a lowercase word: "the maiden
                    # name field in Salesforce was empty" captured `empty`.
                    r"((?-i:[A-Z])[A-Za-z'\u2019-]{1,30})",
                    0.85,
                    _I,
                ),
            ],
            anchors=("maiden name",),
            match_group=1,
        )
