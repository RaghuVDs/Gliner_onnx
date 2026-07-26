"""Credential spans must end where the value ends.

These recognizers are self-contextual — the keyword is part of the match — so
the only question is where the value stops. Getting that wrong is
over-redaction rather than a leak, but it corrupts the surrounding text and
mislabels the audit trail, and in one case it swallowed a whole clause.
"""
from __future__ import annotations

import time

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def only_span(redactor, text: str, sde_id: str) -> str:
    findings = [f for f in redactor.analyze(text) if f.sde_id == sde_id]
    assert len(findings) == 1, [
        (f.sde_id, text[f.start:f.end]) for f in redactor.analyze(text)
    ]
    return text[findings[0].start:findings[0].end]


# ------------------------------------------------------------- SDE_09 values


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("passcode = m1dnight_Harbor!, valid for a day", "m1dnight_Harbor!"),
        ("password: Copper#Kettle9, rotated today", "Copper#Kettle9"),
        ("password is Ph0enix!Summer26; rotated today", "Ph0enix!Summer26"),
        ("pwd = Tr0ub4dor&3.", "Tr0ub4dor&3"),
        ("passphrase is correct-horse-battery, per policy", "correct-horse-battery"),
    ],
)
def test_sentence_punctuation_is_not_part_of_the_password(redactor, text, expected):
    assert only_span(redactor, text, "SDE_09") == expected


@pytest.mark.parametrize(
    "password",
    ["Tr0ub4dor&3", "m1dnight_Harbor!", "Copper#Kettle9", "a!b", "x@y#z*", "p!"],
)
def test_punctuation_that_really_ends_a_password_is_kept(redactor, password):
    """`!` and `#` end real passwords; `,` `;` `:` `.` end sentences."""
    text = f"password: {password}"
    if len(password) < 3:
        assert not [f for f in redactor.analyze(text) if f.sde_id == "SDE_09"]
        return
    assert only_span(redactor, text, "SDE_09") == password


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pin is 4333 on the file copy", "4333"),
        ("pin is 442282 on file", "442282"),
        ("pin code: 520133 only", "520133"),
        ("pin is 4333", "4333"),
        ("pin number = 12 34 56", "12 34 56"),
    ],
)
def test_pin_stops_at_a_word_boundary(redactor, text, expected):
    """The OCR digit tolerance reads O/o/I/l as digits, so `4333 on` ran into
    the next word and captured `4333 o`."""
    assert only_span(redactor, text, "SDE_09") == expected


def test_ocr_corrupted_pin_is_still_recovered(redactor):
    """The tolerance the word-boundary guard must not undo."""
    assert only_span(redactor, "pin is 4O33", "SDE_09") == "4O33"


# ------------------------------------------------------- SDE_09 connectors


@pytest.mark.parametrize(
    "text",
    [
        # Every one of these ends in a lowercase word, which is what the
        # connector would otherwise hand over as the credential.
        "The password is set to expire in 30 days.",
        "pin is set to expire next Tuesday",
        "The passcode was reset to the default by mistake.",
        "Your password has been reset to something temporary.",
        "The password will be changed to whatever policy dictates.",
        "The PIN is now blocked after three attempts.",
        "The passphrase was updated to reflect the new standard.",
        "The password was rotated to comply with the audit.",
    ],
)
def test_a_widened_connector_does_not_reach_into_the_sentence(redactor, text):
    """The connector is the widening; this is what pays for it.

    `is set to`, `was reset to` and `has been reset to` are real speech, but
    they are also how people describe a password *without* saying it. The value
    guard is what separates the two, so every new connector arm is asserted
    against a sentence that ends in an ordinary word.
    """
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_09"] == [], text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('The temporary password is: "P@ssw0rd_May2026!"', "P@ssw0rd_May2026!"),
        ("Your PIN is set to 4920.", "4920"),
        ("The PIN was reset to 8830 this morning.", "8830"),
        ("password is set to Tr0ub4dor&3", "Tr0ub4dor&3"),
        ("The passcode has been reset to Copper#Kettle9.", "Copper#Kettle9"),
        ("passphrase was changed to Ph0enix!Summer26", "Ph0enix!Summer26"),
        ("pwd will be set to Zephyr-Quill-42", "Zephyr-Quill-42"),
        ("The password was updated to gr33n-Lantern-77.", "gr33n-Lantern-77"),
        ("pin number is now 442282", "442282"),
        ("password is = m1dnight_Harbor!", "m1dnight_Harbor!"),
    ],
)
def test_speech_connectors_reach_the_value(redactor, text, expected):
    """`is set to` and `is:` are what a transcript writes.

    The old connector was `(?:is|was|[:=])` -- one alternative, exactly one
    token wide -- so `password is:` matched nothing at all: `is` consumed the
    verb and the value grammar then started on the colon, which is not two
    non-space characters.
    """
    assert only_span(redactor, text, "SDE_09") == expected


# --------------------------------------------------- SDE_09 hesitation bridge
#
# A spoken credential does not follow its connector immediately. The transcript
# these corpora are tuned against says `The temporary passcode is... let me
# see... it's "Tr0p1cal#2026!"`, and every value in it was redacted except that
# one: `_CONNECT` consumes `is`, and the value grammar then had to start on the
# ellipsis. The bridge carries the grammar across the hesitation; the two guards
# below are what stop it becoming the "any words" gap `_VERB`'s comment rejects.


#: The leak this exists for, as it appears in the transcript — including the
#: line wrap, which is why the bridge may cross one newline.
TRANSCRIPT_LEAK = (
    "[00:02:49] CALLER: Yep, just came through. The temporary passcode is...\n"
    'let me see... it\'s "Tr0p1cal#2026!". Capital T, r, zero, p, one, c, a, l...'
)


def test_the_transcript_passcode_behind_a_hesitation_is_found(redactor):
    """The one failing case. Everything else in the transcript was redacted."""
    assert only_span(redactor, TRANSCRIPT_LEAK, "SDE_09") == "Tr0p1cal#2026!"


def test_the_transcript_passcode_is_masked(redactor):
    out = redactor.redact(TRANSCRIPT_LEAK)
    assert "Tr0p1cal" not in out.redacted_text
    assert '"<PASSWORD>"' in out.redacted_text, out.redacted_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('The temporary passcode is... let me see... it\'s "Tr0p1cal#2026!".',
         "Tr0p1cal#2026!"),
        ('password is... "Copper#Kettle9"', "Copper#Kettle9"),
        ('passcode is, uh, "Tr0ub4dor&3"', "Tr0ub4dor&3"),
        ('The password is -- hold on -- "m1dnight_Harbor!"', "m1dnight_Harbor!"),
        ('passphrase is... um... it\'s "correct-horse-battery"',
         "correct-horse-battery"),
        ('the passcode was reset to... hang on... "Zephyr-Quill-42"',
         "Zephyr-Quill-42"),
        ('password is… sorry … "gr33n-Lantern-77"', "gr33n-Lantern-77"),
        ('pwd is, one sec, "Ph0enix!Summer26"', "Ph0enix!Summer26"),
        ('passcode is... that\'s "P@ssw0rd_May2026!"', "P@ssw0rd_May2026!"),
        # the bridge may cross a single newline: a wrapped utterance
        ('password is...\n"Copper#Kettle9"', "Copper#Kettle9"),
        # and the quotes are still not part of the value
        ("passcode is... um... 'Tr0ub4dor&3'", "Tr0ub4dor&3"),
        ('passcode is... um... “Tr0ub4dor&3”', "Tr0ub4dor&3"),
    ],
)
def test_a_hesitation_does_not_hide_the_value(redactor, text, expected):
    assert only_span(redactor, text, "SDE_09") == expected


@pytest.mark.parametrize(
    "text",
    [
        # --- the sentences the bridge must not reach across
        'Your password is expired, contact "IT Support" for a reset.',
        'The password is wrong and he said it\'s "fine" now.',
        'The password is not working. He said "hello" on the call.',
        'Password reset failed. The article "Choosing a passphrase" explains why.',
        'Her passcode question was unanswered, so we quoted "policy 4.2" to her.',
        "The password is case sensitive... remember that.",
        "passcode is... unknown at this time.",
        # --- a hesitation, then a quoted ordinary word: guard 2
        'The password is... "expired" according to the log.',
        'The password is, uh, "wrong" in his words.',
        'The password is -- sorry -- "fine" apparently.',
        'The password is... "temporary" until Friday.',
        'passcode is... "unknown" at this time.',
        'The passphrase is... it\'s "wrong", he said.',
        # --- a hesitation, then a quoted title or reference: guard 1
        'The password is, um, "Choosing a passphrase" is the article he meant.',
        'The password is... "policy 4.2" governs rotation.',
        'The password is... it\'s "IT Support" who owns the reset.',
        'The password is -- wait -- "Security Bulletin 2026-04" covers this.',
        # --- a full stop is a sentence boundary, not a pause
        'The password is fine. "Hello" was all he said.',
        'The password is fine. Um, "Hello" was all he said.',
        'The password is wrong. Sorry, "IT Support" owns it.',
        'The password is set. Hold on, "Tr0p1cal#2026!" is the old one.',
        # --- a blank line is a paragraph break; a turn begins with a timestamp
        'The password is...\n\n"Copper#Kettle9" appeared in an unrelated note.',
        ("[00:02:49] CALLER: The temporary passcode is...\n"
         '[00:02:55] AGENT: Okay, "Tr0p1cal#2026!" is what I have.'),
        # --- real content between the connector and the quote is not a bridge
        'The password is what he told the agent, namely "Copper#Kettle9".',
        'The password is the same one as before, which was "Copper#Kettle9".',
        'The password is stored in the vault under "prod/db/main".',
        'The password is documented in "Runbook 14" for the on-call.',
        'The password is described in the ticket as "rotated last night".',
        # --- a hesitation with no value at all
        "The password is............",
        "The password is... um... uh... hmm...",
        "The password is, uh, uh, uh,",
    ],
)
def test_the_bridge_is_not_a_general_gap(redactor, text):
    """The bridge is the widening; this is what pays for it.

    Every one of these puts a quotable string somewhere after a credential
    keyword and a connector. None of them is a credential, and the two guards
    are what separate them from the transcript case above. Measured the same way
    the connector arms were: over 114k generated `keyword x connector x bridge x
    continuation` negatives the bridge adds 66,574 findings unguarded, 39,690
    with the quote guard, and 5,292 with both -- and every one of the remainder
    is a value the tight connector already reports today.
    """
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_09"] == [], text


@pytest.mark.parametrize(
    "text",
    [
        "The password is on hold on the account and IT will call back.",
        "The password is a moment away from expiring, see policy 4.2.",
        "The password is one second out of sync with the TOTP tokens.",
        'The passcode is wait-listed, so "policy 4.2" applies to it.',
        'The password is umbrella-scoped, per "Runbook 14" on the wiki.',
        'The password is hold on the queue, see "INC-88213" for the detail.',
    ],
)
def test_a_filler_used_as_an_ordinary_word_is_not_a_bridge(redactor, text):
    """`hold on`, `one second` and `wait` are also ordinary vocabulary.

    A filler that is really part of the sentence is followed by the rest of that
    sentence, never by a quote, so the bridge cannot complete and none of the
    quoted strings here is reachable. Pinned because the filler list is the part
    of the frame that reads like English, and because `wait-listed` and
    `umbrella-scoped` are the two shapes where a filler is a strict prefix of an
    ordinary word.
    """
    spans = [text[f.start:f.end] for f in redactor.analyze(text)
             if f.sde_id == "SDE_09"]
    for quoted in ("policy", "Runbook", "INC-88213"):
        assert not any(quoted in s for s in spans), (text, spans)


def test_a_hyphenated_lowercase_word_after_a_connector_is_a_known_gap(redactor):
    """A pre-existing SDE_09 gap, pinned here because a negative exposed it.

    `The passcode is wait-listed for rotation` reports `wait-listed`, and did so
    before the bridge existed: `_NOT_A_PLAIN_WORD` ends its lowercase run at
    whitespace or sentence punctuation, so a hyphen makes a word look like a
    password. It cannot be narrowed by widening that terminator set, because
    `correct-horse-battery` -- real gold data in the corpora -- has the identical
    shape. The sentence was drafted for the negatives corpus and removed rather
    than left there quietly failing; this is where it lives instead.
    """
    text = "The passcode is wait-listed for rotation behind the quarterly batch."
    assert only_span(redactor, text, "SDE_09") == "wait-listed"
    assert only_span(
        redactor, "passphrase is correct-horse-battery, per policy", "SDE_09"
    ) == "correct-horse-battery"


# ------------------------------------------- the bridge's documented costs


def test_an_unquoted_value_behind_a_hesitation_is_a_known_gap(redactor):
    """Guard 1's price, pinned rather than left to be discovered.

    A quote is the writer marking where the secret starts and ends. Without it
    the bridge reported `INC-88213`, `Monday` and every other capitalised or
    hyphenated token that happened to follow a hesitation. An unquoted value
    still has the tight connector: `passcode is Tr0p1cal#2026` is found.
    """
    assert [f for f in redactor.analyze("passcode is... um... Tr0p1cal#2026")
            if f.sde_id == "SDE_09"] == []
    assert only_span(redactor, "passcode is Tr0p1cal#2026", "SDE_09") == "Tr0p1cal#2026"


def test_a_quoted_lowercase_word_behind_a_hesitation_is_a_known_gap(redactor):
    """Guard 2's price, and the asymmetry it deliberately creates.

    `password: "sunflower"` is still found -- adjacent to the connector, the
    quote is the whole evidence. Across a hesitation the same quote is weaker
    evidence than the eleven sentences it would also accept (`"expired"`,
    `"wrong"`, `"fine"`, `"temporary"`, `"locked"`, `"unknown"`), so the
    lowercase-word test is reinstated and the lowercase password is given up.
    """
    assert only_span(redactor, 'password: "sunflower"', "SDE_09") == "sunflower"
    assert [f for f in redactor.analyze('password is... um... "sunflower"')
            if f.sde_id == "SDE_09"] == []


def test_a_hesitation_longer_than_the_ceiling_is_a_known_gap(redactor):
    """Four atoms is a stated ceiling, so the miss above it is stated too.

    `...`/`um`/`...`/`uh`/`...` is five atoms before the copula. The measured
    false-positive count is identical at two, three, four and five, so the bound
    buys nothing and costs nothing -- it is kept low because reach is the thing
    being bounded, and three atoms is all the observed speech needed.
    """
    four = 'passcode is... um... it\'s "Tr0p1cal#2026!"'
    five = 'passcode is... um... uh... it\'s "Tr0p1cal#2026!"'
    assert only_span(redactor, four, "SDE_09") == "Tr0p1cal#2026!"
    assert [f for f in redactor.analyze(five) if f.sde_id == "SDE_09"] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Your PIN is... let me see... it\'s "4920".', "4920"),
        ('The PIN was reset to... hold on... "8830" this morning.', "8830"),
        ('pin number is, uh, "12 34 56"', "12 34 56"),
        ('The PIN is… sorry … "442282" on the file copy.', "442282"),
    ],
)
def test_a_hesitation_does_not_hide_a_spoken_pin(redactor, text, expected):
    """A PIN is read aloud exactly as a passcode is."""
    assert only_span(redactor, text, "SDE_09") == expected


@pytest.mark.parametrize(
    "text",
    [
        # Guard 2 is vacuous for a digits-only value, so the value grammar is
        # what has to reject these -- with the quote guard doing the rest.
        "The pin is... 2026 policy applies to the replacement card.",
        "The pin is... 1234 5678 is a card number, not the PIN.",
        "The pin is... 10 21 30 are the retry windows we log.",
        "The pin is... 3 or 4 more tries before the lockout.",
        "The pin is... 2 500 dollars was the limit at the time.",
        "The PIN is, uh, 30 days from today at the earliest.",
        'The pin is... "3 attempts" remain before the lockout.',
        'The pin is... "30 days" from today at the earliest.',
        # unquoted behind a hesitation is guard 1's documented cost
        "pin is, uh, 442282 on the file copy",
    ],
)
def test_the_pin_bridge_does_not_reach_a_number_in_the_sentence(redactor, text):
    """A PIN sentence is full of numbers that are not the PIN."""
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_09"] == [], text


def test_the_bridge_leaves_the_tight_connector_untouched(redactor):
    """The bridge is optional; with no hesitation nothing may change.

    Asserted directly because the whole differential over ten corpora rests on
    it: a bridge that quietly altered the adjacent-value spans would move every
    frozen F1 number for a reason unrelated to hesitation.
    """
    for text, expected in [
        ('The temporary password is: "P@ssw0rd_May2026!"', "P@ssw0rd_May2026!"),
        ("passcode = m1dnight_Harbor!, valid for a day", "m1dnight_Harbor!"),
        ("password: Copper#Kettle9, rotated today", "Copper#Kettle9"),
        ('password: "Copper#Kettle9', '"Copper#Kettle9'),
        ('password: Copper#Kettle9"', 'Copper#Kettle9"'),
        ("password: TBD", "TBD"),
    ]:
        assert only_span(redactor, text, "SDE_09") == expected, text


# ------------------------------------------- SDE_09 vs sentences about passwords


@pytest.mark.parametrize(
    "text",
    [
        "The password was changed yesterday.",
        "Your password is expired, please call back.",
        "The passcode was reset by the branch team.",
        "password is not set",
        "Password: unknown",
        "The passphrase is wrong, try again.",
        "His pwd is invalid according to the log.",
        "The password is temporary and expires tonight.",
    ],
)
def test_a_sentence_about_a_password_is_not_a_password(redactor, text):
    """`password` is a word people write sentences about.

    The connector is a verb, so the grammar reaches straight into ordinary
    English and reported `changed`, `expired`, `reset`, `not` and `unknown` as
    credentials. A password is not shaped like a word: every gold value in the
    corpora carries a digit, a capital or a separator, and none of these do.
    """
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_09"] == [], text


@pytest.mark.parametrize(
    "password",
    ["Copper#Kettle9", "Tr0ub4dor&3", "correct-horse-battery", "hunter2",
     "Zephyr-Quill-42", "P@ssw0rd", "SUNFLOWER", "a!b"],
)
def test_the_guard_does_not_reach_a_real_password(redactor, password):
    """The `(?-i:)` case guard, from the other side.

    Without it the IGNORECASE pattern lets `[a-z]` match `Copper`'s leading
    capital and every value above disappears — the failure mode is a silent
    non-detection of the entire recognizer, so it is asserted explicitly
    rather than inferred from the corpora staying green.
    """
    assert only_span(redactor, f"password: {password}", "SDE_09") == password


def test_a_quoted_lowercase_word_is_still_a_password(redactor):
    """Quoting is the writer saying where the literal starts and ends."""
    assert only_span(redactor, 'password: "sunflower"', "SDE_09") == "sunflower"


def test_an_unquoted_lowercase_password_is_a_known_gap(redactor):
    """The accepted cost, pinned rather than left to be discovered.

    `password: sunflower` is indistinguishable by shape from `password: expired`
    and is given up so that six sentences about passwords stop being redacted.
    Quote it and it is found again.
    """
    assert [f for f in redactor.analyze("password: sunflower")
            if f.sde_id == "SDE_09"] == []


def test_an_all_caps_placeholder_after_a_password_label_is_a_known_gap(redactor):
    """Unchanged by the guard, and stated so it is not mistaken for covered.

    `TBD` and `N/A` are shaped exactly like a short all-caps password, and
    nothing in the value separates them. The name recognizer can reject them
    because a name is Capital-then-lowercase; a password has no such structure.
    """
    assert only_span(redactor, "password: TBD", "SDE_09") == "TBD"


# ------------------------------------------------------- SDE_09 quoted values


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('password: "Copper#Kettle9"', "Copper#Kettle9"),
        ("passcode = 'm1dnight_Harbor!'", "m1dnight_Harbor!"),
        ('The temporary passcode is "Tr0p1cal#2026!"', "Tr0p1cal#2026!"),
        ('password: “Copper#Kettle9”', "Copper#Kettle9"),   # curly pair
        ('pwd = "Tr0ub4dor&3"', "Tr0ub4dor&3"),
        ('pin is "4920"', "4920"),
        ("pin number = '12 34 56'", "12 34 56"),
    ],
)
def test_the_quotes_around_a_value_are_not_part_of_it(redactor, text, expected):
    """`password is: "X"` masks to `password is: "<PASSWORD>"`.

    Swallowing the quotes hides from the reader that a literal was quoted
    there, and mislabels two characters of ordinary punctuation as secret.
    """
    assert only_span(redactor, text, "SDE_09") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # No closing quote: the pair is conditional, so this falls back to the
        # bare grammar rather than losing the password altogether.
        ('password: "Copper#Kettle9', '"Copper#Kettle9'),
        ("passcode = 'Tr0ub4dor&3", "'Tr0ub4dor&3"),
        # A quote *inside* the value is not a delimiter.
        ('password: ab"cd9', 'ab"cd9'),
        # Nothing opened, so nothing may be stripped from the end.
        ('password: Copper#Kettle9"', 'Copper#Kettle9"'),
    ],
)
def test_an_unpaired_quote_never_loses_the_value(redactor, text, expected):
    """A leak is the only unacceptable outcome here.

    Over-redacting one punctuation character is a cosmetic defect; dropping the
    password because its quoting was malformed is a credential in the clear.
    """
    assert only_span(redactor, text, "SDE_09") == expected


def test_a_quoted_password_is_masked_leaving_the_quotes(redactor):
    out = redactor.redact('The temporary password is "P@ssw0rd_May2026!"')
    assert "P@ssw0rd" not in out.redacted_text
    assert out.redacted_text.endswith('"<PASSWORD>"'), out.redacted_text


# ------------------------------------------------------------- SDE_04 values


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Secret answer was Rosewood Elementary, matching our file", "Rosewood Elementary"),
        ("security answer is Bakersfield, matching our file", "Bakersfield"),
        ("challenge answer: Kirkwood Avenue, as recorded", "Kirkwood Avenue"),
        ("security answer is Fenway Park.", "Fenway Park"),
        ("secret answer = a blue Corolla", "a blue Corolla"),
    ],
)
def test_the_answer_ends_at_the_clause(redactor, text, expected):
    """`Bakersfield, matching what we hold on file` was one finding."""
    assert only_span(redactor, text, "SDE_04") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("security question: What was your first pet?", "What was your first pet"),
        ("The secret question on the profile is: In which city were you born?",
         "In which city were you born"),
        ("challenge question for the account is: Name of your first school?",
         "Name of your first school"),
    ],
)
def test_the_question_label_need_not_touch_the_colon(redactor, text, expected):
    """`secret question on the profile is:` matched nothing at all before."""
    assert only_span(redactor, text, "SDE_04") == expected


def test_an_answer_containing_a_comma_is_truncated_not_missed(redactor):
    """The documented cost of ending answers at a comma.

    Truncation is over-detection of the first part and under-detection of the
    second; the alternative was swallowing the rest of the sentence. Stated so
    the trade is explicit.
    """
    assert only_span(
        redactor, "security answer is Springfield, Illinois", "SDE_04"
    ) == "Springfield"


# ------------------------------------------------------------------- ReDoS


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("secret question" + " " * 5_000, "label then whitespace"),
        ("secret question" + "a" * 50_000, "label then a long word"),
        ("secret answer was " + "x" * 50_000, "answer then a huge token"),
        ("passcode = " + "\\" * 50_000, "password then non-space junk"),
        ("pin is " + "0 " * 25_000, "pin then a digit/space run"),
        ("secret question " + ": " * 10_000, "repeated colons"),
        ("password " + " " * 50_000, "keyword then a huge space run"),
        ("password is" + " " * 50_000, "connector then a huge space run"),
        ("password is set to" + " " * 50_000, "phrase connector then spaces"),
        ("password is" + ":" * 50_000, "connector then repeated colons"),
        ("pin is set to " + "0 " * 25_000, "phrase connector then digits"),
        ("password " + "is " * 20_000, "the connector word, repeated"),
        ("password " + "has been " * 10_000, "a multi-word connector, repeated"),
    ],
)
def test_bounded_runs_cannot_backtrack_catastrophically(redactor, text, name):
    """Both patterns gained a bounded intervening run; bound them in a test too."""
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0, name


@pytest.mark.parametrize(
    ("build", "name"),
    [
        (lambda n: "password is" + "." * n, "connector then a huge dot run"),
        (lambda n: "password is " + "um " * (n // 3), "a filler token, repeated"),
        (lambda n: "password is " + ", " * (n // 2), "a pause mark, repeated"),
        (lambda n: "password is..." + " " * n, "a pause then a huge space run"),
        (lambda n: "password is... " + "u" + "m" * n, "a filler with a huge tail"),
        (lambda n: "password is... let" + " " * n, "a filler phrase, then spaces"),
        (lambda n: "password is... " + "let me " * (n // 7), "a partial phrase, repeated"),
        (lambda n: ("password is... um... " * (n // 21)) + '"x"', "the whole bridge, repeated"),
        (lambda n: "password is" + "-" * n + '"Tr0ub4dor&3"', "a huge dash run then a value"),
        (lambda n: "password is... " + "\n" * n, "a pause then a huge newline run"),
        (lambda n: "pin is... " + "0 " * (n // 2), "the pin bridge then digit/space"),
        (lambda n: "pin is" + "-" * n + '"4920"', "the pin bridge then a dash run"),
    ],
)
def test_the_bridge_scales_linearly(redactor, assert_scales_linearly, build, name):
    """The bridge sits between two whitespace runs, which is the quadratic shape.

    A wall-clock budget is the wrong instrument here (see the fixture's
    docstring): catastrophic backtracking is super-linear in the input, so what
    is measured is the growth. Every one of these is a run the bridge can start
    consuming and then has to abandon -- the atom count is bounded, `_SP` is
    bounded, and `\\b` closes `u[mh]+` after the first failure, so doubling the
    input must at worst double the time.
    """
    assert_scales_linearly(redactor.analyze, build)
