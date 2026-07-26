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
