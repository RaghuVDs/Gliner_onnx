"""A person's name where a field label announces it.

Person names are otherwise ML-only, and the model is weakest exactly where the
name has no sentence around it. On the ML corpus the failures group by
*template* rather than by name: `Cardmember <name> called about...` is found
every time, while a bare `Name: <name>` line is found once in three — under
every model export, unquantized fp32 included.

So the label is the signal, and this recognizer uses it. The risk is the mirror
image of the recall win: `name:` is a common field label for things that are
not people, so most of what follows is about what must *not* match.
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


def names(redactor, text: str) -> list[str]:
    return [text[f.start:f.end] for f in redactor.analyze(text) if f.sde_id == "SDE_55"]


# --------------------------------------------------------------- recall


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Name: Tomas Bergstrom", "Tomas Bergstrom"),
        ("name: Ngozi Adeyemi", "Ngozi Adeyemi"),
        ("Name: Rafael Mendez-Ortiz", "Rafael Mendez-Ortiz"),      # hyphenated
        ("Name: Colin O'Rourke", "Colin O'Rourke"),                # apostrophe
        ("Name: Cher", "Cher"),                                    # one token
        ("Full name: Hana Sato", "Hana Sato"),
        ("Cardmember name: Priya Raghunathan", "Priya Raghunathan"),
        ("Account holder: Marcus Whitfield", "Marcus Whitfield"),
        ("authorized user = Elena Duarte", "Elena Duarte"),
        ("customer name : John Smith", "John Smith"),
        ("Beneficiary: Kwame Boateng", "Kwame Boateng"),
        ("Patient name: Maria Lopez Garcia", "Maria Lopez Garcia"),  # three tokens
    ],
)
def test_a_labelled_name_is_found(redactor, text, expected):
    assert expected in names(redactor, text), names(redactor, text)


def test_the_label_itself_is_not_the_finding(redactor):
    text = "Name: Tomas Bergstrom"
    out = redactor.redact(text).redacted_text
    assert out.startswith("Name: ")
    assert "Bergstrom" not in out


def test_a_name_field_inside_a_larger_document(redactor):
    text = "Case 812\nName: Ngozi Adeyemi\nBalance: 42.00\n"
    out = redactor.redact(text).redacted_text
    assert "Ngozi Adeyemi" not in out
    assert "Balance: 42.00" in out


# --------------------------------------------------------------- precision


@pytest.mark.parametrize(
    "text",
    [
        "file name: Report.xlsx",
        "field name: routing_number",
        "host name: Db-Prod",
        "brand name: Northwind",
        "table name: Customers",
        "column name: Amount",
        "The name of the file is Report",
    ],
)
def test_a_bare_name_label_is_only_trusted_at_a_line_start(redactor, text):
    """`name:` names a person only when it is the whole field.

    Mid-sentence it is nearly always qualified by something that is not a
    person, and redacting a filename as a person's name is worse than missing
    one — the output is wrong *and* the reader cannot tell what was removed.
    """
    assert names(redactor, text) == [], text


@pytest.mark.parametrize(
    "value", ["unknown", "TBD", "N/A", "NONE", "n/a", "null", "REDACTED", ""]
)
def test_placeholder_values_are_not_names(redactor, value):
    """Real name fields are empty far more often than they are filled.

    The first token must be a capital followed by a *lowercase* letter, which
    is what separates `Tomas` from the placeholders that fill these fields.
    """
    assert names(redactor, f"Name: {value}") == [], value


def test_an_all_caps_token_is_not_a_name(redactor):
    assert names(redactor, "Name: ACME") == []


def test_the_value_stops_at_the_end_of_the_line(redactor):
    text = "Name: Hana Sato\nnotes: called twice"
    assert names(redactor, text) == ["Hana Sato"]


def test_the_value_stops_at_a_lowercase_word(redactor):
    """A capitalised run ends where the sentence resumes."""
    assert names(redactor, "Cardmember name: Hana Sato called twice") == ["Hana Sato"]


def test_at_most_three_tokens_are_taken(redactor):
    text = "Name: Ana Maria Lopez Garcia Extra"
    got = names(redactor, text)
    assert got and len(got[0].split()) <= 3


# --------------------------------------------------- the spoken name field
#
# Speech does not write `Name: X`; it says `my name is X`. The risk is not the
# mirror of the field label's, it is worse: after `this is` or `speaking with`
# the value is an unrestricted capitalised phrase, and `Salesforce`,
# `American Express` and `Chase Bank` are all Capital-then-lowercase. So most
# of what follows is what must *not* match.


@pytest.mark.parametrize(
    "text",
    [
        # A role noun plus a copula is a sentence about status, not a person.
        "The beneficiary is Trust, not Individual.",
        "The applicant is Pending review by underwriting.",
        "The contact is Unknown at this address.",
        "The employee is Active in the directory.",
        "The member is Platinum as of January.",
        "The patient is Stable following the procedure.",
        "The customer is Delinquent by 60 days.",
        "The primary is Visa and the secondary is Amex.",
    ],
)
def test_a_role_word_plus_a_copula_is_not_a_name(redactor, text):
    """Why the spoken arm requires the word `name` and the field arms do not.

    `Beneficiary:` heading a column is already a person field. `The beneficiary
    is` is a clause about a status, and the word after it is an ordinary
    capitalised noun. Dropping the `name` requirement produced a finding on
    every one of these eight sentences.
    """
    assert names(redactor, text) == [], text


@pytest.mark.parametrize(
    "text",
    [
        "The file name is Report.xlsx and the host name is Db-Prod.",
        "Our brand name is Northwind, registered in 1998.",
        "The field name is routing_number in the schema.",
        "The table name is Customers in the warehouse.",
        "My preferred name is fine as it stands.",
        "The name of the file is Report.",
    ],
)
def test_a_qualified_name_is_still_not_a_person(redactor, text):
    """The line-start guard's reasoning, carried into the spoken form.

    `file`, `host`, `brand`, `field` and `table` are not in the qualifier list,
    so the pattern needs `name` immediately after the owner and does not find
    it. This is the guard that stops `my file name is Report.xlsx`.
    """
    assert names(redactor, text) == [], text


@pytest.mark.parametrize(
    "value", ["unknown", "TBD", "N/A", "NONE", "n/a", "null", "REDACTED"]
)
def test_a_spoken_placeholder_is_not_a_name(redactor, value):
    assert names(redactor, f"My name is {value}.") == [], value


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My name is Aisha Patel.", "Aisha Patel"),
        ("my name is Ngozi Adeyemi", "Ngozi Adeyemi"),
        ("Her name is Eleanor Vance.", "Eleanor Vance"),
        ("His name was Tomas Bergstrom.", "Tomas Bergstrom"),
        ("Your name is Rafael Mendez-Ortiz, correct?", "Rafael Mendez-Ortiz"),
        ("My full name is Marcus Whitfield.", "Marcus Whitfield"),
        ("Her legal name is Maria Lopez Garcia.", "Maria Lopez Garcia"),
        ("Their contact name is Colin O'Rourke.", "Colin O'Rourke"),
        ("Cardmember name is Priya Raghunathan.", "Priya Raghunathan"),
        ("customer name was Hana Sato", "Hana Sato"),
        ("My name is: Kwame Boateng", "Kwame Boateng"),
    ],
)
def test_a_spoken_name_field_is_found(redactor, text, expected):
    assert names(redactor, text) == [expected], text


def test_the_spoken_value_stops_at_the_clause(redactor):
    assert names(redactor, "My name is Hana Sato and I called twice") == ["Hana Sato"]


def test_the_frame_itself_is_not_the_finding(redactor):
    out = redactor.redact("My name is Aisha Patel.").redacted_text
    assert out.startswith("My name is ")
    assert "Patel" not in out


# ------------------------------------------------------------------- ReDoS


@pytest.mark.parametrize(
    "text",
    [
        "Name:" + " " * 50_000,
        "Name: " + "A" * 50_000,
        "Name: " + "Ab " * 20_000,
        "customer name" * 10_000,
        "Name: " + "A" * 30 + "\n" * 10_000,
        "my name is" + " " * 50_000,
        "my name is " + "Ab " * 20_000,
        "my " * 20_000 + "name is",
        "my full " * 10_000 + "name is",
        "cardmember name is" + " " * 50_000,
        "my name is" + ":" * 50_000,
    ],
)
def test_bounded_runs_cannot_backtrack_catastrophically(redactor, text):
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0
