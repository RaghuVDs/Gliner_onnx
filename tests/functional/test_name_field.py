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


# ------------------------------------------------------------------- ReDoS


@pytest.mark.parametrize(
    "text",
    [
        "Name:" + " " * 50_000,
        "Name: " + "A" * 50_000,
        "Name: " + "Ab " * 20_000,
        "customer name" * 10_000,
        "Name: " + "A" * 30 + "\n" * 10_000,
    ],
)
def test_bounded_runs_cannot_backtrack_catastrophically(redactor, text):
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 2.0
