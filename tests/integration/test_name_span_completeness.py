"""Person-name spans arrive complete, so nothing may extend them.

A partial span is a real hazard: identity propagation searches the document for
every finding's text, so a finding of `Sarah` where the text says
`Sarah Jenkins` does not merely mislabel one span — it redacts every `Sarah` in
the document. `Sarah Jenkins` recurring is evidence; `Sarah` recurring is a
common first name.

The obvious repair is to extend a partial span into the capitalised word that
follows it, before propagation runs. These tests are why that must not be done,
and they are written so that a future attempt fails rather than measures well:

* **The premise no longer holds.** Partial spans were a property of the
  `"person name"` prompt label, which returned `'Eleanor'` for `Eleanor Vance`.
  `ml/labels.py` has said `"name"` since that was measured, and under it the
  three corpora yield 137 SDE_55 spans with **zero** partials.
* **The repair is unsafe where the construction actually occurs.** A name
  followed by a capitalised word is overwhelmingly a name followed by a *day, a
  place, a department or a card network*, not a surname.

Neither corpus contains the second construction at all, which is exactly why
these sentences are pinned here: without them the rule scores 0/0 and looks
free.
"""
from __future__ import annotations

import re

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.result import DetectionSource

pytestmark = [pytest.mark.model, pytest.mark.slow]

#: The rule under test: whitespace, then a capital followed by a lowercase —
#: the same shape `names.py` uses for a name's second token.
NEXT_CAPITALISED_WORD = re.compile(r"[^\S\n]{1,2}((?-i:[A-Z][a-z])[A-Za-z'’-]{0,29})")

#: (text, the complete name, the capitalised word that must not be absorbed).
#: Ordinary call-centre English in which the name genuinely ends where it ends.
NAME_THEN_CAPITAL = [
    ("Please transfer the case to Sarah Jenkins Monday morning.",
     "Sarah Jenkins", "Monday"),
    ("The account is held by Marcus Whitfield American Express Platinum.",
     "Marcus Whitfield", "American"),
    ("Escalated by Eleanor Vance Tuesday afternoon.",
     "Eleanor Vance", "Tuesday"),
    ("Handled by Priya Raghunathan Fraud Operations.",
     "Priya Raghunathan", "Fraud"),
    ("Reviewed with Hana Sato Compliance before release.",
     "Hana Sato", "Compliance"),
    ("Assigned to Tomas Bergstrom Level 2 support.",
     "Tomas Bergstrom", "Level"),
    ("Note from David Chen Regarding the disputed charge.",
     "David Chen", "Regarding"),
    ("Spoke to Ngozi Adeyemi January 4th about the balance.",
     "Ngozi Adeyemi", "January"),
    ("Confirmed by Kwame Boateng Branch 118.",
     "Kwame Boateng", "Branch"),
    ("Caller Aisha Patel Springfield branch, verified.",
     "Aisha Patel", "Springfield"),
    ("Cardmember Elena Duarte Visa ending 1111 called.",
     "Elena Duarte", "Visa"),
    ("Agent Colin O'Rourke Tier 3 took the call.",
     "Colin O'Rourke", "Tier"),
    ("Contact Maria Lopez Garcia Wednesday for the callback.",
     "Maria Lopez Garcia", "Wednesday"),
    ("Referred by Rafael Mendez-Ortiz Legal for review.",
     "Rafael Mendez-Ortiz", "Legal"),
    ("Escalation owner Sophia Chen Boston office.",
     "Sophia Chen", "Boston"),
    ("Statement mailed to Tariq Mansour Phoenix, Arizona.",
     "Tariq Mansour", "Phoenix"),
]


@pytest.fixture(scope="module")
def redactor():
    # Propagation off: this is about the span the detector produces, and
    # propagation would add occurrences that say nothing about its bounds.
    with Redactor(RedactorConfig(propagate=False)) as r:
        yield r


def ml_name_spans(redactor, text: str) -> list[tuple[int, int]]:
    return [
        (f.start, f.end)
        for f in redactor.analyze(text)
        if f.sde_id == "SDE_55" and f.source is DetectionSource.ML
    ]


@pytest.mark.parametrize(
    ("text", "name", "follower"), NAME_THEN_CAPITAL,
    ids=[c[1].replace(" ", "_") for c in NAME_THEN_CAPITAL],
)
def test_the_model_ends_the_name_where_the_name_ends(redactor, text, name, follower):
    """The span is already complete, so there is nothing to extend.

    Measured over all sixteen: sixteen complete spans, zero partials. Any rule
    that extends a name into the next capitalised word therefore fires sixteen
    times here and is wrong sixteen times.
    """
    spans = ml_name_spans(redactor, text)
    got = [text[s:e].strip("()") for s, e in spans]
    assert name in got, f"expected {name!r}, got {got}"


@pytest.mark.parametrize(
    ("text", "name", "follower"), NAME_THEN_CAPITAL,
    ids=[c[2] for c in NAME_THEN_CAPITAL],
)
def test_extending_into_the_next_capital_would_over_redact(
    redactor, text, name, follower
):
    """The cost side of the rejected repair, stated as an assertion.

    This test does not exercise library behaviour — nothing extends spans. It
    pins the *reason* nothing does, in the one place the corpora cannot: a day
    of the week, a city, a department and a card network all sit immediately
    after a complete name, all are Capital-then-lowercase, and none is part of
    anybody's name.
    """
    spans = ml_name_spans(redactor, text)
    hit = [(s, e) for s, e in spans if text[s:e].strip("()") == name]
    assert hit, f"{name!r} not returned; got {[text[s:e] for s, e in spans]}"
    _, end = hit[0]
    following = NEXT_CAPITALISED_WORD.match(text, end)
    assert following is not None and following.group(1) == follower, (
        f"the construction this test exists to measure is absent from "
        f"{text!r}; rewrite the sentence rather than deleting the case"
    )


def test_no_person_name_span_is_a_prefix_of_a_longer_capitalised_run(redactor):
    """The premise of the extend-the-span proposal, checked rather than assumed.

    `"person name"` returned `'Eleanor'` for `Eleanor Vance` and `'(Sarah'` for
    `(Sarah Jenkins)`. `"name"` does not, and this asserts it on the sentences
    the proposal was written about — so if a future label change reintroduces
    partial spans, this fails and says why, instead of the partials quietly
    reaching identity propagation.
    """
    sentences = [
        "AGENT ID: AGENT_4912 (Sarah Jenkins)",
        "CALLER: Sure, it's Eleanor Vance.",
        "This is Marcus Aurelius Brody.",
        "My name is Aisha Patel.",
        "authorized user = Elena Duarte",
    ]
    partials = []
    for text in sentences:
        for start, end in ml_name_spans(redactor, text):
            if NEXT_CAPITALISED_WORD.match(text, end):
                partials.append(text[start:end])
    assert partials == [], f"partial name spans are back: {partials}"
