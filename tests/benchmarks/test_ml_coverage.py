"""Did the entity leave the text, regardless of which label won?

The ML labels overlap by construction. An emergency contact *is* a person name;
a maiden name *is* a person name. The model routinely finds the right span and
assigns a neighbouring label, which label-exact F1 scores as two errors — a
false negative and a false positive — while the text is correctly redacted.

That gap is large enough to mislead: label-exact F1 on this corpus is 0.767,
and 0.904 of gold values are actually removed. Both numbers are worth having,
because they answer different questions:

- **Label-exact F1** is the audit question. A finding recorded as the wrong SDE
  is tiered under the wrong risk level, so it matters even when the redaction
  is right.
- **This gate** is the leak question, and it is the one that decides whether a
  document is safe to release.

Never let the first substitute for the second. A gate that only reads F1 cannot
tell a mislabelled redaction from an unredacted name.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = [pytest.mark.model, pytest.mark.slow]


def load(name: str) -> list[dict]:
    path = FIXTURES / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def removal_rates():
    """(removed, gold) per SDE, over the ML-only corpus."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with Redactor(RedactorConfig(cores=8)) as redactor:
        for doc in load("corpus_ml_coverage.jsonl"):
            text = doc["text"]
            out = redactor.redact(text).redacted_text
            for entity in doc["entities"]:
                value = text[entity["start"]:entity["end"]]
                counts[entity["sde_id"]][1] += 1
                if value not in out:
                    counts[entity["sde_id"]][0] += 1
    return dict(counts)


def test_overall_removal_rate(removal_rates):
    """Measured 2026-07-25: 111 of 114 (0.974).

    Was 0.904 until SDE_64 and SDE_83 -- both ML-only, both stuck at 6 of 9 --
    were given pattern recognizers and reached 1.000, then 0.956 until a
    field-label recognizer took SDE_55 from 0.833 to 0.944.
    """
    removed = sum(r for r, _ in removal_rates.values())
    gold = sum(g for _, g in removal_rates.values())
    assert removed / gold >= 0.96, f"only {removed}/{gold} gold values removed"


@pytest.mark.parametrize(
    "sde",
    ["SDE_25", "SDE_49", "SDE_64", "SDE_66", "SDE_77", "SDE_80", "SDE_83", "SDE_85"],
)
def test_the_labels_that_lose_nothing_keep_losing_nothing(removal_rates, sde):
    """These score 1.000 today. A drop here is a new leak, not a relabel."""
    removed, gold = removal_rates[sde]
    assert removed == gold, f"{sde}: {gold - removed} of {gold} values survived"


def test_label_confusion_is_not_counted_as_a_leak(removal_rates):
    """SDE_46 is the clearest case, and the reason this file exists.

    Label-exact recall for emergency contact is 0.000 — every one of the nine
    is found and redacted, as SDE_55, because an emergency contact is a person
    name and the model says so. Zero recall and zero leaks, simultaneously.
    """
    removed, gold = removal_rates["SDE_46"]
    assert gold == 9
    assert removed >= 8, "label confusion should not mean the value stays"


@pytest.mark.parametrize(
    ("sde", "floor"), [("SDE_55", 0.90), ("SDE_13", 0.85)]
)
def test_the_labels_that_do_leak_have_a_floor(removal_rates, sde, floor):
    """The real gaps, floored where they measure so they cannot quietly widen.

    Measured 2026-07-25: SDE_55 0.944, SDE_13 0.889. These are values the model
    does not find at all — not relabels — and they are what is left of the
    backlog this corpus exists to name. SDE_64 and SDE_83 used to be here at
    0.667 apiece and SDE_55 at 0.833; all three improved by moving the
    label-shaped cases onto the pattern path rather than by tuning the model.
    """
    removed, gold = removal_rates[sde]
    assert removed / gold >= floor, f"{sde}: {removed}/{gold} removed"
