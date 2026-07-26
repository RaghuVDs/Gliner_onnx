"""Did the PII actually leave the file?

Span-exact F1 cannot answer that for structured input: adapters that
re-serialize (csv, json) have no stable document coordinates, so there are no
spans to compare. The operational question is simpler and stricter — for every
gold value, is that value still present in the output?

This is where the ambient-context design is proven or not. A column header sits
one line above the first cell and thousands of characters above the last, so
scanning a CSV as plain text redacts the top of the file and leaves the bottom
in the clear. Routing that same file through its adapter is what closes the
distance.
"""
from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def load() -> list[dict]:
    path = FIXTURES / "corpus_tabular.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def extension(text: str) -> str:
    """The format this document is written in, by shape."""
    if text.lstrip().startswith(("{", "[")):
        return "json"
    return "csv" if "," in text.split("\n", 1)[0] else "txt"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def coverage(redactor, tmp_path_factory, through_adapter: bool):
    """(removed, total) gold values, and the same split by format."""
    tmp = tmp_path_factory.mktemp("tabular")
    removed: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for i, doc in enumerate(load()):
        text = doc["text"]
        ext = extension(text)
        if through_adapter:
            path = tmp / f"doc{i}.{ext}"
            path.write_text(text, encoding="utf-8")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = redactor.redact_file(path)
            out = result.redacted_text
            if out is None:
                out = path.read_text(encoding="utf-8")
        else:
            out = redactor.redact(text).redacted_text
        for entity in doc["entities"]:
            value = text[entity["start"]:entity["end"]]
            total[ext] += 1
            if value not in out:
                removed[ext] += 1
    return removed, total


def test_the_adapter_path_removes_almost_every_value(redactor, tmp_path_factory):
    """Measured 2026-07-25: 691 of 691, up from 663 before fixedwidth."""
    removed, total = coverage(redactor, tmp_path_factory, through_adapter=True)
    got, want = sum(removed.values()), sum(total.values())
    assert got / want >= 0.95, f"only {got}/{want} gold values removed"


@pytest.mark.parametrize("ext", ["csv", "json", "txt"])
def test_the_formats_with_adapters_leak_nothing(redactor, tmp_path_factory, ext):
    """The whole point of ambient context, stated per format.

    Every value, in every row, however far below its header.
    """
    removed, total = coverage(redactor, tmp_path_factory, through_adapter=True)
    assert total[ext] > 0, f"corpus has no {ext} documents"
    assert removed[ext] == total[ext], (
        f"{total[ext] - removed[ext]} of {total[ext]} {ext} values survived"
    )


def test_the_adapter_beats_scanning_the_same_bytes_as_prose(
    redactor, tmp_path_factory
):
    """Guards against the gate passing for the wrong reason.

    If plain text scored the same, the adapters would be adding nothing and
    this whole suite would be measuring the detectors instead.
    """
    adapted, total = coverage(redactor, tmp_path_factory, through_adapter=True)
    plain, _ = coverage(redactor, tmp_path_factory, through_adapter=False)
    assert sum(adapted.values()) > sum(plain.values()) + 100, (
        f"adapter {sum(adapted.values())} vs plain {sum(plain.values())} "
        f"of {sum(total.values())}"
    )


def test_fixed_width_text_no_longer_leaks(redactor, tmp_path_factory):
    """The gap that was a strict xfail until the fixedwidth adapter landed.

    A fixed-width table is a table, but nothing in the bytes says so — the same
    layout is produced by aligned prose, and guessing wrong attributes one
    column's name to another's values. `.txt` was therefore scanned as prose
    and only the rows near the header got its context: 28 of 249 values
    survived, measured 2026-07-25.

    Dispatch now sniffs the alignment and hands a `.txt` file to the
    fixedwidth adapter when — and only when — the layout is unambiguous. Ten of
    the twelve fixed-width documents in this corpus qualify. The other two are
    single-space delimited rather than aligned, so they correctly stay prose,
    and the emails in them are found by shape alone.
    """
    removed, total = coverage(redactor, tmp_path_factory, through_adapter=True)
    assert removed["txt"] == total["txt"]


def test_every_gold_value_in_the_corpus_is_removed(redactor, tmp_path_factory):
    """With the last format landed there is nothing left to be a floor under.

    Measured 2026-07-25: 691 of 691, against 488 for the same bytes as prose.
    """
    removed, total = coverage(redactor, tmp_path_factory, through_adapter=True)
    assert sum(removed.values()) == sum(total.values())
