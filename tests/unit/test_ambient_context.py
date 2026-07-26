"""AmbientContext: region-scoped context, and the lookup that resolves it.

A CSV column header sits one line above the first cell and thousands of
characters above the last. A distance-based window reaches a few rows of it and
no more, so the same value is redacted at the top of a file and left in the
clear at the bottom — the worst kind of failure, because the file looks
redacted. Ambient context attaches the column name to the range its cells
occupy instead.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers.base import (
    NO_AMBIENT,
    AmbientContext,
    ScanInput,
)

# ------------------------------------------------------------------ lookup


def test_empty_context_is_falsy_and_never_matches():
    assert not NO_AMBIENT
    assert NO_AMBIENT.for_span(0, 10) is None


def test_for_span_finds_the_containing_region():
    ctx = AmbientContext(bounds=((0, 10), (10, 20), (20, 30)),
                         texts=("first", "second", "third"))
    assert ctx.for_span(0, 5) == "first"
    assert ctx.for_span(10, 20) == "second"
    assert ctx.for_span(25, 30) == "third"


def test_span_straddling_two_regions_belongs_to_neither():
    """Ambiguous ownership must not silently pick one."""
    ctx = AmbientContext(bounds=((0, 10), (10, 20)), texts=("a", "b"))
    assert ctx.for_span(8, 12) is None


def test_span_outside_every_region_returns_none():
    ctx = AmbientContext(bounds=((10, 20),), texts=("a",))
    assert ctx.for_span(0, 5) is None
    assert ctx.for_span(25, 30) is None


def test_gaps_between_regions_are_allowed():
    ctx = AmbientContext(bounds=((0, 5), (100, 105)), texts=("a", "b"))
    assert ctx.for_span(1, 4) == "a"
    assert ctx.for_span(50, 60) is None
    assert ctx.for_span(101, 104) == "b"


def test_lookup_is_correct_across_many_regions():
    n = 500
    ctx = AmbientContext(
        bounds=tuple((i * 10, i * 10 + 10) for i in range(n)),
        texts=tuple(f"col{i}" for i in range(n)),
    )
    for i in range(n):
        assert ctx.for_span(i * 10 + 2, i * 10 + 8) == f"col{i}"


def test_parallel_arrays_are_enforced():
    with pytest.raises(ValueError, match="parallel"):
        AmbientContext(bounds=((0, 10),), texts=())


@pytest.mark.parametrize(
    "bounds",
    [
        ((10, 20), (0, 10)),      # unsorted
        ((0, 10), (5, 15)),       # overlapping
        ((10, 5),),               # inverted
    ],
)
def test_malformed_bounds_are_rejected(bounds):
    """A wrong map here would attach one column's name to another's values."""
    with pytest.raises(ValueError, match="sorted and non-overlapping"):
        AmbientContext(bounds=bounds, texts=tuple("x" for _ in bounds))


def test_touching_regions_are_allowed():
    AmbientContext(bounds=((0, 10), (10, 20)), texts=("a", "b"))


# ------------------------------------------------------- through the engine


ABA = "021000021"


def _rows(header_word: str, count: int) -> tuple[str, AmbientContext]:
    """One column of `count` rows, each cell tagged with `header_word`."""
    cells, bounds, texts, pos = [], [], [], 0
    for i in range(count):
        cell = f"row{i:04d},{ABA}\n"
        start = pos + len(f"row{i:04d},")
        bounds.append((start, start + len(ABA)))
        texts.append(header_word)
        cells.append(cell)
        pos += len(cell)
    return "".join(cells), AmbientContext(bounds=tuple(bounds), texts=tuple(texts))


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def test_every_row_is_redacted_however_far_from_the_header(redactor):
    text, ambient = _rows("routing_number", 500)
    out = redactor.redact(text, ambient=ambient).redacted_text
    assert ABA not in out
    assert out.count("<BANK_ACCOUNT_NUMBER>") == 500


def test_the_last_row_is_far_outside_any_context_window(redactor):
    """Without ambient context this is exactly the row that leaks."""
    text, _ = _rows("routing_number", 500)
    assert len(text) > 5_000
    assert ABA in redactor.redact(text).redacted_text, (
        "test is vacuous: the header window already reached these rows"
    )


def test_an_unrelated_column_name_redacts_nothing(redactor):
    """The precision direction: same digits, different column."""
    text, ambient = _rows("qty", 200)
    out = redactor.redact(text, ambient=ambient).redacted_text
    assert out.count(ABA) == 200
    assert "<BANK_ACCOUNT_NUMBER>" not in out


def test_camel_case_column_names_work_too(redactor):
    text, ambient = _rows("routingNumber", 50)
    assert ABA not in redactor.redact(text, ambient=ambient).redacted_text


def test_ambient_applies_only_inside_its_own_bounds(redactor):
    """A value in an untagged region must not borrow a neighbour's header.

    Two *different* numbers, because the same one twice no longer tests this:
    identity propagation would claim the second occurrence on the strength of
    the first, which is correct behaviour for one account appearing twice and
    would mask the scoping question being asked here.
    """
    other = "071000013"
    text = f"tagged {ABA} then untagged {other} at the end"
    first = text.index(ABA)
    ambient = AmbientContext(
        bounds=((first, first + len(ABA)),), texts=("routing_number",)
    )
    out = redactor.redact(text, ambient=ambient).redacted_text
    assert out.count("<BANK_ACCOUNT_NUMBER>") == 1
    assert other in out, "the untagged value has no context and must stay"


def test_the_same_value_twice_is_propagated_across_bounds(redactor):
    """The companion case, so the scoping test above cannot be misread.

    Ambient context does not reach the second occurrence -- identity does. One
    account number is one account number wherever it appears.
    """
    text = f"tagged {ABA} then untagged {ABA} at the end"
    first = text.index(ABA)
    ambient = AmbientContext(
        bounds=((first, first + len(ABA)),), texts=("routing_number",)
    )
    out = redactor.redact(text, ambient=ambient).redacted_text
    assert ABA not in out
    assert out.count("<BANK_ACCOUNT_NUMBER>") == 2


def test_no_ambient_argument_is_the_pre_existing_behaviour(redactor):
    text = f"routing number {ABA} and a bare {ABA}"
    assert redactor.redact(text).redacted_text == (
        redactor.redact(text, ambient=NO_AMBIENT).redacted_text
    )


def test_ambient_cannot_veto_a_checksum_confirmed_finding(redactor):
    """Ambient is a positive channel only.

    A column called `notes` says nothing about whether its contents are a card
    number; the Luhn check does. Treating an unrecognized column name as a
    suppressor would turn every unmapped field into a redaction hole.
    """
    pan = "4111111111111111"
    text = f"note,{pan}\n"
    start = text.index(pan)
    ambient = AmbientContext(bounds=((start, start + len(pan)),), texts=("notes",))
    assert pan not in redactor.redact(text, ambient=ambient).redacted_text


def test_scan_input_defaults_to_no_ambient():
    assert ScanInput({}).ambient is NO_AMBIENT
