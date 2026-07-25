"""Window chunking under two budgets, and the properties that keep it safe.

Every span the model can emit must lie fully inside at least one window, or it
is unreachable — a silent non-detection. The overlap is what guarantees that,
and the word budget must not be allowed to undermine it.
"""
from __future__ import annotations

import itertools

import pytest

from amex_pii_redactor import ConfigError, RedactorConfig
from amex_pii_redactor.ml.chunking import chunk_words

MAX_SPAN_WIDTH = 12  # what the model can emit; overlap must cover it


def windows(counts, budget, overlap, word_budget=None):
    return list(chunk_words(counts, budget, overlap, word_budget))


def ones(n: int) -> list[int]:
    """n words of one token each — the word budget binds, the token one does not."""
    return [1] * n


# ---------------------------------------------------------------- basics


def test_empty_input_yields_nothing():
    assert windows([], 100, 24) == []


def test_single_window_when_everything_fits():
    assert windows(ones(10), 100, 24) == [(0, 10)]


def test_token_budget_still_binds_without_a_word_budget():
    # 100 words of 3 tokens each, budget 30 -> 10 words per window
    assert windows([3] * 100, 30, 0)[0] == (0, 10)


def test_word_budget_binds_when_it_is_the_smaller_limit():
    assert windows(ones(500), 1000, 0, 100)[0] == (0, 100)


def test_token_budget_binds_when_it_is_the_smaller_limit():
    assert windows([10] * 500, 100, 0, 1000)[0] == (0, 10)


@pytest.mark.parametrize("word_budget", [None, 0, -1])
def test_falsy_word_budget_means_no_word_limit(word_budget):
    """`None` is the documented default and must not silently cap anything."""
    assert windows(ones(300), 10_000, 24, word_budget) == [(0, 300)]


# ------------------------------------------------------- coverage properties


@pytest.mark.parametrize("n", [1, 2, 13, 50, 137, 500])
@pytest.mark.parametrize("word_budget", [None, 24, 100, 220])
def test_every_word_appears_in_some_window(n, word_budget):
    got = windows(ones(n), 10_000, 12, word_budget)
    seen = set()
    for s, e in got:
        seen.update(range(s, e))
    assert seen == set(range(n))


@pytest.mark.parametrize("n", [50, 137, 500])
@pytest.mark.parametrize("word_budget", [None, 100, 220])
def test_windows_are_ordered_and_advance(n, word_budget):
    """A window that fails to advance is an infinite loop, not a slow scan."""
    got = windows(ones(n), 10_000, 12, word_budget)
    for (s1, e1), (s2, e2) in itertools.pairwise(got):
        assert s2 > s1, "window start must advance"
        assert e2 > e1, "window end must advance"
        assert s2 < e1, "consecutive windows must overlap"


@pytest.mark.parametrize("word_budget", [None, 100, 220])
def test_every_short_span_lies_wholly_inside_some_window(word_budget):
    """The property the overlap exists for.

    A span the model can emit (up to 12 words) that straddles every window
    boundary would be unreachable — the model would never see it whole.
    """
    n = 500
    got = windows(ones(n), 10_000, MAX_SPAN_WIDTH * 2, word_budget)
    for start in range(n):
        for width in range(1, MAX_SPAN_WIDTH + 1):
            end = start + width
            if end > n:
                continue
            assert any(s <= start and end <= e for s, e in got), (
                f"span [{start}, {end}) fits in no window"
            )


def test_oversized_word_gets_its_own_window():
    """A base64 blob longer than the whole budget must not stall chunking."""
    counts = [1, 1, 5000, 1, 1]
    got = windows(counts, 100, 0)
    assert (2, 3) in got
    seen = {i for s, e in got for i in range(s, e)}
    assert seen == {0, 1, 2, 3, 4}


def test_word_budget_of_one_still_terminates():
    got = windows(ones(5), 10_000, 0, 1)
    assert got == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]


def test_overlap_larger_than_the_window_still_advances():
    """Degenerate config: the +1 floor is what stops this looping forever."""
    got = windows(ones(20), 10_000, 500, 5)
    assert len(got) <= 20
    assert got[-1][1] == 20


# ----------------------------------------------------------------- config


def test_config_rejects_a_word_budget_that_cannot_advance():
    """Below twice the overlap the window barely moves; reject it loudly."""
    with pytest.raises(ConfigError, match="max_chunk_words"):
        RedactorConfig(max_chunk_words=20, chunk_overlap_words=24)


def test_config_accepts_exactly_twice_the_overlap():
    assert RedactorConfig(max_chunk_words=48, chunk_overlap_words=24).max_chunk_words == 48


def test_word_budget_defaults_to_off():
    """It is documented as off because turning it on can drop a real name."""
    assert RedactorConfig().max_chunk_words is None
