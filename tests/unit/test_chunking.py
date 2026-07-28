"""Window chunking under two budgets, and the properties that keep it safe.

Every span the model can emit must lie fully inside at least one window, or it
is unreachable — a silent non-detection. The overlap is what guarantees that,
and the word budget must not be allowed to undermine it.
"""
from __future__ import annotations

import itertools

import pytest

from amex_pii_redactor import ConfigError, RedactorConfig
from amex_pii_redactor.ml.chunking import boundary_words, chunk_words
from amex_pii_redactor.ml.splitter import split_words

MAX_SPAN_WIDTH = 12  # what the model can emit; overlap must cover it


def windows(counts, budget, overlap, word_budget=None, **kw):
    return list(chunk_words(counts, budget, overlap, word_budget, **kw))


def marks(text: str, *, paragraphs_only: bool = False) -> frozenset[int]:
    return boundary_words(split_words(text), text, paragraphs_only=paragraphs_only)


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


# --------------------------------------------------- boundary detection


def test_sentence_start_is_the_word_after_a_terminator():
    text = "Alpha beta gamma. Delta epsilon."
    # words: Alpha(0) beta(1) gamma(2) .(3) Delta(4) epsilon(5) .(6)
    assert marks(text) == frozenset({4})


@pytest.mark.parametrize("text", [
    "the total was 3.14 dollars",          # decimal: no space around the dot
    "call 919.805.0868 today",             # dotted phone number
    "the U.S. government said so",         # abbreviation, lower-case follow-on
    "see fig. 4 for details",              # abbreviation, digit follow-on
])
def test_a_dot_inside_a_token_is_not_a_sentence(text):
    """The three guards: whitespace, a real terminator, an upper-case head."""
    assert marks(text) == frozenset()


def test_closing_quote_between_the_terminator_and_the_next_sentence():
    text = 'He said "go." Then she left.'
    got = marks(text)
    words = split_words(text)
    assert [words[i].text for i in sorted(got)] == ["Then"]


def test_a_newline_is_a_paragraph_boundary_in_both_modes():
    text = "alpha beta\ngamma delta"
    assert marks(text) == frozenset({2})
    assert marks(text, paragraphs_only=True) == frozenset({2})


def test_paragraph_mode_ignores_sentence_punctuation():
    text = "Alpha beta. Gamma delta.\nEpsilon zeta."
    words = split_words(text)
    sent = marks(text)
    para = marks(text, paragraphs_only=True)
    assert [words[i].text for i in sorted(para)] == ["Epsilon"]
    assert para < sent, "every paragraph start is also a sentence start"


def test_the_packed_adapter_separators_are_paragraph_boundaries():
    """`driver.UNIT_SEP` and `GROUP_SEP` are newlines, so packed cells are all
    boundaries — the packed path is boundary-*rich*, not boundary-free."""
    from amex_pii_redactor.adapters.driver import GROUP_SEP, UNIT_SEP

    text = UNIT_SEP.join(["cell1", "cell2"]) + GROUP_SEP + "cell3"
    assert marks(text, paragraphs_only=True) == frozenset({1, 2})


def test_a_blob_with_no_punctuation_and_no_newline_has_no_boundaries():
    """The degradation case the packed path must fall back to."""
    text = " ".join("f47ac10b58cc4372a5670e02b2c3d479" for _ in range(50))
    assert marks(text) == frozenset()
    assert marks(text, paragraphs_only=True) == frozenset()


def test_boundary_detection_on_empty_and_single_word_input():
    assert marks("") == frozenset()
    assert marks("alpha") == frozenset()


# ------------------------------------------------------------- snapping


def test_snapping_pulls_a_cut_back_onto_a_boundary():
    got = windows(ones(300), 10_000, 24, 100, boundaries={90, 200}, snap_words=32)
    assert got[0] == (0, 90), "the 100-word cut snapped back to the boundary at 90"


def test_snapping_never_moves_a_cut_forward():
    """Forwards would overrun the token budget; only backwards is legal."""
    got = windows(ones(300), 10_000, 24, 100, boundaries={110, 150}, snap_words=32)
    assert got[0] == (0, 100)


def test_no_boundary_within_tolerance_is_exactly_the_unsnapped_cut():
    plain = windows(ones(300), 10_000, 24, 100)
    snapped = windows(ones(300), 10_000, 24, 100, boundaries={5}, snap_words=32)
    assert snapped == plain


@pytest.mark.parametrize("boundaries", [None, frozenset(), set()])
def test_no_boundaries_at_all_is_exactly_the_unsnapped_cut(boundaries):
    plain = windows(ones(500), 10_000, 24, 100)
    assert windows(ones(500), 10_000, 24, 100,
                   boundaries=boundaries, snap_words=32) == plain


def test_snap_words_zero_disables_snapping_even_with_boundaries():
    plain = windows(ones(500), 10_000, 24, 100)
    assert windows(ones(500), 10_000, 24, 100,
                   boundaries=set(range(500)), snap_words=0) == plain


def test_the_last_window_is_never_snapped():
    """Snapping the final cut would leave the document's tail unscanned."""
    got = windows(ones(150), 10_000, 24, 100, boundaries={140}, snap_words=32)
    assert got[-1][1] == 150
    seen = {i for s, e in got for i in range(s, e)}
    assert seen == set(range(150))


@pytest.mark.parametrize("n", [1, 2, 13, 137, 500])
@pytest.mark.parametrize("step", [3, 7, 40])
def test_every_word_still_appears_in_some_window_when_snapping(n, step):
    got = windows(ones(n), 10_000, 24, 100,
                  boundaries=set(range(0, n, step)), snap_words=32)
    seen = {i for s, e in got for i in range(s, e)}
    assert seen == set(range(n))


@pytest.mark.parametrize("step", [3, 7, 40, 97])
@pytest.mark.parametrize("word_budget", [None, 100, 220])
def test_containment_survives_snapping(step, word_budget):
    """The invariant the overlap exists for, under every snap.

    Snapping moves cuts backwards only, so an overlap can grow but never
    shrink — this is the property that claim has to earn.
    """
    n = 500
    got = windows(ones(n), 10_000, MAX_SPAN_WIDTH * 2, word_budget,
                  boundaries=set(range(0, n, step)), snap_words=32)
    for start in range(n):
        for width in range(1, MAX_SPAN_WIDTH + 1):
            end = start + width
            if end > n:
                continue
            assert any(s <= start and end <= e for s, e in got), (
                f"span [{start}, {end}) fits in no window"
            )


@pytest.mark.parametrize("snap", [1, 32, 500, 10_000])
def test_snapping_terminates_however_large_the_tolerance(snap):
    """A snap wider than the window must not stall or loop."""
    got = windows(ones(400), 10_000, 24, 100,
                  boundaries=set(range(400)), snap_words=snap)
    assert len(got) <= 400
    assert got[-1][1] == 400
    for (s1, _e1), (s2, _e2) in itertools.pairwise(got):
        assert s2 > s1


def test_snapping_never_enlarges_a_window():
    """Cuts only move backwards, so no snapped window can exceed the budget."""
    plain = windows([3] * 400, 300, 24)
    snapped = windows([3] * 400, 300, 24, boundaries=set(range(400)), snap_words=32)
    for s, e in snapped:
        assert sum([3] * (e - s)) <= 300
    assert max(e - s for s, e in snapped) <= max(e - s for s, e in plain)


def test_snapping_with_a_degenerate_overlap_larger_than_the_window():
    got = windows(ones(60), 10_000, 500, 5, boundaries=set(range(60)), snap_words=32)
    assert got[-1][1] == 60
    assert len({i for s, e in got for i in range(s, e)}) == 60


# ------------------------------------------------------- snapping config


def test_config_rejects_an_unknown_snap_strategy():
    with pytest.raises(ConfigError, match="chunk_snap"):
        RedactorConfig(chunk_snap="clause")


def test_config_rejects_a_negative_snap_distance():
    with pytest.raises(ConfigError, match="chunk_snap_words"):
        RedactorConfig(chunk_snap_words=-1)


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
def test_config_accepts_the_two_strategies(strategy):
    assert RedactorConfig(chunk_snap=strategy).chunk_snap == strategy


def test_snapping_defaults_to_off():
    """Measured and rejected: see docs/performance.md."""
    assert RedactorConfig().chunk_snap is None
