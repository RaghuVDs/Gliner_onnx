"""Unit tests for the messy-tolerant matching toolkit."""
from __future__ import annotations

import re

import pytest

from amex_pii_redactor.recognizers.charset import (
    AGGRESSIVE_MAP,
    CONSERVATIVE_MAP,
    DIGIT_AGGR,
    DIGIT_CONS,
    LOOKALIKE_AGGR,
    LOOKALIKE_CONS,
    SEP_RUN,
    canonicalize_digits,
    digit_class,
    digit_class_body,
    head_lookalike,
    lookalike_class_body,
    lookalikes_of,
    tail_lookalike,
)

# ---------------- canonicalize_digits: conservative ----------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("456!12..7890", "456127890"),   # planted OCR-separator SSN form
        ("123-45-6789", "123456789"),
        ("1 2 3\t4 5", "12345"),
        ("l23", "123"),                  # l -> 1
        ("O12", "012"),                  # O -> 0
        ("I9o", "190"),                  # I -> 1, o -> 0
        ("12_34/56\\78.90", "1234567890"),
        ("", None),
        ("12B34", None),                 # B not mapped in conservative
        ("12a34", None),
        ("12@34", None),
    ],
)
def test_canonicalize_conservative(raw, expected):
    assert canonicalize_digits(raw, aggressive=False) == expected


# ---------------- canonicalize_digits: aggressive ----------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("12B34", "12834"),              # B -> 8
        ("8ZZ463", "822463"),            # Z -> 2
        ("4S6!12..7B90", "456127890"),   # S->5, B->8, OCR separators
        ("1000S", "10005"),              # S -> 5
        ("G6", "66"),                    # G -> 6
        ("q9", "99"),                    # q -> 9
        ("12A34", None),                 # A excluded in both modes
        ("12E34", None),                 # E excluded
        ("hello", None),
    ],
)
def test_canonicalize_aggressive(raw, expected):
    assert canonicalize_digits(raw, aggressive=True) == expected


def test_maps_are_disjoint_and_documented():
    assert set(CONSERVATIVE_MAP) == {"O", "o", "l", "I"}
    assert set(AGGRESSIVE_MAP) == {"B", "S", "G", "Z", "q"}
    assert set(CONSERVATIVE_MAP) & set(AGGRESSIVE_MAP) == set()
    # aggressive class excludes vowels so words can't form digit runs
    for vowel in "AEUaeu":
        assert vowel not in DIGIT_AGGR


# ---------------- digit_class ----------------

def test_digit_class_bodies():
    assert digit_class(False) == "[0-9OoIl]"
    assert digit_class(True) == "[0-9OoIlBSGZq]"
    assert digit_class_body(False) == DIGIT_CONS
    assert digit_class_body(True) == DIGIT_AGGR


def test_digit_class_is_valid_regex():
    for aggr in (False, True):
        pat = re.compile(digit_class(aggr) + "+")
        assert pat.fullmatch("123")
    assert re.compile(digit_class(True) + "+").fullmatch("8ZZ463")
    assert not re.compile(digit_class(False) + "+").fullmatch("8ZZ463")


# ---------------- SEP_RUN bounding ----------------

@pytest.mark.parametrize("sep", ["", "!", "..", " \t", "-_-"])
def test_sep_run_matches_short_runs(sep):
    assert re.compile(SEP_RUN + "$").match(sep)


def test_sep_run_bounded_at_three():
    # 4+ separators must NOT be fully consumed by a single SEP_RUN
    assert re.compile(SEP_RUN + r"\Z").match("!!!!") is None


# ---------------- edge lookalike fragments ----------------

def test_lookalike_bodies_are_the_digit_bodies_without_the_digits():
    assert lookalike_class_body(False) == LOOKALIKE_CONS == "OoIl"
    assert lookalike_class_body(True) == LOOKALIKE_AGGR == "OoIlBSGZq"
    for aggr in (False, True):
        body = lookalike_class_body(aggr)
        assert set(body) == set(digit_class_body(aggr)) - set("0-9")
        assert not any(ch.isdigit() for ch in body)


@pytest.mark.parametrize(
    "digits,aggressive,expected",
    [
        ("23456", True, "SGZ"),          # the PAN leading digits
        ("0123678", True, "OoIlBGZ"),    # the ABA leading digits
        ("01", False, "OoIl"),
        ("0", True, "Oo"),
        ("9", True, "q"),
        ("0123456789", True, LOOKALIKE_AGGR),
        ("9", False, None),              # no conservative letter stands for 9
        ("347", True, None),             # 3, 4 and 7 have no lookalike at all
    ],
)
def test_lookalikes_of_selects_by_canonical_digit(digits, aggressive, expected):
    if expected is None:
        with pytest.raises(ValueError, match="no .* lookalike letter"):
            lookalikes_of(digits, aggressive)
        return
    assert lookalikes_of(digits, aggressive) == expected


def test_lookalikes_of_keeps_inventory_order():
    """Stable output keeps two recognizers' generated patterns byte-equal, which
    is what ``ScanInput.shared_pass`` keys its memo on."""
    for aggr in (False, True):
        got = lookalikes_of("0123456789", aggr)
        assert got == lookalike_class_body(aggr)
        assert lookalikes_of("0123456789", aggr) == got


def test_head_lookalike_needs_a_token_start_and_an_adjacent_digit():
    pat = re.compile(head_lookalike(True) + r"[0-9OoIlBSGZq]+")
    assert pat.search("card no 4111") is None       # 'o' is inside a word
    assert pat.search(" S3118") is not None         # token-initial, joined
    assert pat.search("S 3118") is None             # separated: not a first digit
    assert pat.search("xS3118") is None             # not a token start


def test_tail_lookalike_needs_an_adjacent_digit_and_a_token_end():
    pat = re.compile(r"[0-9]" + tail_lookalike(True))
    assert pat.search("1S ") is not None            # joined and word-final
    assert pat.search("1S3") is None                # a digit follows: not the end
    assert pat.search("1Sx") is None                # inside a word
    assert pat.search("1 S") is None                # separated from the digits


def test_edge_guards_extend_the_boundary_classes():
    assert re.compile(head_lookalike(True, guard=r"\-.")).search("-S1") is None
    assert re.compile(head_lookalike(True)).search("-S1") is not None
    assert re.compile(r"[0-9]" + tail_lookalike(True, guard=r"\-")).search("1S-") is None
    assert re.compile(r"[0-9]" + tail_lookalike(True)).search("1S-") is not None


def test_sep_run_no_catastrophic_backtracking():
    # SEP_RUN between required digits is linear; a pathological all-separator
    # string must fail fast, not hang.
    import time

    pat = re.compile(r"[0-9](?:" + SEP_RUN + r"[0-9]){8}")
    blob = "!" * 100_000
    t0 = time.perf_counter()
    assert pat.search(blob) is None
    assert time.perf_counter() - t0 < 10.0
