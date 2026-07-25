"""Unit tests for the messy-tolerant matching toolkit."""
from __future__ import annotations

import re

import pytest

from amex_pii_redactor.recognizers.charset import (
    AGGRESSIVE_MAP,
    CONSERVATIVE_MAP,
    DIGIT_AGGR,
    DIGIT_CONS,
    SEP_RUN,
    canonicalize_digits,
    digit_class,
    digit_class_body,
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


def test_sep_run_no_catastrophic_backtracking():
    # SEP_RUN between required digits is linear; a pathological all-separator
    # string must fail fast, not hang.
    import time

    pat = re.compile(r"[0-9](?:" + SEP_RUN + r"[0-9]){8}")
    blob = "!" * 100_000
    t0 = time.perf_counter()
    assert pat.search(blob) is None
    assert time.perf_counter() - t0 < 2.0
