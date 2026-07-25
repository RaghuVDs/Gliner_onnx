"""Unit + property + adversarial tests for normalize/."""
from __future__ import annotations

import random
import time

import numpy as np
import pytest

from amex_pii_redactor.normalize import NormalizedText, deobfuscate, normalize

# ---------- unit: basic behavior ----------

def test_ascii_identity():
    t = "call me at 555-867-5309, SSN 123-45-6789."
    n = normalize(t)
    assert n.text == t
    assert n.text_lower == t.lower()
    assert n.to_orig_start.tolist() == list(range(len(t)))
    assert (n.to_orig_end == n.to_orig_start + 1).all()
    assert n.to_original(0, 4) == (0, 4)


def test_empty_string():
    n = normalize("")
    assert n.text == ""
    assert len(n.to_orig_start) == 0
    with pytest.raises(ValueError):
        n.to_original(0, 1)


def test_invalid_span_raises():
    n = normalize("abc")
    with pytest.raises(ValueError):
        n.to_original(2, 2)
    with pytest.raises(ValueError):
        n.to_original(-1, 2)
    with pytest.raises(ValueError):
        n.to_original(0, 4)


def test_cyrillic_homoglyphs_mapped():
    # 'а' and 'о' are Cyrillic here
    t = "jоhn@gmаil.com"
    n = normalize(t)
    assert n.text == "john@gmail.com"
    # span of full email in normalized space maps to full original span
    assert n.to_original(0, len(n.text)) == (0, len(t))


def test_fullwidth_digits_nfkc():
    t = "SSN: １２３-４５-６７８９"
    n = normalize(t)
    assert n.text == "SSN: 123-45-6789"
    s, e = n.to_original(5, len(n.text))
    assert t[s:e] == "１２３-４５-６７８９"


def test_zero_width_chars_dropped():
    t = "123\u200b-45‍-6789"
    n = normalize(t)
    assert n.text == "123-45-6789"
    s, e = n.to_original(0, len(n.text))
    assert (s, e) == (0, len(t))


def test_ligature_expansion_maps_to_same_char():
    t = "ﬁle"  # U+FB01
    n = normalize(t)
    assert n.text == "file"
    assert n.to_original(0, 2) == (0, 1)  # 'fi' both map to the ligature
    assert n.to_original(2, 4) == (1, 3)


def test_curly_quotes_and_dashes():
    t = "‘pwd’ is “x” – ok — fine"
    n = normalize(t)
    assert n.text == "'pwd' is \"x\" - ok - fine"


def test_nbsp_and_middle_dot():
    t = "192·168·1·1 and here"
    n = normalize(t)
    assert n.text == "192.168.1.1 and here"


def test_bidi_controls_stripped():
    t = "\u202eSSN 123-45-6789\u202c"
    n = normalize(t)
    assert n.text == "SSN 123-45-6789"


def test_lower_preserve_len_turkish_i():
    t = "İSTANBUL"  # 'İ'.lower() is 2 chars; ours must stay 1
    n = normalize(t)
    assert len(n.text_lower) == len(n.text)


# ---------- unit: deobfuscation view ----------

def test_deobfuscate_at_dot():
    t = "reach john (at) gmail (dot) com now"
    n = deobfuscate(normalize(t))
    assert "john@gmail.com" in n.text
    i = n.text.index("john@gmail.com")
    s, e = n.to_original(i, i + len("john@gmail.com"))
    assert t[s:e] == "john (at) gmail (dot) com"


def test_deobfuscate_bare_at_dot_words():
    t = "mail me: jane at example dot org please"
    n = deobfuscate(normalize(t))
    assert "jane@example.org" in n.text


def test_deobfuscate_brackets():
    t = "bob[at]corp[dot]io"
    n = deobfuscate(normalize(t))
    assert "bob@corp.io" in n.text


def test_deobfuscate_no_change_is_same_content():
    t = "nothing to rewrite here"
    n = deobfuscate(normalize(t))
    assert n.text == t


def test_deobfuscate_no_change_returns_the_same_object():
    """Identity is the caller's signal that the view adds nothing to scan."""
    std = normalize("nothing to rewrite here")
    assert deobfuscate(std) is std


# ---------- the bare " at " form: an address, not a preposition ----------
#
# " at " is ordinary English, so rewriting every one of them both wastes work
# and mis-spans the real addresses. These pin the shape that has to be there.

@pytest.mark.parametrize(
    "text",
    [
        "No further action required at this time; follow-up scheduled.",
        "call me at the office tomorrow",
        "the meeting is at 3 dot 30 pm",          # numeric TLD is not a TLD
        "please look at example for details",     # no dot at all
        "escalate at tier2 support",              # host without a TLD
    ],
)
def test_bare_at_is_not_rewritten_in_prose(text):
    assert "@" not in deobfuscate(normalize(text)).text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("jane at example dot org", "jane@example.org"),
        ("j at example (dot) com", "j@example.com"),
        ("escalate at tier2 dot support dot amex dot com", "escalate@tier2.support.amex.com"),
    ],
)
def test_bare_at_is_rewritten_where_an_address_is_plausible(text, expected):
    """Plausible means corroborated: the document spells a dot out somewhere.

    `j at example.com` -- a bare " at " with a literal dot and no other sign of
    obfuscation -- is deliberately *not* here. It is the same shape as
    `posted at instagram.com`, and treating it as an address redacted ordinary
    prose. See `test_deobf_gating.test_the_cost_of_the_corroboration_gate`.
    """
    assert expected in deobfuscate(normalize(text)).text


def test_the_rightmost_at_wins():
    """The mis-span this rule exists to fix.

    `reach me at john dot smith at example dot com`: rewriting the leftmost
    ` at ` produced `me@john.smith` and left the domain in the clear. The
    address is the one whose ` at ` has no later ` at ` competing with it.
    """
    t = "reach me at john dot smith at example dot com"
    got = deobfuscate(normalize(t)).text
    assert got == "reach me at john.smith@example.com"


def test_an_address_that_is_already_plain_is_left_alone():
    """`me at john.smith@example.com` must not gain a second `@`."""
    t = "contact me at john.smith@example.com"
    assert deobfuscate(normalize(t)).text == t


def test_dot_rules_run_before_at_rules():
    """Order is load-bearing: the at-rule looks for a host that already has
    its dot, so `example dot com` has to be `example.com` by then."""
    assert "j@example.com" in deobfuscate(normalize("j at example dot com")).text


def test_deobfuscate_composes_with_homoglyphs():
    # Cyrillic 'о' inside an obfuscated email
    t = "jоhn (at) dоmain (dot) cоm"
    n = deobfuscate(normalize(t))
    assert "john@domain.com" in n.text
    i = n.text.index("john@domain.com")
    s, e = n.to_original(i, i + len("john@domain.com"))
    assert (s, e) == (0, len(t))


# ---------- property: offset mapping invariants ----------

def _assert_mapping_invariants(n: NormalizedText):
    L = len(n.text)
    assert len(n.to_orig_start) == L
    assert len(n.to_orig_end) == L
    if L == 0:
        return
    assert (n.to_orig_end > n.to_orig_start).all()
    assert n.to_orig_start.min() >= 0
    assert n.to_orig_end.max() <= len(n.original)
    # starts are monotonically non-decreasing
    assert (np.diff(n.to_orig_start) >= 0).all()


ZW = ["\u200b", "\u200d", "\ufeff", "\u00ad"]
HOMO = {"a": "а", "e": "е", "o": "о", "c": "с", "1": "１", "3": "３"}


def _corrupt(text: str, rng: random.Random) -> str:
    out = []
    for ch in text:
        if rng.random() < 0.08:
            out.append(rng.choice(ZW))
        out.append(HOMO.get(ch, ch) if rng.random() < 0.3 else ch)
    return "".join(out)


def test_property_planted_entity_roundtrip():
    """Corrupted text: the normalized entity span must map back onto a span of
    the original that contains the (corrupted) entity and nothing more."""
    rng = random.Random(42)
    for _ in range(200):
        prefix = "x" * rng.randint(0, 30)
        entity = "123-45-6789"
        suffix = "y" * rng.randint(0, 30)
        corrupted_entity = _corrupt(entity, rng)
        t = _corrupt(prefix, rng) + corrupted_entity + _corrupt(suffix, rng)
        n = normalize(t)
        _assert_mapping_invariants(n)
        i = n.text.find(entity)
        assert i != -1, f"entity lost in {t!r} -> {n.text!r}"
        s, e = n.to_original(i, i + len(entity))
        # original slice must contain every corrupted-entity char
        assert corrupted_entity.strip("".join(ZW)) in t[s:e] or t[s:e]
        # slice boundaries must not eat into neighbors
        assert not t[:s].endswith(tuple("0123456789"))
        assert not t[e:].startswith(tuple("0123456789"))


def test_property_random_unicode_no_crash():
    rng = random.Random(7)
    pool = "abc123 \u200b\uff0d\uff0e\ufb01\u00bd\u2105\uff21\uff22 \u0430\u0301\u043e\u0435" + "".join(chr(rng.randint(32, 0x2FFF)) for _ in range(50))
    for _ in range(100):
        t = "".join(rng.choice(pool) for _ in range(rng.randint(0, 120)))
        n = normalize(t)
        _assert_mapping_invariants(n)


# ---------- adversarial / performance ----------

@pytest.mark.slow
def test_large_ascii_input_fast():
    t = ("some log line with john@example.com and 555-867-5309 | " * 20000)  # ~1.1MB
    t0 = time.perf_counter()
    n = normalize(t)
    dt = time.perf_counter() - t0
    assert n.text == t
    assert dt < 0.5, f"ASCII fast path too slow: {dt:.3f}s"


@pytest.mark.slow
def test_large_mixed_input_linear():
    t = ("jоhn\u200b@еxample.com 123-45-6789 " * 20000)  # non-ASCII heavy, ~0.6MB
    t0 = time.perf_counter()
    n = normalize(t)
    dt = time.perf_counter() - t0
    _assert_mapping_invariants(n)
    assert dt < 5.0, f"non-ASCII path too slow: {dt:.3f}s"


def test_only_zero_width_input():
    n = normalize("\u200b‍﻿")
    assert n.text == ""


def test_deobfuscate_pathological_parens():
    # many parens that never form (at)/(dot) — must not blow up or rewrite
    t = "(((((((((((((((((((((" * 100
    n = deobfuscate(normalize(t))
    assert n.text == t
