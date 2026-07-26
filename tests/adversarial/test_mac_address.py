"""Adversarial tests for the MAC address recognizer (SDE_23).

Three things are being defended, and only the first is about the regex:

- a MAC must not fire on a **time**. `00:05:9A` and `10:30:45` are the shapes
  that make this recognizer dangerous in a call transcript, which is timestamped
  on every line;
- it must not become a **competitor to the IPv6 recognizer**. Both read
  colon-separated hex, so the split has to hold in both directions: a MAC is
  never SDE_57 and an IPv6 address is never SDE_23;
- the Cisco dotted form must not become `version 10.2.31.4` in a new alphabet.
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


def sdes(redactor, text):
    return {f.sde_id: text[f.start:f.end] for f in redactor.redact(text).findings}


# ---------------- the leak this closed ----------------

@pytest.mark.parametrize(
    "text",
    [
        # Verbatim from the reference call transcript, timestamps and all.
        ("[00:01:52] AGENT: Okay, I see your current IP address on the mobile "
         "app is 10.0.0.45, and device MAC address 00:1A:2B:3C:4D:5E."),
        ("[00:01:08] AGENT: I see your network IP is 10.200.1.88, workstation "
         "hostname WSK-CHI-8821, MAC address 00:05:9A:3C:7B:00."),
    ],
)
def test_transcript_mac_addresses_are_redacted(redactor, text):
    out = redactor.redact(text).redacted_text
    assert "00:1A:2B:3C:4D:5E" not in out
    assert "00:05:9A:3C:7B:00" not in out


def test_the_line_timestamp_is_not_taken_as_an_address(redactor):
    """Every transcript line opens with `[HH:MM:SS]`. If those became findings
    the whole corpus would be redacted into uselessness."""
    text = "[00:01:52] AGENT: device MAC address 00:1A:2B:3C:4D:5E confirmed."
    out = redactor.redact(text).redacted_text
    assert out.startswith("[00:01:52] AGENT:"), out


# ---------------- no competition with IPv6 ----------------

@pytest.mark.parametrize(
    "mac",
    ["00:1A:2B:3C:4D:5E", "00:05:9A:3C:7B:00", "aa:bb:cc:dd:ee:ff",
     "00-1A-2B-3C-4D-5E", "001A.2B3C.4D5E"],
)
def test_a_mac_is_never_labelled_an_ip_address(redactor, mac):
    found = sdes(redactor, f"hardware {mac} logged")
    assert found.get("SDE_23") == mac
    assert "SDE_57" not in found, found


@pytest.mark.parametrize(
    "addr",
    ["2001:0db8:85a3:0000:0000:8a2e:0370:7334",
     "2001:db8:85a3:0:0:8a2e:370:7334",
     "fe80::a2bb:ccff:fe33:4455",
     "::1"],
)
def test_an_ipv6_address_is_never_labelled_an_online_identifier(redactor, addr):
    found = sdes(redactor, f"ipv6 {addr} logged")
    assert found.get("SDE_57") == addr
    assert "SDE_23" not in found, found


def test_six_groups_cannot_be_carved_out_of_an_ipv6_address(redactor):
    """The boundary guards, stated as the property they exist for."""
    text = "ipv6 00:11:22:33:44:55:66:77 logged"
    found = sdes(redactor, text)
    assert "SDE_23" not in found, found


# ---------------- near-misses that must NOT match ----------------

@pytest.mark.parametrize(
    "text",
    [
        # Times, in every shape a transcript or log writes them.
        "the meeting ran 00:05:9A over",
        "elapsed 10:30:45 total",
        "at 23:59:59 exactly",
        "duration 01:02:03 recorded",
        "timestamp 2026-07-24 10:30:45 done",
        "window 09:00:00 to 17:30:00 daily",
        # Versions and serials in the Cisco alphabet.
        "release 1234.5678.9012 shipped",
        "firmware 0012.3456.7890 build",
        "part 1111.2222.3333 ordered",
        # Structurally wrong.
        "x 00:1A-2B:3C-4D:5E y",          # separators mixed
        "seven groups 00:11:22:33:44:55:66 here",
        "five groups 00:11:22:33:44 here",
        "mac 00:00:00:00:00:00 unspecified",
        "mac ff:ff:ff:ff:ff:ff broadcast",
        "mac 00:1G:2B:3C:4D:5E not hex",
    ],
)
def test_near_misses_are_not_mac_addresses(redactor, text):
    found = sdes(redactor, text)
    assert "SDE_23" not in found, found


def test_prose_about_macs_is_left_alone(redactor):
    """`mac` is a context word and also a word. It only boosts, never gates,
    but a recognizer that redacted the sentence describing the address would
    be the `merchant` failure again."""
    text = (
        "The Mac laptop's network adapter was replaced and the physical "
        "address on the asset record still needs updating."
    )
    assert redactor.redact(text).redacted_text == text


# ---------------- offsets ----------------

@pytest.mark.parametrize(
    "text",
    ["mac 00:1A:2B:3C:4D:5E ok", "mac 00-1A-2B-3C-4D-5E ok",
     "mac 001A.2B3C.4D5E ok", "mac\u200b 00:1A:2B:3C:4D:5E ok"],
)
def test_offsets_index_the_original_text(redactor, text):
    for f in redactor.redact(text).findings:
        assert text[f.start:f.end] == f.matched_text


def test_two_macs_on_one_line_are_both_found(redactor):
    text = "wired 00:1A:2B:3C:4D:5E and wireless AA:BB:CC:DD:EE:01 both up"
    out = redactor.redact(text).redacted_text
    assert "00:1A:2B:3C:4D:5E" not in out
    assert "AA:BB:CC:DD:EE:01" not in out


# ---------------- ReDoS ceilings ----------------

@pytest.mark.parametrize(
    "text",
    [
        "mac " + "00:" * 200_000,               # endless octet groups
        "mac " + "AB" * 200_000,                # one enormous hex run
        "mac " + "0011.2233." * 100_000,        # endless Cisco groups
        "mac " + "00:1A:2B:3C:4D" * 40_000,     # five groups, repeated
        "mac " + "-".join(["00"] * 200_000),    # one giant hyphen chain
    ],
)
def test_no_backtracking_blowup(redactor, text):
    t0 = time.perf_counter()
    redactor.redact(text)
    assert time.perf_counter() - t0 < 10.0
