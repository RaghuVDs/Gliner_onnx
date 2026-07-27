"""Adversarial and messy-real-world tests for the full pattern pipeline."""
from __future__ import annotations

import itertools
import time

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


# ---------------- evasion attempts that MUST be caught ----------------

@pytest.mark.parametrize(
    "text,mask",
    [
        ("ssn 123\u200b-45\u200d-6789", "<SSN>"),        # zero-width chars
        ("ssn １２３-４５-６７８９", "<SSN>"),                  # fullwidth digits
        ("ssn l23-45-6789", "<SSN>"),                          # l for 1
        ("ssn 123.45.6789", "<SSN>"),                          # dot separators
        ("ssn 1 2 3 - 4 5 - 6 7 8 9", "<SSN>"),                # spaced out
        ("card 3782 822463 10005", "<AMEX_ACCOUNT_NUMBER>"),   # spaced PAN
        ("card 3782-822463-10005", "<AMEX_ACCOUNT_NUMBER>"),   # dashed PAN
        ("mail jоhn@gmаil.com", "<EMAIL_ADDRESS>"),            # Cyrillic homoglyphs
        ("mail bob (at) corp (dot) io", "<EMAIL_ADDRESS>"),    # (at)/(dot)
        ("mail bob[at]corp[dot]io", "<EMAIL_ADDRESS>"),        # [at]/[dot]
        ("mail jane at example dot org", "<EMAIL_ADDRESS>"),   # bare at/dot
        ("\u202essn 123-45-6789\u202c", "<SSN>"),      # bidi override wrap
    ],
)
def test_evasions_caught(redactor, text, mask):
    out = redactor.redact(text).redacted_text
    assert mask in out, out


# ---------------- near-misses that must NOT match ----------------

@pytest.mark.parametrize(
    "text",
    [
        "ref 4111111111111112 bad luhn",   # 'ref' names no payment instrument
        "ssn 078-05-1120 known fake",      # nobody's SSN, excluded from both arms
        "version 10.2.31.4 released",
        "order total 1234.56 paid",
        "build 2024.01.15 deployed",
        "ticket id 12345 assigned",
        "growth of 1.5, 2.7 percent",
        "pi is 3.14159265358979",
    ],
)
def test_near_misses_ignored(redactor, text):
    fs = redactor.analyze(text)
    assert fs == [], [(f.sde_id, f.matched_text, f.score) for f in fs]


@pytest.mark.parametrize(
    ("text", "sde_id"),
    [
        ("ssn 666-12-3456 invalid area", "SDE_11"),
        ("routing 021000022 bad checksum", "SDE_02"),
    ],
)
def test_a_near_miss_beside_its_own_label_is_not_a_near_miss(redactor, text, sde_id):
    """Both of these used to sit in the list above, and both were wrong.

    An area of `666` is impossible and `021000022` is one digit off the Fed's
    published example — which makes each of them a Social Security Number and a
    routing number that somebody typed, transcribed or scanned incorrectly, not
    a number that happens to look like one. The label is written beside it in
    the same sentence. See `tests/adversarial/test_checksum_fail_shape.py`.
    """
    assert sde_id in {f.sde_id for f in redactor.analyze(text)}


# ---------------- structure / boundary edge cases ----------------

def test_entity_at_text_start_and_end(redactor):
    assert redactor.redact("123-45-6789 is the ssn").redacted_text.startswith("<SSN>")
    assert redactor.redact("the ssn is 123-45-6789").redacted_text.endswith("<SSN>")


def test_back_to_back_entities(redactor):
    out = redactor.redact("ssn 123-45-6789 216-65-4321 both").redacted_text
    assert out.count("<SSN>") == 2


def test_same_entity_repeated(redactor):
    out = redactor.redact("ssn 123-45-6789 and again 123-45-6789").redacted_text
    assert out.count("<SSN>") == 2


def test_entity_inside_punctuation(redactor):
    out = redactor.redact('("ssn: 123-45-6789!")').redacted_text
    assert "<SSN>" in out and "123-45-6789" not in out


def test_multiline_document(redactor):
    text = "line1 ssn 123-45-6789\nline2 email a@b.io\r\nline3 phone 555-867-5309\n"
    out = redactor.redact(text).redacted_text
    assert "<SSN>" in out and "<EMAIL_ADDRESS>" in out and "<PHONE_NUMBER>" in out
    assert out.count("\n") == text.count("\n")


def test_crlf_offsets_intact(redactor):
    text = "a\r\nssn 123-45-6789\r\nb"
    res = redactor.redact(text)
    f = res.findings[0]
    assert text[f.start:f.end] == "123-45-6789"


def test_json_and_kv_payloads(redactor):
    text = '{"ssn":"123-45-6789","email":"a@b.io","note":"ok"}'
    out = redactor.redact(text).redacted_text
    assert "123-45-6789" not in out and "a@b.io" not in out


def test_csv_row(redactor):
    text = "John,123-45-6789,a@b.io,555-867-5309,ssn on file"
    out = redactor.redact(text).redacted_text
    assert "123-45-6789" not in out and "a@b.io" not in out


# ---------------- OCR letter<->digit substitution ----------------

@pytest.mark.parametrize(
    "text,mask",
    [
        ("ssn 4S6!12..7B90 on file", "<SSN>"),                 # S->5, B->8, !/.. seps
        ("SSN provided: 456!12..7890", "<SSN>"),               # weird separators only
        ("card 37B2 B22463 lOOO5 charged", "<AMEX_ACCOUNT_NUMBER>"),
        ("Visa 4III-IIII-IIII-III1 declined", "<PAYMENT_CARD_NUMBER>"),
        ("routing number 0Z1000021 for the wire", "<BANK_ACCOUNT_NUMBER>"),
        ("EIN 5Z-l234567 on record", "<TAX_ID>"),
        ("call (5S5) 8G7-53O9 today", "<PHONE_NUMBER>"),
        ("ѕѕn 4S6-12-7B90", "<SSN>"),                # Cyrillic homoglyph + OCR
        # first / last character OCR'd as a letter — see
        # tests/functional/test_ocr_edge_tolerance.py for the full sweep
        ("card no 5575GB490l1OG19O. ", "<PAYMENT_CARD_NUMBER>"),
        ("Amex card 377qOB9qS54760O on file", "<AMEX_ACCOUNT_NUMBER>"),
        ("routing number GS844O1ZZ today", "<BANK_ACCOUNT_NUMBER>"),
        ("ABA GqS236G6l. ", "<BANK_ACCOUNT_NUMBER>"),
    ],
)
def test_ocr_substitutions_caught(redactor, text, mask):
    out = redactor.redact(text).redacted_text
    assert mask in out, out


@pytest.mark.parametrize(
    "text",
    [
        "the GLASSES on the shelf were dusty",
        "account for BOSSES only",
        "assess the success of the business",
        "1000S of miles earned this year",
        "SKU 8ZZ463 restocked this morning",
        "routing the SGZB shipment to the depot",   # 'routing' context, still clean
        "the ZZBS module failed its self-test",
        # edge tolerance must not let a neighbouring word donate a character.
        # `reference` and `invoice` name no payment instrument, so the card
        # shape arm is context-gated out of both -- which is the point of
        # keeping them here rather than beside the word `card`.
        "reference 4486140357607863 logged for audit",
        "SO the invoice 4486140357607863 lOOked wrong",
    ],
)
def test_ocr_words_stay_clean(redactor, text):
    fs = redactor.analyze(text)
    assert fs == [], [(f.sde_id, f.matched_text) for f in fs]


@pytest.mark.parametrize(
    ("text", "sde_id"),
    [
        ("card no 4111111111111112 was declined", "SDE_03"),
        ("routing 021000022 failed validation, ok", "SDE_02"),
    ],
)
def test_a_lookalike_neighbour_does_not_hide_a_failed_instrument(redactor, text, sde_id):
    """These two moved out of the list above when the shape arms landed.

    The property the list defends is that a neighbouring word cannot donate a
    character to a number. That is still asserted -- the span must be exactly
    the instrument, with `no` and `ok` left in the clear -- but the finding
    itself is now correct, because a card number one Luhn digit off is still
    the member's card number.
    """
    found = [(f.sde_id, f.matched_text) for f in redactor.analyze(text)]
    value = text.split()[2] if sde_id == "SDE_03" else text.split()[1]
    assert found == [(sde_id, value)], found


# ---------------- pathological inputs: no blowups ----------------

@pytest.mark.slow
def test_ocr_separator_run_no_backtracking(redactor):
    # bounded SEP_RUN between digit classes must not blow up on separator spam
    text = "ssn " + "1!" * 500_000
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0


@pytest.mark.slow
def test_ocr_letters_and_separators_mixed(redactor):
    text = "card " + "B!.." * 250_000
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0


@pytest.mark.slow
def test_million_digits_no_backtracking_blowup(redactor):
    text = "9" * 1_000_000
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0


@pytest.mark.slow
def test_alternating_digits_spaces(redactor):
    text = "1 " * 500_000
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0


@pytest.mark.slow
def test_many_dashes(redactor):
    text = "12-" * 300_000
    t0 = time.perf_counter()
    redactor.analyze(text)
    assert time.perf_counter() - t0 < 10.0


def test_null_bytes_and_controls(redactor):
    text = "ssn\x00 123-45-6789\x07 end"
    out = redactor.redact(text).redacted_text
    assert "123-45-6789" not in out


def test_single_char_and_whitespace_only(redactor):
    assert redactor.redact("x").redacted_text == "x"
    assert redactor.redact(" \n\t ").redacted_text == " \n\t "


def test_very_long_single_token(redactor):
    text = "a" * 200_000 + " ssn 123-45-6789"
    out = redactor.redact(text).redacted_text
    assert "<SSN>" in out


# ---------------- resolution must never unmask ----------------

@pytest.mark.parametrize(
    "text,must_not_survive",
    [
        # A P2 address overlapping a P1 SSN by a few characters. Pre-0.2 the
        # whole address finding was dropped and 41 characters went out clear.
        ("Verified SSN 123-45-6789 and mailing 1600 Market Street Suite 300",
         "1600 Market Street"),
        # A bare 3-digit run inside a GUID, near the words "security code".
        (("Auth declined. CVV 419 mismatch, trace id "
          "550e8400-e29b-41d4-a716-446655440000 for review."), "446655440000"),
        # A bare 3-digit run inside a phone number, near "security code".
        ("security code 419, call back 602-555-0143", "555-0143"),
        # Two identifiers whose patterns can anchor on each other's digits.
        ("card 4111111111111111 shipped to 742 Evergreen Terrace", "Evergreen"),
        ("routing 021000021 for 1600 Pennsylvania Ave NW", "Pennsylvania"),
    ],
)
def test_adjacent_entities_do_not_unmask_each_other(redactor, text, must_not_survive):
    out = redactor.redact(text).redacted_text
    assert must_not_survive not in out, out


def test_every_dropped_finding_is_still_covered(redactor):
    """The resolution contract, asserted end-to-end over a dense document."""
    from amex_pii_redactor.resolution import spans_fully_covered

    text = (
        "SSN 123-45-6789 at 1600 Market Street Suite 300, cvv 419, "
        "trace 550e8400-e29b-41d4-a716-446655440000, card 4111111111111111, "
        "routing 021000021, phone 602-555-0143, email a@b.io, ip 10.1.2.3"
    )
    raw = redactor.detect(text)
    resolved = redactor.analyze(text)
    assert spans_fully_covered(raw, resolved)
    for a, b in itertools.pairwise(resolved):
        assert a.end <= b.start


# ---------------- redaction output integrity ----------------

def test_unredacted_text_is_byte_identical(redactor):
    text = "prefix — ssn 123-45-6789 — suffix with émojis 🎉 and ünïcode"
    res = redactor.redact(text)
    f = res.findings[0]
    expected = text[:f.start] + "<SSN>" + text[f.end:]
    assert res.redacted_text == expected


def test_findings_never_overlap(redactor):
    text = (
        "ssn 123456789 routing 021000021 card 4111111111111111 "
        "phone 5558675309 acct 123456789012"
    )
    fs = redactor.analyze(text)
    for a, b in itertools.pairwise(fs):
        assert a.end <= b.start
