"""Adversarial tests for the IBAN pair (SDE_02).

The thing being defended is not "does the regex match". It is:

- the whole token comes out, not the digit tail `BankAccountRecognizer`
  already claimed — asserted **after** overlap resolution, end to end;
- the checksum arm's wide net (grouping spaces) cannot inflate a candidate and
  thereby delete the valid IBAN inside it, which is how edge tolerance failed
  the first time it was tried;
- the context-gated shape arm behaves like every other weak shape here, i.e.
  it does not redact ordinary upper-case text sitting near the word `account`.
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


# ---------------- the leak this closed ----------------

#: Verbatim from the reference call transcript. Every IBAN in it is a `US..`
#: value and the United States issues none, so all five fail MOD-97 and all
#: five are the shape arm's job.
TRANSCRIPT_LINES = [
    ("the direct bank account number is 987201938210, and the international "
     "IBAN number on my checkbook is US33CHEM00000012345678."),
    ("Your Barclays bank account ending in 5432 with IBAN "
     "US89BARC20000098765432 is verified."),
    "if you need bank ACH, my Bank of America IBAN is US55BOFA30000023456789.",
    ("my JCB credit card ending in 0000 with CVV 219 and PNC IBAN "
     "US77PNCB40000087654321 are updated."),
    "Bank IBAN is US66FITB90000087654329.",
]

TRANSCRIPT_IBANS = [
    "US33CHEM00000012345678", "US89BARC20000098765432", "US55BOFA30000023456789",
    "US77PNCB40000087654321", "US66FITB90000087654329",
]


@pytest.mark.parametrize(
    ("line", "iban"), list(zip(TRANSCRIPT_LINES, TRANSCRIPT_IBANS, strict=True))
)
def test_no_part_of_a_transcript_iban_survives(redactor, line, iban):
    """Before this recognizer only the digit tail went; `US33CHEM` survived."""
    out = redactor.redact(line).redacted_text
    assert iban not in out
    assert iban[:8] not in out, f"the country code and bank prefix leaked: {out}"


@pytest.mark.parametrize("iban", TRANSCRIPT_IBANS)
def test_the_whole_token_is_one_finding_after_resolution(redactor, iban):
    """The end-to-end assertion, not the pattern in isolation.

    `BankAccountRecognizer` matches the digit tail and is the same SDE, hence
    the same P1 risk, so nothing about the risk hierarchy decides this — the
    span-length tie-break does. If that ever changes, this fails loudly rather
    than quietly reverting to a partial redaction.
    """
    text = f"Bank IBAN is {iban} for the wire."
    result = redactor.redact(text)
    covering = [f for f in result.findings if f.start <= text.index(iban)
                and f.end >= text.index(iban) + len(iban)]
    assert len(covering) == 1, [(f.sde_id, text[f.start:f.end]) for f in result.findings]
    assert covering[0].sde_id == "SDE_02"
    assert text[covering[0].start:covering[0].end] == iban


def test_a_valid_iban_needs_no_context_at_all(redactor):
    """The checksum is the gate, so a bare IBAN in prose is still redacted."""
    text = "Funds landed at NL91ABNA0417164300 overnight."
    assert "NL91ABNA0417164300" not in redactor.redact(text).redacted_text


# ---------------- offsets ----------------

@pytest.mark.parametrize(
    "text",
    [
        "iban GB82WEST12345698765432 ok",
        "iban GB82 WEST 1234 5698 7654 32 ok",
        "\ufeffiban\u200b US33CHEM00000012345678 ok",   # zero-width chars
        "iban ＧＢ８２WEST12345698765432 ok",  # fullwidth GB82
    ],
)
def test_offsets_index_the_original_text(redactor, text):
    """Detection runs on the normalized view; findings must map back exactly."""
    for f in redactor.redact(text).findings:
        assert text[f.start:f.end] == f.matched_text


def test_a_normalized_iban_is_still_found(redactor):
    """NFKC folds fullwidth letters, so an evaded IBAN still reaches MOD-97."""
    text = "iban ＧＢ８２WEST12345698765432 ok"
    assert "WEST12345698765432" not in redactor.redact(text).redacted_text


# ---------------- near-misses that must NOT match ----------------

@pytest.mark.parametrize(
    "text",
    [
        # Upper-case prose beside the shape arm's own context words. These are
        # exactly the shape of failure that `merchant` and `unusually` were.
        "ACCOUNT NUMBER VERIFICATION COMPLETED SUCCESSFULLY BY THE TEAM",
        "The account number thread mentions ATTACHMENTS123456789 only.",
        "iban guidance: see INTERNATIONALPAYMENTS2026 for the schedule",
        "Bank account onboarding doc TREASURYOPERATIONS2026 was updated.",
        # A country code that is not one.
        "iban ZZ99NOTACOUNTRY1234567 was rejected upstream",
        # Right shape, no context word anywhere, bad checksum.
        "product code GB82TEST12345698765432 shipped",
        # Lower case is not an IBAN; a 22-char lower-case run is just a word.
        "iban gb82west12345698765432 typed in lower case",
        # Too short and too long for the format itself.
        "iban GB82WEST123 short",
        "iban GB82WEST123456987654321234567890123456 long",
    ],
)
def test_near_misses_are_not_ibans(redactor, text):
    findings = redactor.redact(text).findings
    assert not [f for f in findings if len(text[f.start:f.end]) >= 15], [
        (f.sde_id, text[f.start:f.end]) for f in findings
    ]


def test_the_negatives_corpus_words_stay_clean(redactor):
    """`iban` is a rare word, but `wire`, `swift` and `account number` are not."""
    text = (
        "Please wire the SWIFT instructions to the account number owner and "
        "confirm the INTERNATIONAL TRANSFER SCHEDULE before Friday."
    )
    assert redactor.redact(text).redacted_text == text


# ---------------- the wide net must not delete what it cannot prove ----------

def test_a_grouped_candidate_cannot_swallow_the_valid_iban_inside_it(redactor):
    """The failure that killed the first attempt at OCR edge tolerance.

    `finditer` resumes *past* a match its validator rejected, so an inflated
    candidate does not merely fail — it deletes the real value inside it. The
    compact pattern runs first and independently, which is what makes the
    grouped one provably additive.
    """
    text = "iban GB82WEST12345698765432 0000 1111 2222 trailing groups"
    assert "GB82WEST12345698765432" not in redactor.redact(text).redacted_text


def test_two_ibans_on_one_line_are_both_found(redactor):
    text = "iban DE89370400440532013000 and iban NL91ABNA0417164300 both live"
    out = redactor.redact(text).redacted_text
    assert "DE89370400440532013000" not in out
    assert "NL91ABNA0417164300" not in out


def test_an_iban_adjacent_to_a_routing_number_keeps_both(redactor):
    text = "routing 021000021 and iban GB82WEST12345698765432 on the wire"
    out = redactor.redact(text).redacted_text
    assert "021000021" not in out
    assert "GB82WEST12345698765432" not in out


# ---------------- ReDoS ceilings ----------------

@pytest.mark.parametrize(
    "text",
    [
        "iban " + "A" * 200_000,                    # one enormous letter run
        "iban " + "GB82" + "ABCD" * 50_000,         # a head then endless body
        "iban " + "GB82" + " ABCD" * 40_000,        # endless four-char groups
        "iban " + "GB82 WEST 1234 5698 7654 3" * 8_000,  # near-misses, repeated
        "iban " + "A1" * 100_000,                   # alternating alnum
    ],
)
def test_no_backtracking_blowup(redactor, text):
    t0 = time.perf_counter()
    redactor.redact(text)
    assert time.perf_counter() - t0 < 10.0
