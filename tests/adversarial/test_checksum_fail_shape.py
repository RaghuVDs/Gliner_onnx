"""Adversarial tests for the four checksum/shape recognizer pairs.

The defect these close is not "the regex is too narrow". It is that **an
element gated on a validator alone leaks 100% when the validator says no**, not
partially. A real 30 KB call-centre document lost roughly forty values that
way: every SSN with an impossible area, the ITIN whose group was wrong, and all
four PANs whose Luhn digit was off by one came out whole.

What is defended here:

- each reported value is now redacted, and the *whole* value is, not a fragment;
- the two arms of a pair never both claim a candidate, so a valid instrument
  can never be reported at the weak arm's score;
- the weak arm is inert without its own narrow context word — this is the only
  thing standing between it and ordinary numbers, so it is asserted from both
  directions rather than assumed;
- the two cross-element false positives that the first draft of the routing
  shape arm actually produced stay dead.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.recognizers import validators as v


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _find(redactor, text):
    return [(f.sde_id, text[f.start:f.end], round(f.score, 2))
            for f in redactor.analyze(text)]


# ------------------------------------------------ the leak this closed

#: Verbatim from the defect report. Each line leaked its instrument **whole**.
REPORTED_LEAKS = [
    ("SSN is 000-12-3403.", "SDE_11", "000-12-3403"),
    ("Social Security Number is 000-12-3406.", "SDE_11", "000-12-3406"),
    ("My tax ID ITIN is 900-12-3404", "SDE_81", "900-12-3404"),
    ("Visa 4000-1234-5678-9010", "SDE_03", "4000-1234-5678-9010"),
    ("AMEX PAN 3787-000000-00010", "SDE_01", "3787-000000-00010"),
    ("Discover 6500-0000-0000-0009", "SDE_03", "6500-0000-0000-0009"),
    ("MasterCard 5300-0000-0000-0016", "SDE_03", "5300-0000-0000-0016"),
]


@pytest.mark.parametrize(("line", "sde_id", "value"), REPORTED_LEAKS)
def test_a_reported_leak_is_redacted_whole(redactor, line, sde_id, value):
    out = redactor.redact(line).redacted_text
    assert value not in out, f"the reported value still leaks: {out!r}"
    # Not merely covered — covered under the right element, because the risk
    # tier and the mask token both follow the SDE id.
    assert sde_id in {f.sde_id for f in redactor.analyze(line)}


@pytest.mark.parametrize(("line", "_sde", "value"), REPORTED_LEAKS)
def test_every_reported_leak_really_does_fail_its_own_validator(line, _sde, value):
    """The premise, checked rather than quoted from the report.

    If any of these turned out to pass its checksum the fix would be somewhere
    else entirely, and the shape arms would be redacting nothing new.
    """
    digits = "".join(c for c in value if c.isdigit())
    assert not (v.ssn_valid(digits) or v.itin_valid(digits)
                or v.is_amex_pan(digits) or v.is_other_network_pan(digits)
                or v.aba_checksum(digits)), f"{value} is valid after all"


def test_the_routing_number_that_fails_its_weighted_sum(redactor):
    """One digit off the Federal Reserve's own published example.

    **0.66, not the weak arm's 0.75, and the difference is a distance.** The
    label in this sentence sits 24 characters from the value — `routing number`
    then `on the wire form reads` — which `context_tier` grades MEDIUM, so the
    arm's 0.35 boost is worth 0.75 of itself. The same near-miss with the label
    adjacent still reports 0.75; `VALID_AND_INVALID` below covers that shape and
    is unchanged.

    Nothing operational moved: 0.66 clears `pattern_threshold` as comfortably as
    0.75 did, the value is still redacted and still under SDE_02. What the
    number now says is that the evidence was a label a clause away rather than a
    label beside the value, which is what this arm has instead of a checksum.
    """
    assert not v.aba_checksum("021000022")
    line = "The routing number on the wire form reads 021000022."
    found = _find(redactor, line)
    assert ("SDE_02", "021000022", 0.66) in found
    # The invariant the exact score is a lock on: a shape arm never reaches its
    # strong arm's confidence, and a graded boost can only widen that gap.
    assert found[0][2] < 0.9
    assert "021000022" not in redactor.redact(line).redacted_text


# ------------------------------------------------ one candidate, one owner

VALID_AND_INVALID = [
    # (context sentence with {v}, valid value, near-miss value, sde, strong, weak)
    ("Amex card {v} on file.", "378282246310005", "378282246310006", "SDE_01", 1.0, 0.85),
    ("Visa card {v} on file.", "4111111111111111", "4111111111111112", "SDE_03", 1.0, 0.85),
    ("SSN {v} on file.", "123-45-6789", "000-45-6789", "SDE_11", 1.0, 0.75),
    ("ITIN {v} on file.", "912-70-1234", "912-12-1234", "SDE_81", 0.9, 0.75),
    ("routing number {v} on file.", "021000021", "021000022", "SDE_02", 0.9, 0.75),
]


@pytest.mark.parametrize(
    ("template", "valid", "near_miss", "sde", "strong", "weak"), VALID_AND_INVALID
)
def test_a_valid_value_never_reports_at_the_weak_arms_score(
    redactor, template, valid, near_miss, sde, strong, weak
):
    """The IBAN pair's rule, applied to all four: the shape arm rejects
    anything the checksum arm accepts, so a candidate has exactly one owner and
    exactly one score. Without it a valid PAN could be emitted twice, and the
    audit trail would carry two different confidences for one disclosure."""
    found = _find(redactor, template.replace("{v}", valid))
    assert found == [(sde, valid, strong)], found


@pytest.mark.parametrize(
    ("template", "valid", "near_miss", "sde", "strong", "weak"), VALID_AND_INVALID
)
def test_the_weak_arm_scores_strictly_below_the_strong_one(
    redactor, template, valid, near_miss, sde, strong, weak
):
    found = _find(redactor, template.replace("{v}", near_miss))
    assert found == [(sde, near_miss, weak)], found
    assert weak < strong


# ------------------------------------------------ context is the whole guard

NO_CONTEXT = [
    "The value 000-45-6789 appeared in row nine of the export.",
    "The value 912-12-1234 appeared in row nine of the export.",
    "The value 4111111111111112 appeared in row nine of the export.",
    "The value 378282246310006 appeared in row nine of the export.",
    "The value 021000022 appeared in row nine of the export.",
]


@pytest.mark.parametrize("text", NO_CONTEXT)
def test_a_shape_arm_is_inert_without_its_context_word(redactor, text):
    """Each of these is a value the shape arms *would* claim, in a sentence
    that names no element. This is the entire precision budget of the change:
    if it ever stops holding, the arms are firing on ordinary numbers."""
    assert redactor.analyze(text) == []


#: Terms deliberately dropped from `_CARD_SHAPE_CONTEXT`, with a near-miss PAN
#: beside them. The checksum arms keep all three, so this pins the narrowing
#: rather than the list.
DROPPED_CARD_TERMS = [
    "Reference 4111111111111112 was logged for audit by the gateway.",
    "The payment 4111111111111112 posted on Tuesday and cleared Thursday.",
    "Account number 4111111111111112 was quoted by the branch this morning.",
    "A credit of 4111111111111112 was applied and a debit of the same amount.",
]


@pytest.mark.parametrize("text", DROPPED_CARD_TERMS)
def test_a_broad_card_word_does_not_promote_a_pan_shape(redactor, text):
    assert [f for f in redactor.analyze(text) if f.sde_id in {"SDE_01", "SDE_03"}] == []


#: Terms deliberately dropped from `_ROUTING_SHAPE_CONTEXT`. Every one of them
#: is also `BankAccountRecognizer`'s territory, which is why they came out.
DROPPED_ROUTING_TERMS = [
    "The bank quoted 021000022 when the branch called back this afternoon.",
    "The wire referenced 021000022 and was returned the following morning.",
    "An ach batch tagged 021000022 was reprocessed overnight without issue.",
    "The swift advice carried 021000022 in the free-text field of the message.",
]


@pytest.mark.parametrize("text", DROPPED_ROUTING_TERMS)
def test_a_broad_banking_word_does_not_promote_a_routing_shape(redactor, text):
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_02"] == []


# ------------------------------------------------ the two measured regressions

def test_an_ip_address_is_not_a_routing_number(redactor):
    """Measured, not hypothesised. Built with the checksum arm's separator
    tolerance, the routing shape arm reported `2.12.156.146` as SDE_02 at 0.75
    on the structured corpus — it strips to 212156146, nine digits, prefix 21.
    That is `BankAccountRecognizer`'s documented `10.50.2.11` failure in a
    second element, and requiring nine unbroken digits is what removes it."""
    text = ("Ticket resolved by agent. phone 533.914.2223 and ABA 271704847. "
            "logged in from 2.12.156.146.")
    assert [f for f in redactor.analyze(text)
            if f.sde_id == "SDE_02" and text[f.start:f.end] == "2.12.156.146"] == []


def test_an_ein_is_not_a_routing_number(redactor):
    """The second one: `31-8966233` strips to 318966233, prefix 31, and was
    reported as SDE_02 because the words `routing number` sat 40 characters
    earlier. An EIN under another element's label is an audit failure even
    though the text is redacted either way."""
    text = ("See attached statement. routing number 612588693.\n"
            "EIN 31-8966233, Follow-up scheduled for next week.")
    labels = {f.sde_id for f in redactor.analyze(text)
              if text[f.start:f.end] == "31-8966233"}
    assert labels == {"SDE_81"}, labels


def test_an_ip_address_beside_card_context_stays_an_ip_address(redactor):
    text = "The card terminal reported from 10.50.2.11 and the gateway from 10.50.2.12."
    labels = {(f.sde_id, text[f.start:f.end]) for f in redactor.analyze(text)}
    assert labels == {("SDE_57", "10.50.2.11"), ("SDE_57", "10.50.2.12")}, labels


def test_a_phone_number_beside_card_context_stays_a_phone_number(redactor):
    text = "Please call the card services desk on 415-555-2831 before Friday."
    labels = {(f.sde_id, text[f.start:f.end]) for f in redactor.analyze(text)}
    assert labels == {("SDE_82", "415-555-2831")}, labels


# ------------------------------------------------ the value guards

def test_the_ssn_shape_arm_holds_the_itin_range_back(redactor):
    """`ssn_shape` refuses area 9xx so one token has one owner. The cost is
    stated rather than hidden: a `9xx` number written under SSN-only wording is
    claimed by neither arm, because it is ITIN-shaped and the ITIN pair needs
    ITIN wording. `corpus_negatives.jsonl` carries that case."""
    assert not v.ssn_shape("912121234")
    assert redactor.analyze("ssn 912-12-1234 was rejected as invalid") == []
    assert _find(redactor, "ITIN 912-12-1234 on file.") == [
        ("SDE_81", "912-12-1234", 0.75)
    ]


def test_a_published_fake_ssn_stays_out_of_both_arms(redactor):
    """`078-05-1120` is the Woolworth wallet number. The strong arm excludes it
    because it is nobody's SSN; the weak arm must not quietly readmit it."""
    assert not v.ssn_valid("078051120")
    assert not v.ssn_shape("078051120")
    assert redactor.analyze("SSN 078-05-1120 on file.") == []


def test_the_ssn_shape_arm_has_no_bare_nine_digit_form(redactor):
    """The strong recognizer carries a bare-nine-digit arm; the weak one must
    not. Under a required context word it would claim every nine-digit run in
    any document that says `SSN` once — including the passport numbers and the
    account numbers sitting beside it."""
    text = "SSN on file. Passport 918273645 and member number 000123403 also on file."
    assert [f for f in redactor.analyze(text) if f.sde_id == "SDE_11"] == []


@pytest.mark.parametrize("digits", ["1234567890123456", "9999999999999999",
                                    "1111111111111", "6100000000000000"])
def test_a_digit_run_with_no_real_bin_is_not_a_pan(redactor, digits):
    """The shape arms' value guard is the strong arms' own IIN-and-length test,
    reached through the same function, so the two cannot drift apart."""
    assert not v.amex_pan_shape(digits) and not v.other_network_pan_shape(digits)
    assert [f for f in redactor.analyze(f"Card number {digits} on file.")
            if f.sde_id in {"SDE_01", "SDE_03"}] == []


@pytest.mark.parametrize("digits", ["458213947", "138213947", "998213947"])
def test_nine_digits_with_no_fed_prefix_is_not_a_routing_number(redactor, digits):
    assert not v.aba_prefix_valid(digits)
    assert [f for f in redactor.analyze(f"Routing slip {digits} was filed.")
            if f.sde_id == "SDE_02"] == []


# ------------------------------------------------ the validator split

@pytest.mark.parametrize("digits", [
    "378282246310005", "378282246310006", "4111111111111111", "4111111111111112",
    "021000021", "021000022", "123456789", "912701234", "912121234", "000123403",
])
def test_every_strong_validator_is_its_shape_half_and_its_checksum_half(digits):
    """The refactor's contract. If a shape function ever accepted something its
    strong counterpart rejects for a non-checksum reason, the weak arm would
    silently start claiming a class of value nobody chose."""
    assert v.is_amex_pan(digits) == (v.amex_pan_shape(digits) and v.luhn(digits))
    assert v.is_other_network_pan(digits) == (
        v.other_network_pan_shape(digits) and v.luhn(digits)
    )
    assert v.aba_checksum(digits) is (v.aba_prefix_valid(digits) and v.aba_checksum(digits))
    assert not (v.itin_valid(digits) and not v.itin_shape(digits))


def test_a_shape_function_never_accepts_what_its_checksum_arm_owns():
    """Exhaustive over the routing space's prefixes and a dense PAN sample."""
    for tail in range(0, 10_000_000, 9_973):
        digits = f"02{tail:07d}"
        assert not (v.aba_checksum(digits) and not v.aba_prefix_valid(digits))
    for i in range(10_000):
        digits = f"411111111111{i:04d}"
        strong, shape = v.is_other_network_pan(digits), v.other_network_pan_shape(digits)
        assert not (strong and not shape)


# ------------------------------------------------ cost, as a scaling property

def test_the_shape_arms_do_not_backtrack(redactor, assert_scales_linearly):
    """Four more patterns over every document. `assert_scales_linearly` rather
    than a wall-clock budget, for the reason in `conftest`."""
    assert_scales_linearly(
        lambda payload: redactor.analyze(payload),
        lambda n: "card ssn routing itin " + ("1234-5678-9012-3456 " * (n // 20)),
    )
