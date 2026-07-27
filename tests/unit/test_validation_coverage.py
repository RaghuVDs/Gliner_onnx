"""Every detectable element must say, out loud, what validates it.

Seventeen of the shipped recognizers have no ``validate()`` override, and that
number on its own says nothing: `1984-13-45`, `1780-01-01`, `A-1` and `A12` are
all rejected today with no validator involved, because the constraint lives in
the pattern instead. Both placements are legitimate. What is not legitimate is a
recognizer where nobody decided — where the answer to "what stops this matching
anything?" is that nobody looked.

So the declaration below is the gate, not the validator count. A new recognizer
cannot reach ``build_recognizers`` without an entry here saying which of four
things it is, and the test cross-checks the claim against the code: a class
declared :data:`VALIDATOR` must really override ``validate()``, and a class
declared otherwise must really not.

The genuinely unvalidatable ones are recorded as a stated fact rather than an
omission. A person's name carries no checksum; neither does a maiden name, a
password, a security answer, or a street address. There is no rule over
characters that separates `Sarah Jenkins` from `Chase Bank`, which is what the
model is for, and inventing a shape rule for them is how a redactor starts
deleting ordinary English.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor.catalog import detectable_sdes
from amex_pii_redactor.config import RedactorConfig
from amex_pii_redactor.recognizers import PatternRecognizer, build_recognizers

#: The class really overrides ``validate()``.
VALIDATOR = "validator"
#: The constraint is in the regex. The note must name it, not gesture at it.
PATTERN = "pattern"
#: The value has no checkable structure at all. The note must say why.
UNVALIDATABLE = "unvalidatable"
#: No pattern recognizer exists; the element is found by the model and gated by
#: a score threshold. Used in :data:`SDE_VALIDATION` only.
MODEL = "model"

_EMAIL_NOTE = (
    "RFC-lite local@domain grammar with a dotted domain. Deliberately no TLD "
    "list: a list goes stale, and for a redactor over-rejecting an address is "
    "worse than passing an odd one"
)
_PASSPORT_NOTE = (
    "9 digits or letter+8, and a context word is mandatory. A US passport "
    "number carries no check digit, so there is nothing further to check"
)
_GREEN_CARD_NOTE = (
    "3 letters + 10 digits, or A + 8-9 digits, and a context word is "
    "mandatory. USCIS numbers carry no check digit"
)
_DL_NOTE = (
    "per-state alphanumeric shapes, and a context word is mandatory. There is "
    "no national format and no checksum to appeal to"
)
_SSN_PARTIAL_NOTE = (
    "four digits behind an explicit 'ending in'. A partial has no allocation "
    "rules -- the disclosure wording is the whole evidence"
)
_AMEX_PARTIAL_NOTE = (
    "an 'amex' / 'american express' / 'card' literal + 'ending in' + 4-5 "
    "digits. Luhn needs the whole PAN, and by construction only the tail was "
    "disclosed"
)
_CVV_NOTE = (
    "a CVV is 3-4 digits with no checksum and no structure: every 3-4 digit "
    "string is a valid one. The only cross-field rule available -- matching "
    "the length against the brand of a PAN beside it -- was measured and "
    "rejected; see docs/recognizers.md and test_cvv_brand_crossfield.py"
)
_PASSWORD_NOTE = (
    "a secret has no structure by design. The pattern refuses a bare lowercase "
    "word and requires a bridged value to be quoted, which is evidence about "
    "the sentence, not about the value"
)
_SECURITY_QA_NOTE = (
    "a challenge answer is free text -- a street, a pet, a school. The prompt "
    "wording is the evidence"
)
_NAME_NOTE = (
    "a person name carries no checksum. Capital-then-lowercase is satisfied by "
    "`Salesforce` and `Chase Bank` exactly as by `Sarah Jenkins`; the explicit "
    "name label is the evidence"
)
_ADDRESS_NOTE = (
    "an address is only checkable against a postal database, which is not a "
    "dependency this library has. The street-suffix grammar is the shape"
)

#: recognizer class name -> (kind, what actually constrains a candidate).
RECOGNIZER_VALIDATION: dict[str, tuple[str, str]] = {
    # ---- checksum / structural validators -------------------------------
    "AmexPanRecognizer": (VALIDATOR, "15 digits, IIN 34/37, Luhn"),
    "OtherPanRecognizer": (VALIDATOR, "Visa/MC/Discover/JCB BIN + length, Luhn"),
    "AmexPanShapeRecognizer": (VALIDATOR, "amex_pan_shape and Luhn must fail"),
    "OtherPanShapeRecognizer": (VALIDATOR, "other_network_pan_shape and Luhn must fail"),
    "TrackDataRecognizer": (VALIDATOR, "Luhn over the PAN captured inside the track"),
    "CardExpirationRecognizer": (VALIDATOR, "month 1-12, year inside 2000-2099"),
    "DateOfBirthRecognizer": (VALIDATOR, "real calendar day, not future, inside a lifespan"),
    "IbanRecognizer": (VALIDATOR, "registry country, registry length, ISO 7064 MOD-97-10"),
    "IbanShapeRecognizer": (VALIDATOR, "ISO 3166-1 country and MOD-97 must fail"),
    "Ipv4Recognizer": (VALIDATOR, "four octets 0-255, no leading-zero shorthand"),
    "Ipv6Recognizer": (VALIDATOR, "ipaddress.IPv6Address parses it"),
    "MacAddressRecognizer": (VALIDATOR, "12 hex digits, not all-zero and not broadcast"),
    "GeoCoordinatesRecognizer": (VALIDATOR, "latitude +-90 and longitude +-180"),
    "SsnRecognizer": (VALIDATOR, "SSA allocation rules plus the published-fake list"),
    "SsnShapeRecognizer": (VALIDATOR, "SSA numbering space, and ssn_valid must fail"),
    "RoutingNumberRecognizer": (VALIDATOR, "Federal Reserve prefix + mod-10 weighted sum"),
    "RoutingNumberShapeRecognizer": (VALIDATOR, "Fed prefix, and the weighted sum must fail"),
    "BankAccountRecognizer": (VALIDATOR, "6-17 digits once separators are stripped"),
    "EinRecognizer": (VALIDATOR, "9 digits with an assigned IRS campus prefix"),
    "ItinRecognizer": (VALIDATOR, "leading 9 plus the IRS group ranges"),
    "ItinShapeRecognizer": (VALIDATOR, "leading 9, and the group ranges must fail"),
    "NanpPhoneRecognizer": (VALIDATOR, "NANP area/exchange rules, N11 areas excluded"),
    "PrefixedDriversLicenseRecognizer": (VALIDATOR, "the state suffix must be a USPS code"),
    "NationalIdRecognizer": (VALIDATOR, "must contain a digit"),
    "ReferenceIdRecognizer": (VALIDATOR, "must contain a digit"),
    "OnlineIdentifierRecognizer": (VALIDATOR, "must contain a digit"),
    "TravelRecordLocatorRecognizer": (VALIDATOR, "must contain a letter and a digit"),
    "InsurancePolicyRecognizer": (VALIDATOR, "must contain a letter and a digit"),

    # ---- constraint lives in the pattern --------------------------------
    "GuidRecognizer": (PATTERN, "RFC-4122 8-4-4-4-12 hex layout; a GUID is its own shape"),
    "EmailRecognizer": (PATTERN, _EMAIL_NOTE),
    "EmployeeIdRecognizer": (PATTERN, "<=2 letters + 5-9 digits, context mandatory"),
    "MembershipRewardRecognizer": (PATTERN, "9-18 digits, and a context word is mandatory"),
    "PartnerAccountRecognizer": (PATTERN, "<=2 letters + 6-12 digits, context mandatory"),
    "PassportRecognizer": (PATTERN, _PASSPORT_NOTE),
    "GreenCardRecognizer": (PATTERN, _GREEN_CARD_NOTE),
    "DriversLicenseRecognizer": (PATTERN, _DL_NOTE),
    "SsnPartialRecognizer": (PATTERN, _SSN_PARTIAL_NOTE),
    "AmexPartialPanRecognizer": (PATTERN, _AMEX_PARTIAL_NOTE),
    "OtherPartialPanRecognizer": (PATTERN, "as AmexPartialPanRecognizer, other networks"),

    # ---- nothing to validate --------------------------------------------
    "CardSecurityCodeRecognizer": (UNVALIDATABLE, _CVV_NOTE),
    "PasswordRecognizer": (UNVALIDATABLE, _PASSWORD_NOTE),
    "SecurityQaRecognizer": (UNVALIDATABLE, _SECURITY_QA_NOTE),
    "NameFieldRecognizer": (UNVALIDATABLE, _NAME_NOTE),
    "MaidenNameRecognizer": (UNVALIDATABLE, "a maiden name is a person name; see above"),
    "StreetAddressRecognizer": (UNVALIDATABLE, _ADDRESS_NOTE),
}

#: The detectable SDEs no pattern recognizer claims. They are found by the
#: model and gated by ``ml_threshold`` / ``per_label_thresholds``; there is no
#: ``re.Match`` for a validator to see.
SDE_VALIDATION: dict[str, tuple[str, str]] = {
    "SDE_13": (MODEL, "biometric information -- prose, scored by the model"),
    "SDE_25": (MODEL, "protected health information -- prose, scored by the model"),
    "SDE_46": (MODEL, "emergency contact information -- prose, scored by the model"),
    "SDE_49": (MODEL, "employer name -- a proper noun, no checkable structure"),
    "SDE_66": (MODEL, "occupation -- a common noun phrase, no checkable structure"),
    "SDE_77": (MODEL, "social media profile -- prose and handles, scored by the model"),
    "SDE_85": (MODEL, "username -- any identifier-ish token, scored by the model"),
}


def _shipped() -> list[PatternRecognizer]:
    """Every recognizer a default configuration builds, every region on."""
    return [r for r in build_recognizers(RedactorConfig())
            if isinstance(r, PatternRecognizer)]


def _overrides_validate(rec: PatternRecognizer) -> bool:
    return type(rec).validate is not PatternRecognizer.validate


def test_every_shipped_recognizer_is_a_pattern_recognizer():
    """Closes the hole in ``_shipped``'s filter.

    The declaration table is written in terms of ``PatternRecognizer.validate``.
    A recognizer that is not one has no validator hook at all, so it would slip
    past every test below by being filtered out rather than by being declared.
    """
    odd = sorted(type(r).__name__ for r in build_recognizers(RedactorConfig())
                 if not isinstance(r, PatternRecognizer))
    assert not odd, (
        f"{odd} are not PatternRecognizers, so nothing here checks them. Widen "
        f"RECOGNIZER_VALIDATION's notion of a validator before shipping."
    )


def test_every_shipped_recognizer_declares_its_validation_status():
    undeclared = sorted(
        {type(r).__name__ for r in _shipped()} - set(RECOGNIZER_VALIDATION)
    )
    assert not undeclared, (
        f"{undeclared} ship with no declared validation status. Add an entry to "
        f"RECOGNIZER_VALIDATION saying whether a validator, the pattern, or "
        f"nothing constrains a candidate -- and why. Silently none is the one "
        f"answer this test exists to refuse."
    )


def test_no_declaration_outlives_its_recognizer():
    stale = sorted(set(RECOGNIZER_VALIDATION) - {type(r).__name__ for r in _shipped()})
    assert not stale, f"{stale} are declared but no longer built"


def test_the_declared_kind_matches_the_code():
    """A claim nobody checks is a comment. This is what makes it a property."""
    wrong = []
    for rec in _shipped():
        name = type(rec).__name__
        kind, _ = RECOGNIZER_VALIDATION[name]
        if (kind == VALIDATOR) is not _overrides_validate(rec):
            wrong.append((name, kind, _overrides_validate(rec)))
    assert not wrong, (
        f"declared kind disagrees with the code (name, declared, "
        f"really_overrides_validate): {wrong}"
    )


@pytest.mark.parametrize("name", sorted(RECOGNIZER_VALIDATION))
def test_every_declaration_carries_a_reason(name):
    kind, note = RECOGNIZER_VALIDATION[name]
    assert kind in (VALIDATOR, PATTERN, UNVALIDATABLE), (name, kind)
    assert len(note) >= 20, f"{name}: '{note}' does not say what constrains a candidate"


def test_every_detectable_element_is_accounted_for():
    """The registry drives this, so a newly detectable SDE cannot slip through."""
    claimed = {r.sde_id for r in _shipped()}
    for sde in detectable_sdes():
        if sde.sde_id in claimed:
            assert sde.sde_id not in SDE_VALIDATION, (
                f"{sde.sde_id} has a pattern recognizer; it is declared per "
                f"recognizer, not in SDE_VALIDATION"
            )
            continue
        assert sde.sde_id in SDE_VALIDATION, (
            f"{sde.sde_id} ({sde.name}) is detectable, has no pattern "
            f"recognizer, and is not declared model-only"
        )
        kind, note = SDE_VALIDATION[sde.sde_id]
        assert kind == MODEL and len(note) >= 20, (sde.sde_id, kind, note)


def test_no_model_declaration_shadows_a_pattern_recognizer():
    claimed = {r.sde_id for r in _shipped()}
    overlap = sorted(set(SDE_VALIDATION) & claimed)
    assert not overlap, f"{overlap} are declared model-only but have recognizers"


def test_the_unvalidatable_set_is_the_expected_one():
    """Pinned, so widening it is a decision somebody makes on purpose.

    Adding a name here is how an element quietly stops being checked. Six
    entries: the five the brief's owners named -- person name, maiden name,
    password, security answer, street address -- plus the CVV, whose only
    candidate rule was measured and rejected rather than never considered.
    """
    unvalidatable = {n for n, (k, _) in RECOGNIZER_VALIDATION.items()
                     if k == UNVALIDATABLE}
    assert unvalidatable == {
        "NameFieldRecognizer",
        "MaidenNameRecognizer",
        "PasswordRecognizer",
        "SecurityQaRecognizer",
        "StreetAddressRecognizer",
        "CardSecurityCodeRecognizer",
    }
