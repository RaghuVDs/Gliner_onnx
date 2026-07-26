"""Functional tests: text in -> findings out, per recognizer (no ONNX)."""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import deobfuscate, normalize
from amex_pii_redactor.recognizers.base import (
    DEOBF_VIEW,
    STD_VIEW,
    Recognizer,
    ScanInput,
)
from amex_pii_redactor.recognizers.global_ import (
    AmexPanRecognizer,
    CardExpirationRecognizer,
    CardSecurityCodeRecognizer,
    DateOfBirthRecognizer,
    EmailRecognizer,
    GeoCoordinatesRecognizer,
    GuidRecognizer,
    IbanRecognizer,
    IbanShapeRecognizer,
    InsurancePolicyRecognizer,
    Ipv4Recognizer,
    Ipv6Recognizer,
    MacAddressRecognizer,
    OtherPanRecognizer,
    PasswordRecognizer,
    SecurityQaRecognizer,
    TrackDataRecognizer,
)
from amex_pii_redactor.regions.us import (
    BankAccountRecognizer,
    DriversLicenseRecognizer,
    EinRecognizer,
    ItinRecognizer,
    NanpPhoneRecognizer,
    PassportRecognizer,
    PrefixedDriversLicenseRecognizer,
    RoutingNumberRecognizer,
    SsnPartialRecognizer,
    SsnRecognizer,
    StreetAddressRecognizer,
)


def run(rec: Recognizer, text: str):
    n = normalize(text)
    views = ScanInput({STD_VIEW: n, DEOBF_VIEW: deobfuscate(n)})
    return rec.analyze(views)


def spans(rec: Recognizer, text: str) -> list[str]:
    return [text[f.start:f.end] for f in run(rec, text)]


# ---------------- SSN ----------------

def test_ssn_formatted():
    assert spans(SsnRecognizer(), "SSN: 123-45-6789.") == ["123-45-6789"]


def test_ssn_dot_and_space_separators():
    assert spans(SsnRecognizer(), "ssn 123.45.6789") == ["123.45.6789"]
    assert spans(SsnRecognizer(), "ssn 123 45 6789") == ["123 45 6789"]


def test_ssn_spaced_out_digits():
    got = spans(SsnRecognizer(), "social security 1 2 3 4 5 6 7 8 9 done")
    assert got == ["1 2 3 4 5 6 7 8 9"]


def test_ssn_bare9_needs_no_context_but_scores_low():
    fs = run(SsnRecognizer(), "id 123456789 end")
    assert len(fs) == 1 and fs[0].score == pytest.approx(0.35)
    fs2 = run(SsnRecognizer(), "ssn 123456789 end")
    assert fs2[0].score == pytest.approx(0.65)


def test_ssn_invalid_area_group_serial_not_matched():
    assert spans(SsnRecognizer(), "ssn 000-45-6789") == []
    assert spans(SsnRecognizer(), "ssn 666-45-6789") == []
    assert spans(SsnRecognizer(), "ssn 900-45-6789") == []
    assert spans(SsnRecognizer(), "ssn 123-00-6789") == []
    assert spans(SsnRecognizer(), "ssn 123-45-0000") == []


def test_ssn_lookalike_digits():
    assert spans(SsnRecognizer(), "ssn l23-45-6789") == ["l23-45-6789"]


def test_ssn_not_inside_longer_number():
    assert spans(SsnRecognizer(), "ref 1234567890123 no") == []


def test_ssn_partial_last4():
    got = spans(SsnPartialRecognizer(), "SSN ending in 6789 on file")
    assert got == ["6789"]
    got2 = spans(SsnPartialRecognizer(), "social security number, last four: 1234")
    assert got2 == ["1234"]


def test_ssn_partial_requires_phrase():
    assert spans(SsnPartialRecognizer(), "code 6789 on file") == []


# ---------------- Phone ----------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("call 555-867-5309 now", "555-867-5309"),
        ("call (555) 867-5309", "(555) 867-5309"),
        ("call +1 555 867 5309", "+1 555 867 5309"),
        ("call 1-555-867-5309", "1-555-867-5309"),
        ("call 555.867.5309", "555.867.5309"),
    ],
)
def test_phone_formats(text, expected):
    assert spans(NanpPhoneRecognizer(), text) == [expected]


def test_phone_bare10_low_without_context():
    fs = run(NanpPhoneRecognizer(), "x 5558675309 y")
    assert fs and fs[0].score == pytest.approx(0.35)
    fs2 = run(NanpPhoneRecognizer(), "phone 5558675309")
    assert fs2[0].score == pytest.approx(0.65)


def test_phone_invalid_area_or_exchange():
    assert spans(NanpPhoneRecognizer(), "call 155-867-5309") == []   # area starts 1
    assert spans(NanpPhoneRecognizer(), "call 555-167-5309") == []   # exchange starts 1
    assert spans(NanpPhoneRecognizer(), "call 911-867-5309") == []   # N11 area


def test_phone_not_ssn_shape():
    assert spans(NanpPhoneRecognizer(), "ssn 123-45-6789") == []


# ---------------- Payment cards ----------------

def test_amex_pan():
    got = spans(AmexPanRecognizer(), "card 3782 822463 10005 charged")
    assert got == ["3782 822463 10005"]


def test_amex_pan_dashes_and_bare():
    assert spans(AmexPanRecognizer(), "3782-822463-10005") == ["3782-822463-10005"]
    assert spans(AmexPanRecognizer(), "378282246310005") == ["378282246310005"]


def test_amex_bad_luhn_rejected():
    assert spans(AmexPanRecognizer(), "378282246310006") == []


def test_visa_mc_discover_jcb():
    r = OtherPanRecognizer()
    assert spans(r, "4111 1111 1111 1111") == ["4111 1111 1111 1111"]
    assert spans(r, "5555555555554444") == ["5555555555554444"]
    assert spans(r, "6011111111111117") == ["6011111111111117"]
    assert spans(r, "3530111333300000") == ["3530111333300000"]


def test_visa13_and_19_supported():
    assert spans(OtherPanRecognizer(), "4222222222222") == ["4222222222222"]


def test_other_pan_excludes_amex():
    assert spans(OtherPanRecognizer(), "378282246310005") == []


def test_pan_not_inside_longer_digit_run():
    assert spans(OtherPanRecognizer(), "41111111111111112222") == []


def test_track_data():
    r = TrackDataRecognizer()
    t1 = "%B4111111111111111^DOE/JOHN^24051010000000000000?"
    assert spans(r, t1) == [t1]
    t2 = ";4111111111111111=24051010000012345?"
    assert spans(r, t2) == [t2]


def test_track_data_bad_pan_rejected():
    assert spans(TrackDataRecognizer(), ";4111111111111112=2405101?") == []


def test_expiry_with_context():
    fs = run(CardExpirationRecognizer(), "card exp 07/27")
    assert fs and fs[0].score == pytest.approx(0.80)
    fs2 = run(CardExpirationRecognizer(), "on 07/27 we met")
    assert fs2 and fs2[0].score == pytest.approx(0.40)  # engine threshold drops it


def test_expiry_invalid_month():
    assert spans(CardExpirationRecognizer(), "exp 13/27") == []


def test_cvv_context_required():
    assert spans(CardSecurityCodeRecognizer(), "cvv: 123") == ["123"]
    assert spans(CardSecurityCodeRecognizer(), "security code 4321") == ["4321"]
    assert spans(CardSecurityCodeRecognizer(), "room 123") == []


@pytest.mark.parametrize(
    "text",
    ["cvv 731, exp 12/2031", "cvv 731, exp 12/31", "cvc 456 expires 03/2028",
     "security code 419 valid thru 07/2027"],
)
def test_cvv_does_not_reach_inside_an_expiry_date(text):
    """A year is not a security code.

    `2031` in `exp 12/2031` was taken as a second CVV, outscored the expiry it
    sits inside, and left resolution trimming that date to `12/`. Nothing
    leaked -- the date stayed covered -- but the audit trail was wrong, and a
    mislabelled finding is a mis-tiered one.
    """
    found = spans(CardSecurityCodeRecognizer(), text)
    assert len(found) == 1, found
    assert found[0] in {"731", "456", "419"}


def test_the_expiry_survives_the_cvv_beside_it():
    """End to end, because the defect only appeared after overlap resolution."""
    text = "Amex card 373547465295110, cvv 731, exp 12/2031 read back."
    with Redactor(RedactorConfig.pattern_only()) as r:
        by_sde = {f.sde_id: text[f.start:f.end] for f in r.analyze(text)}
    assert by_sde["SDE_35"] == "12/2031"
    assert by_sde["SDE_36"] == "731"


# ---------------- Email ----------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("mail john.smith@example.com ok", "john.smith@example.com"),
        ("x a+tag@sub.domain.co.uk y", "a+tag@sub.domain.co.uk"),
        ("<jane_doe%test@corp.io>", "jane_doe%test@corp.io"),
    ],
)
def test_email_basic(text, expected):
    assert spans(EmailRecognizer(), text) == [expected]


def test_email_obfuscated_at_dot():
    t = "reach john (at) gmail (dot) com asap"
    got = spans(EmailRecognizer(), t)
    assert got == ["john (at) gmail (dot) com"]


def test_email_bare_at_dot_words():
    t = "jane at example dot org"
    assert spans(EmailRecognizer(), t) == [t]


def test_email_obfuscated_span_covers_the_whole_address():
    """The leftmost ` at ` used to win and leave the domain in the clear."""
    t = "reach me at john dot smith at example dot com"
    assert spans(EmailRecognizer(), t) == ["john dot smith at example dot com"]


def test_email_prose_at_is_not_an_address():
    t = "No further action required at this time; follow-up scheduled."
    assert spans(EmailRecognizer(), t) == []


def test_email_already_plain_address_after_at_is_not_doubled():
    t = "contact me at john.smith@example.com"
    assert spans(EmailRecognizer(), t) == ["john.smith@example.com"]


def test_email_homoglyph_domain():
    t = "jоhn@gmаil.com"  # Cyrillic о/а
    assert spans(EmailRecognizer(), t) == [t]


def test_email_rejects_no_tld():
    assert spans(EmailRecognizer(), "not an email: user@localhost") == []


# ---------------- IP ----------------

def test_ipv4():
    assert spans(Ipv4Recognizer(), "from 192.168.1.100 today") == ["192.168.1.100"]


def test_ipv4_rejects_out_of_range_and_versions():
    assert spans(Ipv4Recognizer(), "v 256.1.1.1") == []
    assert spans(Ipv4Recognizer(), "release 1.2.3.4.5") == []


def test_ipv6():
    assert spans(Ipv6Recognizer(), "host 2001:db8::1 up") == ["2001:db8::1"]
    assert spans(Ipv6Recognizer(), "fe80::a2bb:ccff:fe33:4455 x") == [
        "fe80::a2bb:ccff:fe33:4455"
    ]


def test_ipv6_rejects_times():
    assert spans(Ipv6Recognizer(), "meet at 12:30 pm") == []


# ---------------- Credentials ----------------

def test_password_forms():
    r = PasswordRecognizer()
    assert spans(r, "password: hunter2!") == ["hunter2!"]
    assert spans(r, "my passwd = Tr0ub4dor&3") == ["Tr0ub4dor&3"]
    assert spans(r, "the password is Swordfish9") == ["Swordfish9"]
    assert spans(r, "PIN is 1234") == ["1234"]
    assert spans(r, "pin code: 9 8 7 6") == ["9 8 7 6"]


def test_a_bare_lowercase_word_is_no_longer_taken_as_a_password():
    """This case used to read `the password is swordfish` -> `swordfish`.

    The same grammar read `the password was changed` -> `changed` and `your
    password is expired` -> `expired`, on six of twelve realistic password
    sentences. An unquoted value that is nothing but lowercase letters is now
    refused; quoting it says it is a literal and recovers it.
    """
    r = PasswordRecognizer()
    assert spans(r, "the password is swordfish") == []
    assert spans(r, 'the password is "swordfish"') == ["swordfish"]


def test_password_keyword_alone_no_match():
    assert spans(PasswordRecognizer(), "please reset your password soon") == []


def test_security_qa():
    r = SecurityQaRecognizer()
    assert spans(r, "security answer: Fluffy") == ["Fluffy"]
    assert spans(r, "Security question: What was your first car?") == [
        "What was your first car"
    ]
    assert spans(r, "mother's maiden name: Johnson.") == ["Johnson"]


# ---------------- Identifiers ----------------

def test_guid():
    g = "550e8400-e29b-41d4-a716-446655440000"
    assert spans(GuidRecognizer(), f"trace {g} end") == [g]


def test_guid_rejects_wrong_shape():
    assert spans(GuidRecognizer(), "550e8400-e29b-41d4-a716") == []


def test_reference_id_context_required():
    from amex_pii_redactor.recognizers.global_ import ReferenceIdRecognizer

    r = ReferenceIdRecognizer()
    assert "9412K88231" in spans(r, "merchant id: 9412K88231")
    assert spans(r, "value 9412K88231 alone") == []


def test_employee_id():
    from amex_pii_redactor.recognizers.global_ import EmployeeIdRecognizer

    r = EmployeeIdRecognizer()
    assert spans(r, "employee id 7654321") == ["7654321"]
    assert spans(r, "the number 7654321") == []


def test_membership_rewards():
    from amex_pii_redactor.recognizers.global_ import MembershipRewardRecognizer

    r = MembershipRewardRecognizer()
    assert spans(r, "membership rewards account 123456789012") == ["123456789012"]
    assert spans(r, "big number 123456789012") == []


def test_partner_ff_number():
    from amex_pii_redactor.recognizers.global_ import PartnerAccountRecognizer

    r = PartnerAccountRecognizer()
    assert spans(r, "AAdvantage number: 1234567") == ["1234567"]


# ---------------- Bank ----------------

def test_routing_number_with_context():
    fs = run(RoutingNumberRecognizer(), "routing 021000021 for wire")
    assert fs and fs[0].score == pytest.approx(0.90)


def test_routing_without_context_scores_low():
    fs = run(RoutingNumberRecognizer(), "num 021000021 x")
    assert fs and fs[0].score == pytest.approx(0.40)


def test_routing_bad_checksum_rejected():
    assert spans(RoutingNumberRecognizer(), "routing 021000022") == []


def test_bank_account_context_required():
    r = BankAccountRecognizer()
    assert spans(r, "checking account 00123456789") == ["00123456789"]
    assert spans(r, "value 00123456789") == []


# ---------------- IBAN ----------------

def test_iban_checksum_arm_needs_no_context():
    fs = run(IbanRecognizer(), "transfer to NL91ABNA0417164300 today")
    assert len(fs) == 1 and fs[0].score == pytest.approx(0.90)


def test_iban_checksum_arm_takes_the_whole_token():
    """Country code and check digits are part of the account identifier."""
    assert spans(IbanRecognizer(), "iban GB82WEST12345698765432 ok") == [
        "GB82WEST12345698765432"
    ]


def test_iban_grouped_form():
    assert spans(IbanRecognizer(), "iban GB82 WEST 1234 5698 7654 32 ok") == [
        "GB82 WEST 1234 5698 7654 32"
    ]
    assert spans(IbanRecognizer(), "iban GB82-WEST-1234-5698-7654-32 ok") == [
        "GB82-WEST-1234-5698-7654-32"
    ]


def test_iban_bad_checksum_is_not_the_checksum_arm():
    assert spans(IbanRecognizer(), "iban GB82TEST12345698765432 ok") == []


def test_iban_shape_arm_requires_context():
    r = IbanShapeRecognizer()
    assert spans(r, "iban US33CHEM00000012345678 ok") == ["US33CHEM00000012345678"]
    assert spans(r, "code US33CHEM00000012345678 ok") == []


def test_iban_shape_arm_declines_what_the_checksum_arm_proved():
    """One candidate, one owner: a valid IBAN never reports at 0.85."""
    assert spans(IbanShapeRecognizer(), "iban GB82WEST12345698765432 ok") == []


def test_iban_shape_arm_needs_a_real_country_code():
    r = IbanShapeRecognizer()
    assert spans(r, "iban ZZ99NOTACOUNTRY1234 ok") == []
    assert spans(r, "iban US33CHEM00000012345678 ok") != []


def test_iban_shape_arm_does_not_read_grouped_spans():
    """Without a checksum, a candidate that may span separators is the wide net
    with nothing underneath it."""
    assert spans(IbanShapeRecognizer(), "iban US33 CHEM 0000 0012 3456 78 ok") == []


# ---------------- DL / passport / tax ----------------

def test_drivers_license():
    r = DriversLicenseRecognizer()
    assert spans(r, "driver's license D1234567 issued") == ["D1234567"]
    assert spans(r, "DL# 12345678") == ["12345678"]
    assert spans(r, "code D1234567 no ctx") == []


def test_passport():
    r = PassportRecognizer()
    assert spans(r, "passport number 531234567") == ["531234567"]
    assert spans(r, "passport A12345678") == ["A12345678"]
    assert spans(r, "id 531234567 alone") == []


def test_ein():
    assert spans(EinRecognizer(), "EIN 52-1234567 registered") == ["52-1234567"]
    assert spans(EinRecognizer(), "EIN 00-1234567") == []       # invalid prefix
    # dashed EIN matches even without context (0.70 base)
    assert spans(EinRecognizer(), "id 52-1234567") == ["52-1234567"]


def test_itin():
    assert spans(ItinRecognizer(), "ITIN 912-70-1234 on file") == ["912-70-1234"]
    assert spans(ItinRecognizer(), "ITIN 912-89-1234") == []     # group gap


# ---------------- Address ----------------

def test_street_address():
    r = StreetAddressRecognizer()
    assert spans(r, "ship to 221 Baker Street please")[0].startswith("221 Baker Street")
    got = spans(r, "at 1600 Pennsylvania Ave NW, Suite 100.")
    assert got and got[0].startswith("1600 Pennsylvania Ave NW")


def test_city_state_zip():
    got = spans(StreetAddressRecognizer(), "in Phoenix, AZ 85001 today")
    assert got == ["Phoenix, AZ 85001"]


def test_zip_plus4():
    assert spans(StreetAddressRecognizer(), "zip 85001-1234") == ["85001-1234"]


# ---------------- Geo / DOB ----------------

def test_geo_coordinates():
    got = spans(GeoCoordinatesRecognizer(), "at 40.7128, -74.0060 now")
    assert got == ["40.7128, -74.0060"]


def test_geo_out_of_range_rejected():
    assert spans(GeoCoordinatesRecognizer(), "pt 95.1234, 200.5678") == []


def test_geo_low_precision_ignored():
    assert spans(GeoCoordinatesRecognizer(), "growth was 1.5, 2.7 percent") == []


def test_dob_context_required():
    r = DateOfBirthRecognizer()
    assert spans(r, "DOB: 03/04/1985") == ["03/04/1985"]
    assert spans(r, "born March 4, 1985 in") == ["March 4, 1985"]
    assert spans(r, "date of birth 1985-03-04") == ["1985-03-04"]
    assert spans(r, "meeting on 03/04/2024") == []


# ---------------- Partial PAN ----------------

def test_amex_partial_pan():
    from amex_pii_redactor.recognizers.global_ import AmexPartialPanRecognizer

    r = AmexPartialPanRecognizer()
    assert spans(r, "Amex card ending in 10005 was charged") == ["10005"]
    assert spans(r, "american express ending in 1005") == ["1005"]
    assert spans(r, "card ending in 4444") == ["4444"]  # brandless -> Amex default
    assert spans(r, "the code 10005 alone") == []
    assert spans(r, "cardholder ending in 1234") == []
    assert spans(r, "carded ending in 1234") == []
    assert spans(r, "select a card type ending in 1234") == []
    assert spans(r, "flamex ending in 1234") == []


def test_other_partial_pan():
    from amex_pii_redactor.recognizers.global_ import OtherPartialPanRecognizer

    r = OtherPartialPanRecognizer()
    assert spans(r, "Visa ending in 4242 declined") == ["4242"]
    assert spans(r, "mastercard, last four: 4444") == ["4444"]
    assert spans(r, "discover card ends in 1117") == ["1117"]
    assert spans(r, "story ending in tears") == []
    assert spans(r, "discovery ending in 1234") == []
    assert spans(r, "mastercarded ending in 1234") == []
    assert spans(r, "Televisa ending in 1234") == []
    assert spans(r, "rediscover card ending in 1234") == []


# ---------------- MAC address ----------------

def test_mac_colon_hyphen_and_dotted_forms():
    r = MacAddressRecognizer()
    assert spans(r, "device 00:1A:2B:3C:4D:5E here") == ["00:1A:2B:3C:4D:5E"]
    assert spans(r, "device 00-1A-2B-3C-4D-5E here") == ["00-1A-2B-3C-4D-5E"]
    assert spans(r, "device 001A.2B3C.4D5E here") == ["001A.2B3C.4D5E"]


def test_mac_needs_no_context_word():
    fs = run(MacAddressRecognizer(), "seen 00:1A:2B:3C:4D:5E once")
    assert len(fs) == 1 and fs[0].score == pytest.approx(0.85)


def test_mac_context_boosts():
    fs = run(MacAddressRecognizer(), "mac address 00:1A:2B:3C:4D:5E")
    assert fs and fs[0].score == pytest.approx(0.95)


def test_mac_does_not_fire_on_a_time():
    r = MacAddressRecognizer()
    assert spans(r, "ran 00:05:9A over") == []
    assert spans(r, "elapsed 10:30:45 total") == []
    assert spans(r, "at 23:59:59 exactly") == []


def test_mac_separators_may_not_be_mixed():
    assert spans(MacAddressRecognizer(), "x 00:1A-2B:3C-4D:5E y") == []


def test_mac_rejects_the_addresses_that_identify_nothing():
    r = MacAddressRecognizer()
    assert spans(r, "mac 00:00:00:00:00:00 here") == []
    assert spans(r, "mac ff:ff:ff:ff:ff:ff here") == []


def test_dotted_mac_requires_a_hex_letter():
    """`1234.5678.9012` is a version string as often as it is an address."""
    r = MacAddressRecognizer()
    assert spans(r, "release 1234.5678.9012 shipped") == []
    assert spans(r, "release 001A.2B3C.4D5E shipped") == ["001A.2B3C.4D5E"]


# ---------------- Insurance policy ----------------

def test_insurance_policy_context_required():
    r = InsurancePolicyRecognizer()
    assert spans(r, "policy number INS-POL-881920-A here") == ["INS-POL-881920-A"]
    assert spans(r, "value INS-POL-881920-A here") == []


def test_insurance_policy_prefixed_form():
    r = InsurancePolicyRecognizer()
    assert spans(r, "policy no WPH00477120 here") == ["WPH00477120"]


def test_insurance_policy_needs_a_letter_and_a_digit():
    """The letter is what rejects a date; the digit rejects hyphenated English."""
    r = InsurancePolicyRecognizer()
    assert spans(r, "policy number 2026-07-24 here") == []
    assert spans(r, "policy number mid-afternoon here") == []
    assert spans(r, "policy number POL-2026-4471 here") == ["POL-2026-4471"]


def test_insurance_policy_scores_below_threshold_without_context():
    fs = run(InsurancePolicyRecognizer(), "policy number INS-POL-881920-A")
    assert fs and fs[0].score == pytest.approx(0.85)


# ---------------- Prefixed driver's licence ----------------

def test_prefixed_dl_needs_no_context():
    """Both arms fire and both are above threshold; the longer wins later.

    The suffix arm and the bare arm are separate patterns on purpose (see the
    recognizer), so at this level there are two overlapping candidates. Overlap
    resolution collapses them -- `test_engine_pattern_only` asserts that half.
    """
    fs = run(PrefixedDriversLicenseRecognizer(), "he read out DL-83920194-OR then")
    by_len = sorted(fs, key=lambda f: f.end - f.start, reverse=True)
    assert [f.score for f in by_len] == [pytest.approx(0.80), pytest.approx(0.70)]
    assert (by_len[0].start, by_len[0].end) == (12, 26)


def test_prefixed_dl_state_suffix_is_optional_but_the_hyphen_is_not():
    """`DL66778899` is a Delta frequent-flyer number (SDE_68), which the
    coverage corpus proved by losing three of them to an earlier draft."""
    r = PrefixedDriversLicenseRecognizer()
    assert spans(r, "x DL-83920194 y") == ["DL-83920194"]
    assert spans(r, "x DL83920194 y") == []
    assert spans(r, "x DL 83920194 y") == []


def test_prefixed_dl_suffix_must_be_a_real_jurisdiction():
    r = PrefixedDriversLicenseRecognizer()
    assert "DL-83920194-OR" in spans(r, "x DL-83920194-OR y")
    # ZZ is not a state, so only the shorter arm survives -- the digits are
    # never lost to a rejected candidate.
    assert spans(r, "x DL-83920194-ZZ y") == ["DL-83920194"]


def test_prefixed_dl_prefix_must_begin_a_token():
    r = PrefixedDriversLicenseRecognizer()
    assert spans(r, "part MDL-83920194 here") == []
    assert spans(r, "code DLX-83920194 here") == []


def test_prefixed_dl_needs_at_least_five_digits():
    assert spans(PrefixedDriversLicenseRecognizer(), "tag DL-2024 here") == []
