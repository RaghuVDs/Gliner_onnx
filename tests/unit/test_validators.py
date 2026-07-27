"""Exhaustive validator test vectors."""
from __future__ import annotations

import pytest

from amex_pii_redactor.recognizers import validators as v

# ---------- normalize_digits ----------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("123-45-6789", "123456789"),
        ("1 2 3 4 5", "12345"),
        ("3782 822463 10005", "378282246310005"),
        ("l23", "123"),        # l -> 1
        ("O12", "012"),        # O -> 0
        ("I9o", "190"),        # I -> 1, o -> 0
        ("12_34/56\\78.90", "1234567890"),
        ("456!12..7890", "456127890"),   # '!' and '..' separators tolerated
        ("", None),
        ("12a34", None),
        ("12@34", None),
        ("12B34", None),       # aggressive letters NOT mapped in conservative mode
    ],
)
def test_normalize_digits(raw, expected):
    assert v.normalize_digits(raw) == expected


# ---------- Luhn ----------

@pytest.mark.parametrize(
    "digits",
    [
        "378282246310005",   # Amex test PAN
        "371449635398431",   # Amex test PAN
        "4111111111111111",  # Visa
        "5555555555554444",  # Mastercard
        "6011111111111117",  # Discover
        "3530111333300000",  # JCB
        "79927398713",       # canonical Luhn example
    ],
)
def test_luhn_valid(digits):
    assert v.luhn(digits)


@pytest.mark.parametrize(
    "digits",
    ["378282246310006", "4111111111111112", "79927398710", "1", "", "abc", "0000000000000001"],
)
def test_luhn_invalid(digits):
    assert not v.luhn(digits)


# ---------- PAN classification ----------

def test_amex_pan():
    assert v.is_amex_pan("378282246310005")
    assert v.is_amex_pan("341111111111111") == v.luhn("341111111111111")
    assert not v.is_amex_pan("4111111111111111")     # visa
    assert not v.is_amex_pan("37828224631000")       # 14 digits
    assert not v.is_amex_pan("378282246310006")      # bad Luhn


@pytest.mark.parametrize(
    "digits,ok",
    [
        ("4111111111111111", True),    # Visa 16
        ("4222222222222", True),       # Visa 13
        ("5555555555554444", True),    # MC 51-55
        ("2221000000000009", True),    # MC 2-series
        ("6011111111111117", True),    # Discover
        ("3530111333300000", True),    # JCB
        ("378282246310005", False),    # Amex handled by SDE_01, not SDE_03
        ("4111111111111112", False),   # bad Luhn
        ("1234567812345670", False),   # unknown IIN
    ],
)
def test_other_network_pan(digits, ok):
    assert v.is_other_network_pan(digits) is ok


# ---------- ABA routing ----------

@pytest.mark.parametrize("digits", ["021000021", "011401533", "091000019", "122105278"])
def test_aba_valid(digits):
    assert v.aba_checksum(digits)


@pytest.mark.parametrize(
    "digits",
    [
        "021000022",  # bad checksum
        "131000000",  # prefix 13 not allocated
        "990000005",  # prefix 99 invalid
        "02100002",   # 8 digits
        "0210000210", # 10 digits
    ],
)
def test_aba_invalid(digits):
    assert not v.aba_checksum(digits)


# ---------- SSN ----------

@pytest.mark.parametrize("d", ["123456789", "856454321", "001010001"])
def test_ssn_valid(d):
    assert v.ssn_valid(d)


@pytest.mark.parametrize(
    "d",
    [
        "000123456",  # area 000
        "666123456",  # area 666
        "900123456",  # area >= 900
        "123004567",  # group 00
        "123450000",  # serial 0000
        "078051120",  # Woolworth wallet card
        "219099999",  # SSA advertisement
        "12345678",   # 8 digits
        "1234567890", # 10 digits
    ],
)
def test_ssn_invalid(d):
    assert not v.ssn_valid(d)


# ---------- IP ----------

@pytest.mark.parametrize("s", ["192.168.1.1", "10.0.0.255", "8.8.8.8", "0.0.0.0"])
def test_ipv4_valid(s):
    assert v.ipv4_valid(s)


@pytest.mark.parametrize("s", ["256.1.1.1", "1.2.3", "1.2.3.4.5", "01.2.3.4", "a.b.c.d", ""])
def test_ipv4_invalid(s):
    assert not v.ipv4_valid(s)


@pytest.mark.parametrize("s", ["2001:db8::1", "::1", "fe80::a2bb:ccff:fe33:4455"])
def test_ipv6_valid(s):
    assert v.ipv6_valid(s)


@pytest.mark.parametrize("s", ["2001:db8::g", "1.2.3.4", "not-an-ip", ""])
def test_ipv6_invalid(s):
    assert not v.ipv6_valid(s)


# ---------- expiry / geo / EIN / ITIN ----------

@pytest.mark.parametrize("m,y,ok", [(1, 26, True), (12, 2030, True), (13, 26, False),
                                    (0, 26, False), (6, 1990, False)])
def test_expiry(m, y, ok):
    assert v.expiry_plausible(m, y) is ok


@pytest.mark.parametrize("lat,lon,ok", [(40.7, -74.0, True), (-90, 180, True),
                                        (91, 0, False), (0, -181, False)])
def test_geo(lat, lon, ok):
    assert v.geo_coords_valid(lat, lon) is ok


def test_ein():
    assert v.ein_valid("521234567")
    assert not v.ein_valid("001234567")   # invalid campus prefix
    assert not v.ein_valid("07123456")    # 8 digits


def test_itin():
    assert v.itin_valid("912701234")      # group 70-88
    assert v.itin_valid("912941234")      # group 94-99
    assert not v.itin_valid("912891234")  # group 89 gap
    assert not v.itin_valid("812701234")  # doesn't start with 9


# ---------- shape halves ----------
#
# Each strong validator is now written as ``shape(d) and checksum(d)``, because
# each element carries a context-gated shape arm beside its checksum arm. The
# contract worth testing is the relationship, not the two halves separately: a
# shape function that ever accepted something its strong counterpart rejects
# for a reason *other* than the checksum would silently widen the weak arm.


SHAPE_SAMPLE = [
    "378282246310005", "378282246310006", "348282246310005", "478282246310005",
    "4111111111111111", "4111111111111112", "4222222222222", "5555555555554444",
    "2221000000000009", "6011111111111117", "3530111333300000", "1234567812345670",
    "021000021", "021000022", "131000000", "990000005", "123456789",
    "912701234", "912121234", "000123403", "666123456", "123004567", "123450000",
]


@pytest.mark.parametrize("digits", SHAPE_SAMPLE)
def test_a_strong_validator_is_exactly_its_shape_half_and_its_checksum(digits):
    assert v.is_amex_pan(digits) == (v.amex_pan_shape(digits) and v.luhn(digits))
    assert v.is_other_network_pan(digits) == (
        v.other_network_pan_shape(digits) and v.luhn(digits)
    )
    assert v.itin_valid(digits) <= v.itin_shape(digits)
    assert v.aba_checksum(digits) <= v.aba_prefix_valid(digits)


@pytest.mark.parametrize("digits", SHAPE_SAMPLE)
def test_ssn_shape_and_ssn_valid_are_disjoint_from_the_itin_range(digits):
    """`ssn_shape` is not a superset of `ssn_valid` and must not be.

    It holds area 9xx back for the ITIN pair — otherwise a `9xx-NN-NNNN` token
    would be claimed under two SDE ids — and it keeps the published fake SSNs
    out, which the strong arm also refuses. Everything else the SSA numbers is
    in, so the weak arm sees the structurally impossible set and nothing more.
    """
    if v.ssn_valid(digits):
        assert v.ssn_shape(digits), "a valid SSN must be inside the shape space"
    if v.ssn_shape(digits):
        assert digits[:3] < "900", "the ITIN range belongs to the ITIN pair"
    assert not (v.ssn_shape(digits) and v.itin_shape(digits))


def test_the_shape_arms_admit_exactly_the_structurally_impossible_ssns():
    weak = [d for d in ("000123403", "666123456", "123004567", "123450000",
                        "123456789", "078051120", "912121234")
            if v.ssn_shape(d) and not v.ssn_valid(d)]
    assert weak == ["000123403", "666123456", "123004567", "123450000"]


# ---------- IBAN ----------

#: One real IBAN per length class the registry defines, shortest to longest.
REAL_IBANS = [
    "NO9386011117947",                 # 15, the shortest the registry allows
    "BE68539007547034",                # 16
    "NL91ABNA0417164300",              # 18
    "SI56263300012039086",             # 19
    "CH9300762011623852957",           # 21
    "GB82WEST12345698765432",          # 22
    "DE89370400440532013000",          # 22
    "SA0380000000608010167519",        # 24
    "TR330006100519786457841326",      # 26
    "FR1420041010050500013M02606",     # 27, letters inside the BBAN
    "BR9700360305000010009795493P1",   # 29
    "MT84MALT011000012345MTLCAST001S", # 31
    "LC55HEMM000100010012001200023015",# 32, the longest in common use
]


@pytest.mark.parametrize("iban", REAL_IBANS)
def test_iban_valid(iban):
    assert v.iban_valid(iban)
    assert v.iban_mod97(iban) == 1


@pytest.mark.parametrize(
    ("iban", "why"),
    [
        ("GB82TEST12345698765432", "check digits do not match the BBAN"),
        ("GB83WEST12345698765432", "check digits off by one"),
        ("US33CHEM00000012345678", "US issues no IBANs, and mod-97 is 94"),
        ("GB82WEST1234569876543", "one short of the GB registry length"),
        ("GB82WEST123456987654321", "one over the GB registry length"),
        ("ZZ82WEST12345698765432", "ZZ is not a country at all"),
        ("GBX2WEST12345698765432", "check digits are not digits"),
        ("82GBWEST12345698765432", "country code is not letters"),
        ("GB82WEST 12345698765432", "separators must be stripped by the caller"),
        ("NO938601111794", "14 characters, below the floor"),
        ("", "empty"),
    ],
)
def test_iban_invalid(iban, why):
    assert not v.iban_valid(iban), why


def test_iban_mod97_matches_the_bigint_definition():
    """The folded modulo must agree with ISO 7064 stated literally.

    Folding the remainder at every character is an optimization over building
    one 68-digit integer; this pins that it is only an optimization.
    """
    for iban in REAL_IBANS + ["GB82TEST12345698765432", "US33CHEM00000012345678"]:
        rearranged = iban[4:] + iban[:4]
        literal = int("".join(
            ch if ch.isdigit() else str(ord(ch) - 55) for ch in rearranged
        ))
        assert v.iban_mod97(iban) == literal % 97


@pytest.mark.parametrize("iban", ["US33CHEM00000012345678", "GB82TEST12345698765432",
                                  "IN12ABCD1234567890", "AU99XXXX1234567890"])
def test_iban_country_exists_accepts_real_iso_codes(iban):
    """The shape arm's guard is ISO 3166-1, not the IBAN registry — US, IN and
    AU issue no IBANs but are still countries, and a value written as an IBAN
    beside the word `IBAN` has still disclosed an account."""
    assert v.iban_country_exists(iban)


@pytest.mark.parametrize("iban", ["ZZ99ABCD1234567890", "QX01ABCD1234567890",
                                  "XA55ABCD1234567890", "AB12ABCD1234567890"])
def test_iban_country_exists_rejects_non_countries(iban):
    assert not v.iban_country_exists(iban)


def test_the_iban_registry_lengths_are_self_consistent():
    """Every registry length must be inside the format's own 15-34 bound, and
    every key a two-letter upper-case code. A typo here would silently reject
    a whole country."""
    for code, length in v._IBAN_LENGTHS.items():
        assert len(code) == 2 and code.isupper() and code.isalpha(), code
        assert 15 <= length <= 34, (code, length)
        assert code in v._ISO_3166_ALPHA2, f"{code} is not an ISO 3166-1 code"


# ---------- MAC address ----------

@pytest.mark.parametrize("mac", [
    "00:1A:2B:3C:4D:5E", "00-1A-2B-3C-4D-5E", "001A.2B3C.4D5E",
    "00:05:9A:3C:7B:00", "aa:bb:cc:dd:ee:ff", "001A2B3C4D5E",
])
def test_mac_address_valid(mac):
    assert v.mac_address_valid(mac)


@pytest.mark.parametrize(("mac", "why"), [
    ("00:00:00:00:00:00", "unspecified address identifies no device"),
    ("ff:ff:ff:ff:ff:ff", "broadcast address identifies no device"),
    ("FF:FF:FF:FF:FF:FF", "broadcast, upper case"),
    ("00:1A:2B:3C:4D", "ten hex digits"),
    ("00:1A:2B:3C:4D:5E:6F", "fourteen hex digits"),
    ("00:1G:2B:3C:4D:5E", "G is not hex"),
    ("", "empty"),
])
def test_mac_address_invalid(mac, why):
    assert not v.mac_address_valid(mac), why
