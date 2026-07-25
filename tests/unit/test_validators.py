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
