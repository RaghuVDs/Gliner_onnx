"""Pure validation functions for structured identifiers.

Every function is deterministic, side-effect free, and exhaustively unit
tested. Validators are what make the separator/lookalike-tolerant regexes
safe: the pattern casts a wide net, the validator enforces exact digit
counts, checksums, and range rules.
"""
from __future__ import annotations

import ipaddress

# Lookalike characters accepted inside digit entities ("O" for 0, "l" for 1).
_DIGIT_LOOKALIKES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})
# Separators tolerated between digits of an obfuscated identifier.
_SEPARATORS = frozenset(" \t.-_/\\")


def normalize_digits(s: str) -> str | None:
    """Strip tolerated separators, map digit lookalikes; None if anything
    non-digit remains."""
    cleaned = []
    for ch in s:
        if ch in _SEPARATORS:
            continue
        cleaned.append(ch)
    digits = "".join(cleaned).translate(_DIGIT_LOOKALIKES)
    return digits if digits.isdigit() else None


def luhn(digits: str) -> bool:
    """Luhn checksum (ISO/IEC 7812). ``digits`` must be all-numeric."""
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = ord(ch) - 48
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_AMEX_PREFIXES = ("34", "37")


def is_amex_pan(digits: str) -> bool:
    """American Express PAN: 15 digits, IIN 34/37, valid Luhn."""
    return len(digits) == 15 and digits.startswith(_AMEX_PREFIXES) and luhn(digits)


def is_other_network_pan(digits: str) -> bool:
    """Visa / Mastercard / Discover / JCB PAN with valid Luhn."""
    n = len(digits)
    if not digits.isdigit():
        return False
    if digits[0] == "4" and n in (13, 16, 19):
        return luhn(digits)
    if n == 16:
        two = int(digits[:2])
        four = int(digits[:4])
        if 51 <= two <= 55 or 2221 <= four <= 2720:  # Mastercard
            return luhn(digits)
        if digits.startswith("6011") or two == 65 or 644 <= int(digits[:3]) <= 649:
            return luhn(digits)  # Discover
        if 3528 <= four <= 3589:  # JCB
            return luhn(digits)
    return False


_ABA_PREFIX_RANGES = ((0, 12), (21, 32), (61, 72), (80, 80))


def aba_checksum(digits: str) -> bool:
    """US ABA routing number: 9 digits, valid prefix and mod-10 weighted sum."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    prefix = int(digits[:2])
    if not any(lo <= prefix <= hi for lo, hi in _ABA_PREFIX_RANGES):
        return False
    d = [ord(c) - 48 for c in digits]
    total = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    return total % 10 == 0


# SSNs published in advertising or otherwise permanently invalid.
_KNOWN_FAKE_SSNS = frozenset({"078051120", "219099999", "457555462"})


def ssn_valid(digits: str) -> bool:
    """US SSN structural validity (9 digits, SSA allocation rules)."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    if area == "000" or area == "666" or area >= "900":
        return False
    if group == "00" or serial == "0000":
        return False
    return digits not in _KNOWN_FAKE_SSNS


def ipv4_valid(s: str) -> bool:
    """Strict dotted-quad IPv4 (no leading-zero shorthand ambiguity)."""
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not p.isdigit() or len(p) > 3 or int(p) > 255:
            return False
        if len(p) > 1 and p[0] == "0":
            return False
    return True


def ipv6_valid(s: str) -> bool:
    try:
        return isinstance(ipaddress.ip_address(s), ipaddress.IPv6Address)
    except ValueError:
        return False


def expiry_plausible(month: int, year: int) -> bool:
    """Card expiry sanity: real month, year within the plausible card window."""
    if not 1 <= month <= 12:
        return False
    if year < 100:
        year += 2000
    return 2000 <= year <= 2099


def geo_coords_valid(lat: float, lon: float) -> bool:
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def ein_valid(digits: str) -> bool:
    """US Employer Identification Number: 9 digits, valid campus prefix."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    invalid_prefixes = {"00", "07", "08", "09", "17", "18", "19", "28", "29",
                        "49", "69", "70", "78", "79", "89", "96", "97"}
    return digits[:2] not in invalid_prefixes


def itin_valid(digits: str) -> bool:
    """US ITIN: 9XX-7X-XXXX / 9XX-8X-XXXX / 9XX-9X-XXXX with group rules."""
    if len(digits) != 9 or not digits.isdigit() or digits[0] != "9":
        return False
    group = int(digits[3:5])
    return (70 <= group <= 88) or (90 <= group <= 92) or (94 <= group <= 99)
