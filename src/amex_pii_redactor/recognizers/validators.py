"""Pure validation functions for structured identifiers.

Every function is deterministic, side-effect free, and exhaustively unit
tested. Validators are what make the separator/lookalike-tolerant regexes
safe: the pattern casts a wide net, the validator enforces exact digit
counts, checksums, and range rules.
"""
from __future__ import annotations

import ipaddress
import re

from .charset import canonicalize_digits


def normalize_digits(s: str) -> str | None:
    """Strip tolerated separators, map conservative digit lookalikes (O/o/l/I);
    None if anything non-digit remains.

    Thin wrapper over :func:`charset.canonicalize_digits` in conservative mode,
    kept for the recognizers/validators that never opt into aggressive OCR
    tolerance. Aggressive recognizers call ``canonicalize_digits`` directly.
    """
    return canonicalize_digits(s, aggressive=False)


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

# Every element below is deliberately split into a **shape** half and a
# **checksum** half, and the strong validator is written as the conjunction of
# the two. That is not decoration: each of these elements now has a
# context-gated shape arm beside its checksum arm (see
# ``docs/recognizers.md``, "An instrument that fails its checksum leaks
# whole"), and the shape arm's contract is that it matches the same net minus
# the checksum. Expressing it as ``shape(d) and not checksum(d)`` over the
# *same* function the strong arm calls is what makes "the two arms never both
# claim a candidate" a property of the code rather than of two hand-kept-in-sync
# copies of an IIN table.


def amex_pan_shape(digits: str) -> bool:
    """American Express PAN *shape*: 15 digits, IIN 34/37. No checksum."""
    return len(digits) == 15 and digits.isdigit() and digits.startswith(_AMEX_PREFIXES)


def is_amex_pan(digits: str) -> bool:
    """American Express PAN: 15 digits, IIN 34/37, valid Luhn."""
    return amex_pan_shape(digits) and luhn(digits)


def other_network_pan_shape(digits: str) -> bool:
    """Visa / Mastercard / Discover / JCB PAN *shape*: IIN + length, no Luhn.

    The BIN ranges are not a formality. Together with the exact length they
    reject roughly four of five arbitrary digit runs of the right size, which
    is what a shape arm has instead of a checksum — the same job
    :func:`iban_country_exists` does for the IBAN pair.
    """
    n = len(digits)
    if not digits.isdigit():
        return False
    if digits[0] == "4":
        return n in (13, 16, 19)
    if n != 16:
        return False
    two, four = int(digits[:2]), int(digits[:4])
    if 51 <= two <= 55 or 2221 <= four <= 2720:  # Mastercard
        return True
    if digits.startswith("6011") or two == 65 or 644 <= int(digits[:3]) <= 649:
        return True  # Discover
    return 3528 <= four <= 3589  # JCB


def is_other_network_pan(digits: str) -> bool:
    """Visa / Mastercard / Discover / JCB PAN with valid Luhn."""
    return other_network_pan_shape(digits) and luhn(digits)


_ABA_PREFIX_RANGES = ((0, 12), (21, 32), (61, 72), (80, 80))


def aba_prefix_valid(digits: str) -> bool:
    """US routing number *shape*: 9 digits with a real Federal Reserve prefix.

    38 of the 100 two-digit prefixes are assigned, so this alone rejects
    roughly three in five arbitrary nine-digit runs. It is the value guard the
    context-gated shape arm carries in place of the weighted sum.
    """
    if len(digits) != 9 or not digits.isdigit():
        return False
    prefix = int(digits[:2])
    return any(lo <= prefix <= hi for lo, hi in _ABA_PREFIX_RANGES)


def aba_checksum(digits: str) -> bool:
    """US ABA routing number: 9 digits, valid prefix and mod-10 weighted sum."""
    if not aba_prefix_valid(digits):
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


def ssn_shape(digits: str) -> bool:
    """Nine digits inside the space the SSA numbers, whatever the rules say.

    The value guard for the context-gated SSN shape arm, and it is deliberately
    narrow. Two exclusions carry it:

    - **Area 9xx is not the SSA's space at all** — it is the ITIN/ATIN range,
      and :class:`ItinShapeRecognizer` owns it. Without this a `9xx-NN-NNNN`
      token would be claimed twice, under two different SDE ids, which is the
      thing the IBAN pair exists to avoid.
    - **A published fake stays out.** `078-05-1120` is the Woolworth wallet
      number; it is nobody's SSN and redacting it is noise, not protection. It
      is excluded from the strong arm for that reason and the weak arm must not
      quietly readmit it.

    What is left over once :func:`ssn_valid` also refuses a candidate is
    exactly the structurally impossible set — area `000`, area `666`, group
    `00`, serial `0000` — which is what a mistyped, transcribed or synthetic
    SSN looks like and what nothing else in a document looks like.
    """
    if len(digits) != 9 or not digits.isdigit():
        return False
    return digits[:3] < "900" and digits not in _KNOWN_FAKE_SSNS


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


def itin_shape(digits: str) -> bool:
    """US ITIN *shape*: nine digits beginning with 9, group rules aside.

    The leading 9 is the whole guard, and it is a real one: the SSA issues no
    area above 899, so a nine-digit `9xx-NN-NNNN` token is a taxpayer number or
    it is nothing. The group table is what the checksum arm adds.
    """
    return len(digits) == 9 and digits.isdigit() and digits[0] == "9"


def itin_valid(digits: str) -> bool:
    """US ITIN: 9XX-7X-XXXX / 9XX-8X-XXXX / 9XX-9X-XXXX with group rules."""
    if not itin_shape(digits):
        return False
    group = int(digits[3:5])
    return (70 <= group <= 88) or (90 <= group <= 92) or (94 <= group <= 99)


#: ISO 13616 / SWIFT IBAN registry: country code -> exact total length.
#: Doubles as the list of countries that issue IBANs at all, which is the
#: cheaper half of the gate — the United States, Canada and Australia are
#: absent, so a `US..` token can never satisfy :func:`iban_valid` no matter
#: what its check digits say.
_IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BI": 27, "BR": 29, "BY": 28, "CH": 21, "CR": 22,
    "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28, "EE": 20,
    "EG": 29, "ES": 24, "FI": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22,
    "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HN": 28, "HR": 21, "HU": 28,
    "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30,
    "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
    "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20, "MR": 27,
    "MT": 31, "MU": 30, "NI": 28, "NL": 18, "NO": 15, "OM": 23, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33,
    "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24, "SM": 27,
    "SO": 23, "ST": 25, "SV": 28, "TL": 23, "TN": 24, "TR": 26, "UA": 29,
    "VA": 22, "VG": 24, "XK": 20,
}

#: Every ISO 3166-1 alpha-2 code. Only the *shape* arm of the IBAN pair uses
#: this — see :func:`iban_country_exists`. Written as one whitespace-separated
#: string because 249 quoted two-letter literals is unreviewable; the unit test
#: checks the parsed set for shape and size.
_ISO_3166_SOURCE = (
    "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI "
    "BJ BL BM BN BO BQ BR BS BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN "
    "CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK "
    "FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM "
    "HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN "
    "KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK "
    "ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP "
    "NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW "
    "SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF "
    "TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI "
    "VN VU WF WS XK YE YT ZA ZM ZW"
)
_ISO_3166_ALPHA2: frozenset[str] = frozenset(_ISO_3166_SOURCE.split())


def iban_mod97(iban: str) -> int:
    """ISO 7064 MOD-97-10 residue of an already-canonical IBAN.

    The first four characters move to the end, each letter expands to its
    zero-based position plus ten (``A`` -> 10 ... ``Z`` -> 35), and the result
    is read as one decimal integer. A well-formed IBAN leaves residue 1.

    Folded modulo-by-modulo rather than built into one big integer: an IBAN is
    at most 34 characters so either would be fast, but this keeps the arithmetic
    on machine-word ints and states the algorithm the way ISO 7064 does.
    """
    total = 0
    for ch in iban[4:] + iban[:4]:
        if ch.isdigit():
            total = (total * 10 + (ord(ch) - 48)) % 97
        else:
            total = (total * 100 + (ord(ch) - 55)) % 97
    return total


def iban_valid(iban: str) -> bool:
    """Full IBAN validity: registry country, registry length, MOD-97-10.

    This is the checksum gate that lets :class:`IbanRecognizer` skip context
    entirely, the same trade Luhn and the ABA weighted sum buy elsewhere. All
    three conditions matter: the residue alone accepts one random string in 97,
    and the per-country length is what stops a truncated or padded IBAN from
    being repaired into a different valid one.

    ``iban`` must already be canonical — upper case, no separators. The
    recognizer strips grouping spaces before calling.
    """
    if not 15 <= len(iban) <= 34 or not iban.isalnum():
        return False
    if not (iban[:2].isalpha() and iban[2:4].isdigit()):
        return False
    if _IBAN_LENGTHS.get(iban[:2]) != len(iban):
        return False
    return iban_mod97(iban) == 1


def iban_country_exists(iban: str) -> bool:
    """Whether an IBAN-shaped token names a real country.

    The value guard for the *shape* arm, which has no checksum to lean on. It
    is deliberately the ISO 3166-1 list rather than the IBAN registry: a
    document that writes `IBAN US33CHEM00000012345678` has still disclosed an
    account, and the United States issues no IBANs at all, so gating that arm
    on the registry would reject every such value by construction. Roughly two
    of three two-letter combinations are not ISO codes, so this still rejects
    the bulk of random alphanumeric tokens.
    """
    return iban[:2] in _ISO_3166_ALPHA2


#: MAC separators, dropped before the 12-hex-digit check.
_MAC_SEPARATORS = str.maketrans("", "", ":-.")

#: Addresses that identify no device: the unspecified address and the
#: broadcast address. Both appear in configuration dumps and logs as
#: placeholders, so redacting them is noise rather than protection.
_NON_IDENTIFYING_MACS = frozenset({"000000000000", "ffffffffffff"})


def mac_address_valid(text: str) -> bool:
    """EUI-48 MAC address: twelve hex digits once separators are dropped.

    The shape does the work — six colon- or hyphen-separated octet pairs is not
    a time, a version or an IPv6 address — so this validator only removes the
    two values that are structurally fine and identify nothing.
    """
    hexits = text.translate(_MAC_SEPARATORS).lower()
    if len(hexits) != 12:
        return False
    try:
        int(hexits, 16)
    except ValueError:
        return False
    return hexits not in _NON_IDENTIFYING_MACS


#: A decimal group: `.` or `,` followed by exactly two digits that end the run.
#: `4,850.00` has one, `3782-822463-10005` does not, and neither does the
#: dictated `3782... 822463... 10005` — a card is printed in groups of four,
#: five or six, never two.
_DECIMAL_GROUP = re.compile(r"[.,][0-9]{2}(?![0-9])")


def is_amount_list(raw: str) -> bool:
    """Whether a separator-tolerant digit run is really a column of money.

    A pre-existing hole, found while measuring the separator widening and
    fixed rather than left. `Card batch 4 850.00 / 1 234.56 / 9 012.34 /
    5 678.90 totals were checked.` collapses to a 19-digit run that starts with
    4 and **passes Luhn** — a valid Visa length with a valid check digit — so
    the checksum does not reject it, and the shipped ``SEP_RUN`` already
    matched it: space, dot and slash were always in the class.

    Roughly one in forty-six arbitrary sixteen-digit runs satisfies a real BIN,
    a real length and Luhn together (4327 of 200 000 sampled), so a wrong join
    is rejected about 98% of the time and not always. Two decimal places at the
    end of a group is what the surviving 2% look like when the text is money,
    and no payment card is printed with a two-digit group. Costs no recall on
    any of the ten corpora.
    """
    return _DECIMAL_GROUP.search(raw) is not None


def contains_digit(text: str) -> bool:
    """Whether ``text`` holds any decimal digit.

    The discriminator for the generic identifier shapes (SDE_07, SDE_23,
    SDE_84), which match any long alphanumeric run and so, with a context word
    nearby, will happily redact ordinary English. Measured before this guard,
    the recognizers were redacting `merchant`, `transaction`, `settlement`,
    `reference`, `onboarding`, `unusually` and `mid-afternoon` -- including
    their own context words, which are long words sitting next to themselves.

    Every one of the 18 SDE_07, 31 SDE_84 and 18 SDE_23 gold identifiers in the
    coverage corpus contains a digit; no English word does. Expressed as a
    validator rather than a regex lookahead so that a 64-character alphabetic
    run cannot cost quadratic time.
    """
    return any(ch.isdigit() for ch in text)
