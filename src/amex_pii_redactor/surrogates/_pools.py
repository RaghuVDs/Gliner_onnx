"""Curated surrogate values, one pool per SDE. Pure data, no imports.

Every value here is **deliberately invalid**. That is the property that makes a
surrogate safe to write into a file that leaves the building: a fake that
passes Luhn is a card number somebody can try, and a fake that satisfies the
SSA allocation rules is an SSN that belongs to a real person somewhere. So:

- cards fail :func:`recognizers.validators.luhn` (real IIN, wrong check digit)
- SSNs use area ``666``, which the SSA has never issued, so they fail
  :func:`ssn_valid`
- EINs use campus prefix ``07``, which was never assigned, so they fail
  :func:`ein_valid`
- emails and hostnames use ``example.com`` / ``example.org`` (RFC 2606)
- IPv4 addresses come from ``192.0.2.0/24``, ``198.51.100.0/24`` and
  ``203.0.113.0/24`` (RFC 5737, reserved for documentation)
- phone numbers use the NANP reserved fictional block ``555-0100``–``555-0199``
- card expiry dates use month ``13``, which fails :func:`expiry_plausible`

``tests/unit/test_redaction_types.py`` asserts each of those against the real
validators rather than trusting this docstring, because a hand-curated table is
exactly the thing that drifts.

Names, employers, occupations and streets have no checksum to fail, so they are
invalid the only way they can be: they are made up. Streets and cities avoid
real postal combinations; employers are not companies.

**Five detectable SDEs have no pool on purpose** — see :data:`NO_POOL`.
"""
from __future__ import annotations

#: Detectable SDEs that deliberately get no surrogate and fall back to the
#: placeholder. A plausible fake is a liability rather than a convenience when
#: the element is a credential someone might try (``PASSWORD``,
#: ``SECURITY_QA``, ``CARD_SECURITY_CODE``), raw magnetic-stripe data that only
#: means anything if it is real (``TRACK_DATA``), or a clinical or biometric
#: statement about a person that a reader would take at face value
#: (``HEALTH_INFO``, ``BIOMETRIC``).
#:
#: ``SDE_36`` is here for a second reason that generalises: a card security code
#: has **no checksum and no allocation rule**, so there is no way to make a fake
#: one invalid. Every three- or four-digit string is somebody's live CVV. A pool
#: of them is a pool of working credentials, and it was also degenerate in
#: practice — `000`, `001`, `0000` and `0001` contain one another, so the echo
#: guard fired on half of them. "Deliberately invalid" is the property that makes
#: a surrogate safe; where an element cannot have it, it gets a label instead.
NO_POOL: frozenset[str] = frozenset(
    {"SDE_04", "SDE_09", "SDE_12", "SDE_13", "SDE_25", "SDE_36"}
)

#: SDE id -> the pool it draws from. Every tuple is non-empty and duplicate-free.
POOLS: dict[str, tuple[str, ...]] = {
    # SDE_01 Amex account number: IIN 34/37, 15 digits, Luhn-invalid.
    "SDE_01": (
        "3752 601815 90830",
        "3716 613186 09139",
        "3719 482199 35181",
        "3790 937865 79754",
        "3732 319487 57491",
        "3718 625276 01895",
        "3755 979711 47104",
        "3797 465075 29170",
    ),
    # SDE_02 Non-payment institution account number. No checksum exists for
    # these, so the pool is simply not anyone's account.
    "SDE_02": (
        "000100024417",
        "000100038265",
        "000100045903",
        "000100057118",
        "000100061472",
        "000100079330",
    ),
    # SDE_03 Other-network PAN: real Visa/Mastercard IINs, Luhn-invalid.
    "SDE_03": (
        "4342 3667 1276 8426",
        "4846 5632 1223 3079",
        "4786 6661 7603 1372",
        "4159 0109 2815 9013",
        "4962 4595 7117 7774",
        "5236 3387 5004 7439",
        "5375 5131 3735 3799",
        "5175 1163 7265 1676",
    ),
    # SDE_05 Driver's licence. State formats vary; these match none of them
    # exactly and start from a letter block no jurisdiction issues.
    "SDE_05": (
        "ZQ0084417",
        "ZQ0138265",
        "ZQ0245903",
        "ZQ0357118",
        "ZQ0461472",
        "ZQ0579330",
    ),
    # SDE_06 Permanent-resident card. Real ones are three letters + ten digits.
    "SDE_06": (
        "ZZZ0000084417",
        "ZZZ0000138265",
        "ZZZ0000245903",
        "ZZZ0000357118",
    ),
    # SDE_07 National ID (non-US).
    "SDE_07": (
        "NID-0000-84417",
        "NID-0000-38265",
        "NID-0000-45903",
        "NID-0000-57118",
        "NID-0000-61472",
    ),
    # SDE_08 Passport. US passports are nine digits or a letter plus eight;
    # a leading ``ZZ`` is not an issued series.
    "SDE_08": (
        "ZZ0084417",
        "ZZ0138265",
        "ZZ0245903",
        "ZZ0357118",
        "ZZ0461472",
        "ZZ0579330",
    ),
    # SDE_10 Geo-location: the middle of the South Atlantic, near Null Island.
    "SDE_10": (
        "0.000000, 0.000000",
        "0.000100, 0.000100",
        "0.000200, 0.000200",
        "0.000300, 0.000300",
    ),
    # SDE_11 SSN: area 666, never issued by the SSA, so ssn_valid() is False.
    "SDE_11": (
        "666-14-2837",
        "666-27-4519",
        "666-38-6072",
        "666-45-1893",
        "666-52-7364",
        "666-63-9205",
        "666-71-3648",
        "666-89-5127",
    ),
    # SDE_23 Online identifier / cookie.
    "SDE_23": (
        "cid-0000000084417",
        "cid-0000000138265",
        "cid-0000000245903",
        "cid-0000000357118",
    ),
    # SDE_35 Card expiry: month 13 fails expiry_plausible().
    "SDE_35": ("13/29", "13/30", "13/31", "13/32"),
    # SDE_36 has no pool -- see NO_POOL. There is no invalid CVV.
    # SDE_40 Date of birth: 29 February in a common year is not a date.
    "SDE_40": (
        "1901-02-29",
        "1903-02-29",
        "1905-02-29",
        "1907-02-29",
        "1909-02-29",
    ),
    # SDE_45 Email: RFC 2606 reserves example.com for exactly this.
    "SDE_45": (
        "alicia.moreno@example.com",
        "devon.okafor@example.com",
        "priya.raman@example.com",
        "marcus.delgado@example.com",
        "hana.iwasaki@example.com",
        "sofia.brennan@example.com",
        "tobias.lindqvist@example.com",
        "amara.nwachukwu@example.com",
    ),
    # SDE_46 Emergency contact: a name plus a reserved fictional NANP number.
    "SDE_46": (
        "Alicia Moreno, (212) 555-0143",
        "Devon Okafor, (212) 555-0167",
        "Priya Raman, (212) 555-0182",
        "Marcus Delgado, (212) 555-0119",
    ),
    # SDE_48 Employee id.
    "SDE_48": (
        "E0084417",
        "E0138265",
        "E0245903",
        "E0357118",
        "E0461472",
        "E0579330",
    ),
    # SDE_49 Employer: not companies.
    "SDE_49": (
        "Northwind Placeholder Ltd",
        "Contoso Example Group",
        "Fabrikam Sample Holdings",
        "Meridian Placeholder Works",
        "Bellwether Example Trading",
        "Kestrel Sample Industries",
    ),
    # SDE_55 Person name. Broad enough that a document with a dozen distinct
    # people does not read as four; short enough to stay reviewable.
    "SDE_55": (
        "Alicia Moreno",
        "Devon Okafor",
        "Priya Raman",
        "Marcus Delgado",
        "Hana Iwasaki",
        "Sofia Brennan",
        "Tobias Lindqvist",
        "Amara Nwachukwu",
        "Elena Vasquez",
        "Rowan Whitfield",
        "Nadia Karimi",
        "Julian Castellanos",
        "Imani Robinson",
        "Soren Halvorsen",
        "Leila Farouk",
        "Ezra Blackwood",
    ),
    # SDE_56 Insurance policy.
    "SDE_56": (
        "POL-ZZ-0084417",
        "POL-ZZ-0138265",
        "POL-ZZ-0245903",
        "POL-ZZ-0357118",
    ),
    # SDE_57 IPv4 from the RFC 5737 documentation ranges.
    "SDE_57": (
        "192.0.2.17",
        "192.0.2.83",
        "192.0.2.146",
        "198.51.100.24",
        "198.51.100.91",
        "198.51.100.203",
        "203.0.113.38",
        "203.0.113.157",
    ),
    # SDE_62 Membership Rewards number.
    "SDE_62": (
        "MR00000084417",
        "MR00000138265",
        "MR00000245903",
        "MR00000357118",
    ),
    # SDE_64 Mother's maiden name: surnames only, disjoint from SDE_55's.
    "SDE_64": (
        "Ashgrove",
        "Winterbourne",
        "Calloway",
        "Marchetti",
        "Oyelaran",
        "Thornquist",
        "Bascombe",
        "Ferreira",
    ),
    # SDE_66 Occupation.
    "SDE_66": (
        "placeholder analyst",
        "sample coordinator",
        "example technician",
        "specimen supervisor",
        "notional inspector",
    ),
    # SDE_68 Partner account number.
    "SDE_68": (
        "PA-0000084417",
        "PA-0000138265",
        "PA-0000245903",
        "PA-0000357118",
    ),
    # SDE_77 Social media profile.
    "SDE_77": (
        "https://example.com/in/alicia-moreno",
        "https://example.com/in/devon-okafor",
        "https://example.com/in/priya-raman",
        "https://example.com/in/marcus-delgado",
    ),
    # SDE_80 Street address. The numbers are outside any issued range on
    # streets that do not exist, in cities that do.
    "SDE_80": (
        "9999 Placeholder Way, Springfield, IL 62700",
        "9998 Sample Terrace, Riverton, OH 43200",
        "9997 Example Crescent, Fairview, TX 75000",
        "9996 Specimen Row, Lakeside, OR 97000",
        "9995 Notional Court, Ashford, PA 17000",
        "9994 Placeholder Lane, Kingsbury, NC 27000",
    ),
    # SDE_81 Tax id: EIN campus prefix 07 was never assigned.
    "SDE_81": (
        "07-2424708",
        "07-3665162",
        "07-3852188",
        "07-3131350",
    ),
    # SDE_82 Phone: NANP reserves 555-0100..555-0199 for fiction.
    "SDE_82": (
        "(212) 555-0143",
        "(212) 555-0167",
        "(212) 555-0182",
        "(415) 555-0119",
        "(415) 555-0126",
        "(415) 555-0174",
        "(646) 555-0108",
        "(646) 555-0195",
    ),
    # SDE_83 Travel record locator: six alphanumerics; airlines do not issue
    # locators beginning ZZ.
    "SDE_83": ("ZZ4417", "ZZ8265", "ZZ5903", "ZZ7118"),
    # SDE_84 Generic reference identifier.
    "SDE_84": (
        "REF-ZZ-0084417",
        "REF-ZZ-0138265",
        "REF-ZZ-0245903",
        "REF-ZZ-0357118",
    ),
    # SDE_85 Username.
    "SDE_85": (
        "amoreno.example",
        "dokafor.example",
        "praman.example",
        "mdelgado.example",
        "hiwasaki.example",
        "sbrennan.example",
    ),
}
