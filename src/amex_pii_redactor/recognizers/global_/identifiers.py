"""Reference/loyalty/online identifier recognizers:
SDE_84 (GUID/token/PAR/merchant id), SDE_23 (online ids/cookies, MAC address),
SDE_48 (employee id), SDE_62 (Membership Rewards), SDE_68 (partner/FF)."""
from __future__ import annotations

import re

from ..base import PatternDef, PatternRecognizer
from ..charset import digit_class, digit_class_body
from ..validators import contains_digit, mac_address_valid

_D = digit_class(False)   # conservative O/o/l/I digit tolerance
_B = digit_class_body(False)

_GUID = (
    r"(?<![0-9A-Fa-f\-])"
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
    r"(?![0-9A-Fa-f\-])"
)


class GuidRecognizer(PatternRecognizer):
    """SDE_84: RFC-4122 GUID/UUID — strong shape, no context needed."""

    def __init__(self) -> None:
        super().__init__("SDE_84", [PatternDef(_GUID, 0.90)])


class ReferenceIdRecognizer(PatternRecognizer):
    """SDE_84: merchant id / token / PAR — generic shapes, context required."""

    def validate(self, match):
        return contains_digit(match.group(0))

    def __init__(self) -> None:
        super().__init__(
            "SDE_84",
            [PatternDef(r"\b[A-Za-z0-9][A-Za-z0-9\-_]{7,63}\b", 0.45)],
            context_words=(
                "merchant id", "merchant number", "mid", "token",
                "payment token", "par", "payment account reference",
                "reference id", "reference number", "ref id", "ref no",
                "transaction id", "trace id",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(40, 8),
        )


class OnlineIdentifierRecognizer(PatternRecognizer):
    """SDE_23: cookies / session / device / advertising identifiers."""

    def validate(self, match):
        return contains_digit(match.group(0))

    def __init__(self) -> None:
        super().__init__(
            "SDE_23",
            [PatternDef(r"\b[A-Za-z0-9+/=_\-]{16,128}\b", 0.40)],
            context_words=(
                "cookie", "session id", "session token", "sessionid",
                "tracking id", "device id", "advertising id", "idfa", "gaid",
                "client id", "visitor id", "fingerprint",
            ),
            context_boost=0.45,
            context_required=True,
            context_window=(40, 8),
        )


#: Six octet pairs. The separator is fixed per pattern rather than left to a
#: character class, so `00:1A-2B:3C-4D:5E` — which is nothing at all — cannot
#: match. Boundary guards exclude an adjacent hex digit or separator, so six
#: groups cannot be carved out of a longer colon-hex run.
_MAC_COLON = r"(?<![0-9A-Fa-f:.\-])[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}(?![0-9A-Fa-f:\-])"
_MAC_HYPHEN = r"(?<![0-9A-Fa-f:.\-])[0-9A-Fa-f]{2}(?:-[0-9A-Fa-f]{2}){5}(?![0-9A-Fa-f:\-])"
_MAC_DOTTED = r"(?<![0-9A-Fa-f:.\-])[0-9A-Fa-f]{4}(?:\.[0-9A-Fa-f]{4}){2}(?![0-9A-Fa-f:.\-])"


class MacAddressRecognizer(PatternRecognizer):
    """SDE_23: MAC / hardware address — strong shape, no context required.

    Six octet pairs is structurally unambiguous, and the two things it could be
    confused with are both excluded by the shape rather than by a guard bolted
    on afterwards:

    - **A time is not six groups.** `00:05:9A` and `10:30:45` have three, so
      requiring exactly six is what separates them — not a range check on the
      values, which would reject the real address `00:05:9A:3C:7B:00`.
    - **An IPv6 address is eight groups of one to four hex digits**, and six
      groups without `::` is not a valid one, so ``Ipv6Recognizer`` already
      declines these strings at its ``ipaddress`` validator. Verified rather
      than assumed — `tests/adversarial/test_mac_address.py` asserts that a MAC
      is never labelled SDE_57 and an IPv6 address is never labelled SDE_23.

    The Cisco dotted form is the one that needs a value guard. `1234.5678.9012`
    is a perfectly good three-by-four hex group and also a perfectly good
    version or serial number, which is the `version 10.2.31.4` mistake in a new
    alphabet — so that form additionally requires a hex letter. Pure-digit
    Cisco-notation MACs are the accepted cost, and they are rare: the notation
    belongs to equipment that prints its own OUI.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_23",
            [
                PatternDef(_MAC_COLON, 0.85),
                PatternDef(_MAC_HYPHEN, 0.85),
                PatternDef(_MAC_DOTTED, 0.85),
            ],
            context_words=(
                "mac", "mac address", "hardware address", "physical address",
                "ethernet address", "bssid", "nic", "network adapter",
                "wireless adapter",
            ),
            context_boost=0.10,
            context_window=(40, 12),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        value = match.group()
        if not mac_address_valid(value):
            return False
        # See the class docstring: an all-digit dotted triplet is a version
        # string as often as it is an address, and nothing in the text says
        # which. The colon and hyphen forms carry no such ambiguity.
        return "." not in value or any(c in "abcdefABCDEF" for c in value)


class EmployeeIdRecognizer(PatternRecognizer):
    """SDE_48: employee/colleague id — digits with an id-ish prefix word."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_48",
            [PatternDef(rf"\b[A-Za-z]{{0,2}}{_D}{{5,9}}\b", 0.45)],
            context_words=(
                "employee id", "emp id", "employee number", "employee #",
                "badge number", "badge id", "colleague id", "worker id",
                "personnel number",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(40, 8),
        )


class MembershipRewardRecognizer(PatternRecognizer):
    """SDE_62: Membership Rewards account number."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_62",
            [PatternDef(rf"(?<![{_B}\-]){_D}{{9,18}}(?![{_B}\-])", 0.45)],
            context_words=(
                "membership rewards", "membership reward", "mr number",
                "mr account", "rewards number", "rewards account",
            ),
            context_boost=0.45,
            context_required=True,
            context_window=(48, 12),
        )


class PartnerAccountRecognizer(PatternRecognizer):
    """SDE_68: frequent flyer / hotel / partner loyalty numbers."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_68",
            [PatternDef(rf"\b[A-Za-z]{{0,2}}{_D}{{6,12}}\b", 0.45)],
            context_words=(
                "frequent flyer", "frequent flier", "ff number", "ff#",
                "loyalty number", "loyalty id", "skymiles", "aadvantage",
                "mileageplus", "mileage plus", "rapid rewards",
                "membership number", "bonvoy", "honors number",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )


class TravelRecordLocatorRecognizer(PatternRecognizer):
    """SDE_83: airline PNR / record locator / ticket reference.

    Six alphanumeric characters is far too weak a shape to stand alone, so this
    is context-required and additionally demands **both** a letter and a digit.
    Every locator in the corpus mixes them (`XR7QP2`, `MN3VD7`, `K2LPX9`), while
    a six-letter run is just a word in caps and six digits is just a number.

    Exists because the model does not reliably emit this label: measured before
    this recognizer, only 6 of 9 locators were redacted at all.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_83",
            [PatternDef(r"(?<![A-Za-z0-9])[A-Z0-9]{6}(?![A-Za-z0-9])", 0.45)],
            context_words=(
                "record locator", "booking reference", "booking ref",
                "ticket record", "ticket number", "reservation code",
                "confirmation code", "confirmation number", "pnr", "itinerary",
            ),
            context_boost=0.45,
            context_required=True,
            context_window=(48, 12),
        )

    def validate(self, match) -> bool:
        value = match.group(0)
        return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)
