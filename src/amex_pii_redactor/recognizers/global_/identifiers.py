"""Reference/loyalty/online identifier recognizers:
SDE_84 (GUID/token/PAR/merchant id), SDE_23 (online ids/cookies),
SDE_48 (employee id), SDE_62 (Membership Rewards), SDE_68 (partner/FF)."""
from __future__ import annotations

from ..base import PatternDef, PatternRecognizer
from ..charset import digit_class, digit_class_body
from ..validators import contains_digit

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
