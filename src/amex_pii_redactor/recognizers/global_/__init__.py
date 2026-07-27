"""Region-agnostic recognizers."""
from __future__ import annotations

from ..base import Recognizer
from .bank_intl import IbanRecognizer, IbanShapeRecognizer
from .credentials import (
    MaidenNameRecognizer,
    PasswordRecognizer,
    SecurityQaRecognizer,
)
from .dates import DateOfBirthRecognizer
from .email import EmailRecognizer
from .geo import GeoCoordinatesRecognizer
from .identifiers import (
    EmployeeIdRecognizer,
    GuidRecognizer,
    MacAddressRecognizer,
    MembershipRewardRecognizer,
    OnlineIdentifierRecognizer,
    PartnerAccountRecognizer,
    ReferenceIdRecognizer,
    TravelRecordLocatorRecognizer,
)
from .insurance import InsurancePolicyRecognizer
from .ip import Ipv4Recognizer, Ipv6Recognizer
from .names import NameFieldRecognizer
from .payment_card import (
    AmexPanRecognizer,
    AmexPanShapeRecognizer,
    AmexPartialPanRecognizer,
    CardExpirationRecognizer,
    CardSecurityCodeRecognizer,
    OtherPanRecognizer,
    OtherPanShapeRecognizer,
    OtherPartialPanRecognizer,
    TrackDataRecognizer,
)


def build() -> list[Recognizer]:
    return [
        MaidenNameRecognizer(),
        NameFieldRecognizer(),
        TravelRecordLocatorRecognizer(),
        AmexPanRecognizer(),
        OtherPanRecognizer(),
        AmexPanShapeRecognizer(),
        OtherPanShapeRecognizer(),
        AmexPartialPanRecognizer(),
        OtherPartialPanRecognizer(),
        TrackDataRecognizer(),
        IbanRecognizer(),
        IbanShapeRecognizer(),
        CardExpirationRecognizer(),
        CardSecurityCodeRecognizer(),
        EmailRecognizer(),
        Ipv4Recognizer(),
        Ipv6Recognizer(),
        MacAddressRecognizer(),
        PasswordRecognizer(),
        SecurityQaRecognizer(),
        GuidRecognizer(),
        ReferenceIdRecognizer(),
        OnlineIdentifierRecognizer(),
        EmployeeIdRecognizer(),
        MembershipRewardRecognizer(),
        PartnerAccountRecognizer(),
        GeoCoordinatesRecognizer(),
        DateOfBirthRecognizer(),
        InsurancePolicyRecognizer(),
    ]
