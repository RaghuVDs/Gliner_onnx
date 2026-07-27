"""US-region recognizers."""
from __future__ import annotations

from ...recognizers.base import Recognizer
from .address import StreetAddressRecognizer
from .bank import (
    BankAccountRecognizer,
    RoutingNumberRecognizer,
    RoutingNumberShapeRecognizer,
)
from .drivers_license import (
    DriversLicenseRecognizer,
    PrefixedDriversLicenseRecognizer,
)
from .passport_ids import GreenCardRecognizer, NationalIdRecognizer, PassportRecognizer
from .phone import NanpPhoneRecognizer
from .ssn import SsnPartialRecognizer, SsnRecognizer, SsnShapeRecognizer
from .tax_id import EinRecognizer, ItinRecognizer, ItinShapeRecognizer


def build() -> list[Recognizer]:
    return [
        SsnRecognizer(),
        SsnShapeRecognizer(),
        SsnPartialRecognizer(),
        NanpPhoneRecognizer(),
        RoutingNumberRecognizer(),
        RoutingNumberShapeRecognizer(),
        BankAccountRecognizer(),
        DriversLicenseRecognizer(),
        PrefixedDriversLicenseRecognizer(),
        PassportRecognizer(),
        GreenCardRecognizer(),
        NationalIdRecognizer(),
        EinRecognizer(),
        ItinRecognizer(),
        ItinShapeRecognizer(),
        StreetAddressRecognizer(),
    ]
