"""US-region recognizers."""
from __future__ import annotations

from ...recognizers.base import Recognizer
from .address import StreetAddressRecognizer
from .bank import BankAccountRecognizer, RoutingNumberRecognizer
from .drivers_license import (
    DriversLicenseRecognizer,
    PrefixedDriversLicenseRecognizer,
)
from .passport_ids import GreenCardRecognizer, NationalIdRecognizer, PassportRecognizer
from .phone import NanpPhoneRecognizer
from .ssn import SsnPartialRecognizer, SsnRecognizer
from .tax_id import EinRecognizer, ItinRecognizer


def build() -> list[Recognizer]:
    return [
        SsnRecognizer(),
        SsnPartialRecognizer(),
        NanpPhoneRecognizer(),
        RoutingNumberRecognizer(),
        BankAccountRecognizer(),
        DriversLicenseRecognizer(),
        PrefixedDriversLicenseRecognizer(),
        PassportRecognizer(),
        GreenCardRecognizer(),
        NationalIdRecognizer(),
        EinRecognizer(),
        ItinRecognizer(),
        StreetAddressRecognizer(),
    ]
