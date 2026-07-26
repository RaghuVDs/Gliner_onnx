"""Data model for the Amex Sensitive Data Element (SDE) catalog."""
from __future__ import annotations

import enum
from dataclasses import dataclass


class Category(str, enum.Enum):
    """SDE category acronyms."""

    PII = "PII"  # Personally Identifiable Information
    PCI = "PCI"  # Payment Card Industry
    PAN = "PAN"  # Primary Account Number
    BAN = "BAN"  # Bank Account Number
    PIA = "PIA"  # Personally Identifiable Attribute
    PWD = "PWD"  # PIN / Password / Passcode


class AxpClass(str, enum.Enum):
    """AXP data classification."""

    SECRET = "AXP Secret"
    INTERNAL = "AXP Internal"
    RESTRICTED = "AXP Restricted"


class Risk(enum.IntEnum):
    """Data privacy risk level. Lower value = higher risk (P1 highest)."""

    P1 = 1
    P2 = 2
    P3 = 3


class SdeClass(str, enum.Enum):
    """SDE classification."""

    PRIMARY = "Primary"
    AFFILIATED = "Affiliated"
    SECONDARY = "Secondary"


@dataclass(frozen=True, slots=True)
class SDE:
    """One Sensitive Data Element from the Amex catalog.

    ``mask`` is the stable UPPER_SNAKE token rendered into redacted output
    (via the configured mask template, default ``<{mask}>``). It is the only
    identifier that ever appears in redacted text.

    ``detectable`` marks the v1 free-text detection scope; the remaining
    entries ship as metadata only.
    """

    sde_id: str
    name: str
    mask: str
    categories: tuple[Category, ...]
    axp_classification: AxpClass
    risk: Risk
    sde_classification: SdeClass
    detectable: bool

    @property
    def identity_bearing(self) -> bool:
        """Whether this element names *the same thing* wherever it appears.

        Read off the catalog's own categories rather than listed anywhere, so a
        new element inherits the right answer from how it was classified.

        ``PIA`` is Personally Identifiable *Attribute* — a date of birth, an
        occupation, an employer. Many people share one, so a second occurrence
        of the same text is not the same fact about the same person. Every
        other category names a single entity: an account number, an address, a
        password, a person.

        This is what decides whether a value found once may be redacted
        everywhere else it occurs (see :mod:`amex_pii_redactor.propagate`).
        Getting it wrong in the permissive direction redacts the document
        instead of the data in it.
        """
        return any(c is not Category.PIA for c in self.categories)
