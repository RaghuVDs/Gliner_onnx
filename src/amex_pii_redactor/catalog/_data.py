"""The 85 Amex Sensitive Data Elements — single source of truth.

Pure data module: no IO, importable everywhere. Where the catalog lists a
split risk level ("P2 / P3") the more conservative (higher-risk) level is
recorded. SDE_45/SDE_55 are AXP Internal for Colleague/Organization personas
but AXP Restricted otherwise; the conservative Restricted is recorded.
"""
from __future__ import annotations

from .model import SDE, AxpClass, Category, Risk, SdeClass

_PII = Category.PII
_PCI = Category.PCI
_PAN = Category.PAN
_BAN = Category.BAN
_PIA = Category.PIA
_PWD = Category.PWD

_SECRET = AxpClass.SECRET
_RESTRICTED = AxpClass.RESTRICTED

_P1, _P2, _P3 = Risk.P1, Risk.P2, Risk.P3
_PRI = SdeClass.PRIMARY
_AFF = SdeClass.AFFILIATED
_SEC = SdeClass.SECONDARY


def _sde(
    num: int,
    name: str,
    mask: str,
    cats: tuple[Category, ...],
    axp: AxpClass,
    risk: Risk,
    cls: SdeClass,
    detectable: bool = False,
) -> SDE:
    return SDE(
        sde_id=f"SDE_{num:02d}",
        name=name,
        mask=mask,
        categories=cats,
        axp_classification=axp,
        risk=risk,
        sde_classification=cls,
        detectable=detectable,
    )


ALL_SDES: tuple[SDE, ...] = (
    _sde(1, "Account number (Full/Partial/Scrambled) - AMEX", "AMEX_ACCOUNT_NUMBER",
         (_PII, _PCI, _PAN), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(2, "Account number (Full/Partial/Scrambled) - other non-payment Institutions",
         "BANK_ACCOUNT_NUMBER", (_PII, _BAN), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(3, "Account number (Full/Partial/Scrambled) - other Payment Institutions",
         "PAYMENT_CARD_NUMBER", (_PII, _PCI, _PAN), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(4, "Challenge/Security question and/or answers", "SECURITY_QA",
         (_PWD,), _SECRET, _P1, _PRI, detectable=True),
    _sde(5, "Drivers license number", "DRIVERS_LICENSE",
         (_PII,), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(6, "Green/Alien resident card number", "GREEN_CARD_NUMBER",
         (_PII,), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(7, "National ID", "NATIONAL_ID", (_PII,), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(8, "Passport number", "PASSPORT_NUMBER",
         (_PII,), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(9, "PIN/pass code/password", "PASSWORD", (_PWD,), _SECRET, _P1, _PRI, detectable=True),
    _sde(10, "Real-time/precise/geo-location information", "GEO_LOCATION",
         (_PII,), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(11, "Social Security Number (Full/Partial/Scrambled)", "SSN",
         (_PII,), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(12, "Track data", "TRACK_DATA", (_PII, _PCI), _RESTRICTED, _P1, _PRI, detectable=True),
    _sde(13, "Biometric information", "BIOMETRIC", (_PII,), _RESTRICTED, _P2, _AFF,
         detectable=True),
    _sde(14, "Childbearing or childbearing status", "CHILDBEARING_STATUS",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(15, "Children information (age/gender contact info etc.)", "CHILDREN_INFO",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(16, "Criminal record", "CRIMINAL_RECORD", (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(17, "Disability / Accommodation Status", "DISABILITY_STATUS",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(18, "Ethnicity or race", "ETHNICITY_RACE", (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(19, "Genetic information", "GENETIC_INFO", (_PII,), _RESTRICTED, _P2, _AFF),
    _sde(20, "Income", "INCOME", (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(21, "Legal judgements or proceedings", "LEGAL_PROCEEDINGS",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(22, "Nationality", "NATIONALITY", (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(23, "Online unique identifier (including cookies)", "ONLINE_IDENTIFIER",
         (_PIA,), _RESTRICTED, _P2, _AFF, detectable=True),
    _sde(24, "Political affiliations/opinions", "POLITICAL_AFFILIATION",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(25, "Protected Health Information (PHI)", "HEALTH_INFO",
         (_PII,), _RESTRICTED, _P2, _AFF, detectable=True),
    _sde(26, "Receipt of child support/alimony", "CHILD_SUPPORT",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(27, "Receipt of public assistance (welfare)", "PUBLIC_ASSISTANCE",
         (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(28, "Religion", "RELIGION", (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(29, "Sexual orientation", "SEXUAL_ORIENTATION", (_PIA,), _RESTRICTED, _P2, _AFF),
    _sde(30, "Age", "AGE", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(31, "Authorized agent/Program administration info", "AUTHORIZED_AGENT_INFO",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(32, "Band level", "BAND_LEVEL", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(33, "Card type (e.g. Emboss Code)/Service code", "CARD_TYPE",
         (_PCI,), _RESTRICTED, _P3, _SEC),
    _sde(34, "Charitable contribution ROC data", "CHARITABLE_CONTRIBUTION",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(35, "Credit card expiration date", "CARD_EXPIRATION_DATE",
         (_PCI,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(36, "Credit card security code", "CARD_SECURITY_CODE",
         (_PCI, _PAN), _RESTRICTED, _P2, _SEC, detectable=True),
    _sde(37, "Customer purchase/transaction data", "TRANSACTION_DATA",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(38, "Customer service record", "CUSTOMER_SERVICE_RECORD",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(39, "Customer status", "CUSTOMER_STATUS", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(40, "Date of birth", "DATE_OF_BIRTH", (_PIA,), _RESTRICTED, _P3, _SEC,
         detectable=True),
    _sde(41, "Device/app data", "DEVICE_DATA", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(42, "Diversity data", "DIVERSITY_DATA", (_PIA,), _RESTRICTED, _P2, _SEC),
    _sde(43, "Education level", "EDUCATION_LEVEL", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(44, "Educational or professional affiliations", "PROFESSIONAL_AFFILIATION",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(45, "Email address", "EMAIL_ADDRESS", (_PII,), _RESTRICTED, _P3, _SEC,
         detectable=True),
    _sde(46, "Emergency contact information", "EMERGENCY_CONTACT",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(47, "Employee badge/profile photo", "EMPLOYEE_BADGE", (_PII,), _RESTRICTED, _P3, _SEC),
    _sde(48, "Employee ID/Customer Employment ID", "EMPLOYEE_ID",
         (_PIA,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(49, "Employer name", "EMPLOYER_NAME", (_PIA,), _RESTRICTED, _P3, _SEC,
         detectable=True),
    _sde(50, "Employment history or status", "EMPLOYMENT_HISTORY",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(51, "Family with children indicator", "FAMILY_CHILDREN_INDICATOR",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(52, "FICO score or credit scoring results", "CREDIT_SCORE",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(53, "Gender", "GENDER", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(54, "High value card member indicator", "HIGH_VALUE_INDICATOR",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(55, "Individual's name (last + first name/initial)", "PERSON_NAME",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(56, "Insurance policies", "INSURANCE_POLICY", (_PIA,), _RESTRICTED, _P3, _SEC,
         detectable=True),
    _sde(57, "IP Address", "IP_ADDRESS", (_PIA,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(58, "Leave of absence type", "LEAVE_TYPE", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(59, "Marital or familial status", "MARITAL_STATUS", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(60, "Marketing and privacy preferences (e.g. DNC)", "MARKETING_PREFERENCES",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(61, "Membership or trade unions", "UNION_MEMBERSHIP", (_PIA,), _RESTRICTED, _P2, _SEC),
    _sde(62, "Membership Reward (MR) number", "MEMBERSHIP_REWARD_NUMBER",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(63, "Mortgage or other loan information", "LOAN_INFO", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(64, "Mother's maiden name", "MOTHERS_MAIDEN_NAME",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(65, "Non-driver's ID", "NON_DRIVER_ID", (_PII,), _RESTRICTED, _P3, _SEC),
    _sde(66, "Occupation", "OCCUPATION", (_PIA,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(67, "Opinions captured", "OPINIONS", (_PIA,), _RESTRICTED, _P2, _SEC),
    _sde(68, "Partner account number (including FF number)", "PARTNER_ACCOUNT_NUMBER",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(69, "Payment history", "PAYMENT_HISTORY", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(70, "Performance rating", "PERFORMANCE_RATING", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(71, "Personal directory data", "PERSONAL_DIRECTORY", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(72, "Photograph", "PHOTOGRAPH", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(73, "Proprietary predictive credit score algorithms & IP", "CREDIT_ALGORITHM",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(74, "Records of Charge (ROC) for FS/Govt/Healthcare", "RECORD_OF_CHARGE",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(75, "Retirement date", "RETIREMENT_DATE", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(76, "Separation date", "SEPARATION_DATE", (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(77, "Social media profile", "SOCIAL_MEDIA_PROFILE",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(78, "Sole trader/proprietor business data", "SOLE_TRADER_BUSINESS_DATA",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    _sde(79, "Sole trader/proprietor demographic data", "SOLE_TRADER_DEMOGRAPHICS",
         (_PIA,), _RESTRICTED, _P3, _SEC),
    # Catalog note: zip-code/PO-Box-only addresses may drop to P3; the full
    # street address default of P2 is recorded (conservative).
    _sde(80, "Street Address", "STREET_ADDRESS", (_PII,), _RESTRICTED, _P2, _SEC,
         detectable=True),
    _sde(81, "Tax ID number", "TAX_ID", (_PIA,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(82, "Telephone/personal cellular/fax number", "PHONE_NUMBER",
         (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(83, "Ticket number or travel record locator", "TRAVEL_RECORD_LOCATOR",
         (_PIA,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(84, "Reference Identifier (Merchant ID/Token/GUID/PAR)", "REFERENCE_IDENTIFIER",
         (_PIA,), _RESTRICTED, _P3, _SEC, detectable=True),
    _sde(85, "Username", "USERNAME", (_PII,), _RESTRICTED, _P3, _SEC, detectable=True),
)
