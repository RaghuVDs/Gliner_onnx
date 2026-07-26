# SDE Catalog

Generated from `amex_pii_redactor.catalog` — do not edit by hand
(`python scripts/gen_sde_catalog_doc.py` regenerates).

`Detect` marks the v1 free-text detection scope. `Mask` is the token rendered
into redacted output via the mask template (default `<{mask}>`). Where the
source catalog lists a split risk ("P2 / P3") the conservative level is
recorded; SDE_45/SDE_55 record AXP Restricted (the non-Colleague persona).

| SDE | Name | Categories | AXP Class | Risk | Classification | Detect | Mask |
|-----|------|------------|-----------|------|----------------|--------|------|
| SDE_01 | Account number (Full/Partial/Scrambled) - AMEX | PII, PCI, PAN | AXP Restricted | P1 | Primary | yes | `AMEX_ACCOUNT_NUMBER` |
| SDE_02 | Account number (Full/Partial/Scrambled) - other non-payment Institutions | PII, BAN | AXP Restricted | P1 | Primary | yes | `BANK_ACCOUNT_NUMBER` |
| SDE_03 | Account number (Full/Partial/Scrambled) - other Payment Institutions | PII, PCI, PAN | AXP Restricted | P1 | Primary | yes | `PAYMENT_CARD_NUMBER` |
| SDE_04 | Challenge/Security question and/or answers | PWD | AXP Secret | P1 | Primary | yes | `SECURITY_QA` |
| SDE_05 | Drivers license number | PII | AXP Restricted | P1 | Primary | yes | `DRIVERS_LICENSE` |
| SDE_06 | Green/Alien resident card number | PII | AXP Restricted | P1 | Primary | yes | `GREEN_CARD_NUMBER` |
| SDE_07 | National ID | PII | AXP Restricted | P1 | Primary | yes | `NATIONAL_ID` |
| SDE_08 | Passport number | PII | AXP Restricted | P1 | Primary | yes | `PASSPORT_NUMBER` |
| SDE_09 | PIN/pass code/password | PWD | AXP Secret | P1 | Primary | yes | `PASSWORD` |
| SDE_10 | Real-time/precise/geo-location information | PII | AXP Restricted | P1 | Primary | yes | `GEO_LOCATION` |
| SDE_11 | Social Security Number (Full/Partial/Scrambled) | PII | AXP Restricted | P1 | Primary | yes | `SSN` |
| SDE_12 | Track data | PII, PCI | AXP Restricted | P1 | Primary | yes | `TRACK_DATA` |
| SDE_13 | Biometric information | PII | AXP Restricted | P2 | Affiliated | yes | `BIOMETRIC` |
| SDE_14 | Childbearing or childbearing status | PIA | AXP Restricted | P2 | Affiliated |  | `CHILDBEARING_STATUS` |
| SDE_15 | Children information (age/gender contact info etc.) | PIA | AXP Restricted | P2 | Affiliated |  | `CHILDREN_INFO` |
| SDE_16 | Criminal record | PIA | AXP Restricted | P2 | Affiliated |  | `CRIMINAL_RECORD` |
| SDE_17 | Disability / Accommodation Status | PIA | AXP Restricted | P2 | Affiliated |  | `DISABILITY_STATUS` |
| SDE_18 | Ethnicity or race | PIA | AXP Restricted | P2 | Affiliated |  | `ETHNICITY_RACE` |
| SDE_19 | Genetic information | PII | AXP Restricted | P2 | Affiliated |  | `GENETIC_INFO` |
| SDE_20 | Income | PIA | AXP Restricted | P2 | Affiliated |  | `INCOME` |
| SDE_21 | Legal judgements or proceedings | PIA | AXP Restricted | P2 | Affiliated |  | `LEGAL_PROCEEDINGS` |
| SDE_22 | Nationality | PIA | AXP Restricted | P2 | Affiliated |  | `NATIONALITY` |
| SDE_23 | Online unique identifier (including cookies) | PIA | AXP Restricted | P2 | Affiliated | yes | `ONLINE_IDENTIFIER` |
| SDE_24 | Political affiliations/opinions | PIA | AXP Restricted | P2 | Affiliated |  | `POLITICAL_AFFILIATION` |
| SDE_25 | Protected Health Information (PHI) | PII | AXP Restricted | P2 | Affiliated | yes | `HEALTH_INFO` |
| SDE_26 | Receipt of child support/alimony | PIA | AXP Restricted | P2 | Affiliated |  | `CHILD_SUPPORT` |
| SDE_27 | Receipt of public assistance (welfare) | PIA | AXP Restricted | P2 | Affiliated |  | `PUBLIC_ASSISTANCE` |
| SDE_28 | Religion | PIA | AXP Restricted | P2 | Affiliated |  | `RELIGION` |
| SDE_29 | Sexual orientation | PIA | AXP Restricted | P2 | Affiliated |  | `SEXUAL_ORIENTATION` |
| SDE_30 | Age | PIA | AXP Restricted | P3 | Secondary |  | `AGE` |
| SDE_31 | Authorized agent/Program administration info | PIA | AXP Restricted | P3 | Secondary |  | `AUTHORIZED_AGENT_INFO` |
| SDE_32 | Band level | PIA | AXP Restricted | P3 | Secondary |  | `BAND_LEVEL` |
| SDE_33 | Card type (e.g. Emboss Code)/Service code | PCI | AXP Restricted | P3 | Secondary |  | `CARD_TYPE` |
| SDE_34 | Charitable contribution ROC data | PIA | AXP Restricted | P3 | Secondary |  | `CHARITABLE_CONTRIBUTION` |
| SDE_35 | Credit card expiration date | PCI | AXP Restricted | P3 | Secondary | yes | `CARD_EXPIRATION_DATE` |
| SDE_36 | Credit card security code | PCI, PAN | AXP Restricted | P2 | Secondary | yes | `CARD_SECURITY_CODE` |
| SDE_37 | Customer purchase/transaction data | PIA | AXP Restricted | P3 | Secondary |  | `TRANSACTION_DATA` |
| SDE_38 | Customer service record | PIA | AXP Restricted | P3 | Secondary |  | `CUSTOMER_SERVICE_RECORD` |
| SDE_39 | Customer status | PIA | AXP Restricted | P3 | Secondary |  | `CUSTOMER_STATUS` |
| SDE_40 | Date of birth | PIA | AXP Restricted | P3 | Secondary | yes | `DATE_OF_BIRTH` |
| SDE_41 | Device/app data | PIA | AXP Restricted | P3 | Secondary |  | `DEVICE_DATA` |
| SDE_42 | Diversity data | PIA | AXP Restricted | P2 | Secondary |  | `DIVERSITY_DATA` |
| SDE_43 | Education level | PIA | AXP Restricted | P3 | Secondary |  | `EDUCATION_LEVEL` |
| SDE_44 | Educational or professional affiliations | PIA | AXP Restricted | P3 | Secondary |  | `PROFESSIONAL_AFFILIATION` |
| SDE_45 | Email address | PII | AXP Restricted | P3 | Secondary | yes | `EMAIL_ADDRESS` |
| SDE_46 | Emergency contact information | PII | AXP Restricted | P3 | Secondary | yes | `EMERGENCY_CONTACT` |
| SDE_47 | Employee badge/profile photo | PII | AXP Restricted | P3 | Secondary |  | `EMPLOYEE_BADGE` |
| SDE_48 | Employee ID/Customer Employment ID | PIA | AXP Restricted | P3 | Secondary | yes | `EMPLOYEE_ID` |
| SDE_49 | Employer name | PIA | AXP Restricted | P3 | Secondary | yes | `EMPLOYER_NAME` |
| SDE_50 | Employment history or status | PIA | AXP Restricted | P3 | Secondary |  | `EMPLOYMENT_HISTORY` |
| SDE_51 | Family with children indicator | PIA | AXP Restricted | P3 | Secondary |  | `FAMILY_CHILDREN_INDICATOR` |
| SDE_52 | FICO score or credit scoring results | PIA | AXP Restricted | P3 | Secondary |  | `CREDIT_SCORE` |
| SDE_53 | Gender | PIA | AXP Restricted | P3 | Secondary |  | `GENDER` |
| SDE_54 | High value card member indicator | PIA | AXP Restricted | P3 | Secondary |  | `HIGH_VALUE_INDICATOR` |
| SDE_55 | Individual's name (last + first name/initial) | PII | AXP Restricted | P3 | Secondary | yes | `PERSON_NAME` |
| SDE_56 | Insurance policies | PIA | AXP Restricted | P3 | Secondary | yes | `INSURANCE_POLICY` |
| SDE_57 | IP Address | PIA | AXP Restricted | P3 | Secondary | yes | `IP_ADDRESS` |
| SDE_58 | Leave of absence type | PIA | AXP Restricted | P3 | Secondary |  | `LEAVE_TYPE` |
| SDE_59 | Marital or familial status | PIA | AXP Restricted | P3 | Secondary |  | `MARITAL_STATUS` |
| SDE_60 | Marketing and privacy preferences (e.g. DNC) | PIA | AXP Restricted | P3 | Secondary |  | `MARKETING_PREFERENCES` |
| SDE_61 | Membership or trade unions | PIA | AXP Restricted | P2 | Secondary |  | `UNION_MEMBERSHIP` |
| SDE_62 | Membership Reward (MR) number | PII | AXP Restricted | P3 | Secondary | yes | `MEMBERSHIP_REWARD_NUMBER` |
| SDE_63 | Mortgage or other loan information | PIA | AXP Restricted | P3 | Secondary |  | `LOAN_INFO` |
| SDE_64 | Mother's maiden name | PII | AXP Restricted | P3 | Secondary | yes | `MOTHERS_MAIDEN_NAME` |
| SDE_65 | Non-driver's ID | PII | AXP Restricted | P3 | Secondary |  | `NON_DRIVER_ID` |
| SDE_66 | Occupation | PIA | AXP Restricted | P3 | Secondary | yes | `OCCUPATION` |
| SDE_67 | Opinions captured | PIA | AXP Restricted | P2 | Secondary |  | `OPINIONS` |
| SDE_68 | Partner account number (including FF number) | PII | AXP Restricted | P3 | Secondary | yes | `PARTNER_ACCOUNT_NUMBER` |
| SDE_69 | Payment history | PIA | AXP Restricted | P3 | Secondary |  | `PAYMENT_HISTORY` |
| SDE_70 | Performance rating | PIA | AXP Restricted | P3 | Secondary |  | `PERFORMANCE_RATING` |
| SDE_71 | Personal directory data | PIA | AXP Restricted | P3 | Secondary |  | `PERSONAL_DIRECTORY` |
| SDE_72 | Photograph | PIA | AXP Restricted | P3 | Secondary |  | `PHOTOGRAPH` |
| SDE_73 | Proprietary predictive credit score algorithms & IP | PIA | AXP Restricted | P3 | Secondary |  | `CREDIT_ALGORITHM` |
| SDE_74 | Records of Charge (ROC) for FS/Govt/Healthcare | PIA | AXP Restricted | P3 | Secondary |  | `RECORD_OF_CHARGE` |
| SDE_75 | Retirement date | PIA | AXP Restricted | P3 | Secondary |  | `RETIREMENT_DATE` |
| SDE_76 | Separation date | PIA | AXP Restricted | P3 | Secondary |  | `SEPARATION_DATE` |
| SDE_77 | Social media profile | PII | AXP Restricted | P3 | Secondary | yes | `SOCIAL_MEDIA_PROFILE` |
| SDE_78 | Sole trader/proprietor business data | PIA | AXP Restricted | P3 | Secondary |  | `SOLE_TRADER_BUSINESS_DATA` |
| SDE_79 | Sole trader/proprietor demographic data | PIA | AXP Restricted | P3 | Secondary |  | `SOLE_TRADER_DEMOGRAPHICS` |
| SDE_80 | Street Address | PII | AXP Restricted | P2 | Secondary | yes | `STREET_ADDRESS` |
| SDE_81 | Tax ID number | PIA | AXP Restricted | P3 | Secondary | yes | `TAX_ID` |
| SDE_82 | Telephone/personal cellular/fax number | PII | AXP Restricted | P3 | Secondary | yes | `PHONE_NUMBER` |
| SDE_83 | Ticket number or travel record locator | PIA | AXP Restricted | P3 | Secondary | yes | `TRAVEL_RECORD_LOCATOR` |
| SDE_84 | Reference Identifier (Merchant ID/Token/GUID/PAR) | PIA | AXP Restricted | P3 | Secondary | yes | `REFERENCE_IDENTIFIER` |
| SDE_85 | Username | PII | AXP Restricted | P3 | Secondary | yes | `USERNAME` |
