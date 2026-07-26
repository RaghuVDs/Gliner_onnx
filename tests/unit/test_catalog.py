"""Registry integrity tests for the 85-SDE catalog."""
from __future__ import annotations

import pytest

from amex_pii_redactor.catalog import (
    SDE_REGISTRY,
    AxpClass,
    Category,
    Risk,
    SdeClass,
    all_sdes,
    detectable_sdes,
    get_sde,
)


def test_exactly_85_sdes():
    assert len(all_sdes()) == 85
    assert len(SDE_REGISTRY) == 85


def test_ids_sequential_and_formatted():
    ids = [s.sde_id for s in all_sdes()]
    assert ids == [f"SDE_{i:02d}" for i in range(1, 86)]


def test_masks_unique_and_upper_snake():
    masks = [s.mask for s in all_sdes()]
    assert len(set(masks)) == 85
    for m in masks:
        assert m.isidentifier() and m.isupper(), m


def test_every_field_is_valid_enum():
    for s in all_sdes():
        assert s.categories, s.sde_id
        for c in s.categories:
            assert isinstance(c, Category)
        assert isinstance(s.axp_classification, AxpClass)
        assert isinstance(s.risk, Risk)
        assert isinstance(s.sde_classification, SdeClass)
        assert isinstance(s.detectable, bool)


def test_risk_ordering_p1_highest():
    assert Risk.P1 < Risk.P2 < Risk.P3


def test_known_anchor_entries():
    ssn = get_sde("SDE_11")
    assert ssn.mask == "SSN"
    assert ssn.risk is Risk.P1
    assert ssn.sde_classification is SdeClass.PRIMARY
    assert Category.PII in ssn.categories

    amex = get_sde("SDE_01")
    assert amex.mask == "AMEX_ACCOUNT_NUMBER"
    assert set(amex.categories) == {Category.PII, Category.PCI, Category.PAN}

    pwd = get_sde("SDE_09")
    assert pwd.axp_classification is AxpClass.SECRET
    assert Category.PWD in pwd.categories

    email = get_sde("SDE_45")
    assert email.mask == "EMAIL_ADDRESS"
    assert email.detectable


def test_primary_affiliated_secondary_partition():
    for s in all_sdes():
        num = int(s.sde_id.split("_")[1])
        if num <= 12:
            assert s.sde_classification is SdeClass.PRIMARY, s.sde_id
            assert s.risk is Risk.P1, s.sde_id
        elif num <= 29:
            assert s.sde_classification is SdeClass.AFFILIATED, s.sde_id
            assert s.risk is Risk.P2, s.sde_id
        else:
            assert s.sde_classification is SdeClass.SECONDARY, s.sde_id
            assert s.risk in (Risk.P2, Risk.P3), s.sde_id


def test_detectable_scope():
    ids = {s.sde_id for s in detectable_sdes()}
    # v1 scope: every structured identifier + ML-detectable entity
    expected = {
        "SDE_01", "SDE_02", "SDE_03", "SDE_04", "SDE_05", "SDE_06", "SDE_07",
        "SDE_08", "SDE_09", "SDE_10", "SDE_11", "SDE_12", "SDE_13", "SDE_23",
        "SDE_25", "SDE_35", "SDE_36", "SDE_40", "SDE_45", "SDE_46", "SDE_48",
        "SDE_49", "SDE_55", "SDE_56", "SDE_57", "SDE_62", "SDE_64", "SDE_66",
        "SDE_68", "SDE_77", "SDE_80", "SDE_81", "SDE_82", "SDE_83", "SDE_84",
        "SDE_85",
    }
    assert ids == expected


def test_registry_is_readonly():
    with pytest.raises(TypeError):
        SDE_REGISTRY["SDE_86"] = get_sde("SDE_11")  # type: ignore[index]


def test_get_sde_unknown_raises():
    with pytest.raises(KeyError):
        get_sde("SDE_99")
