"""SDE registry: validated lookup over the 85-element catalog."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from ._data import ALL_SDES
from .model import SDE


def _build_registry() -> Mapping[str, SDE]:
    reg: dict[str, SDE] = {}
    masks: set[str] = set()
    for sde in ALL_SDES:
        if sde.sde_id in reg:
            raise ValueError(f"duplicate sde_id {sde.sde_id}")
        if sde.mask in masks:
            raise ValueError(f"duplicate mask {sde.mask} ({sde.sde_id})")
        if not sde.mask.isidentifier() or not sde.mask.isupper():
            raise ValueError(f"mask must be UPPER_SNAKE: {sde.mask} ({sde.sde_id})")
        masks.add(sde.mask)
        reg[sde.sde_id] = sde
    return MappingProxyType(reg)


SDE_REGISTRY: Mapping[str, SDE] = _build_registry()


def get_sde(sde_id: str) -> SDE:
    """Return the SDE for ``sde_id`` (e.g. ``"SDE_11"``). Raises KeyError."""
    return SDE_REGISTRY[sde_id]


def all_sdes() -> tuple[SDE, ...]:
    """All 85 catalog entries in SDE-number order."""
    return ALL_SDES


def detectable_sdes() -> tuple[SDE, ...]:
    """The subset of SDEs targeted by v1 free-text detection."""
    return tuple(s for s in ALL_SDES if s.detectable)
