"""Deterministic synthetic replacement: the same value always gets the same fake.

`Sarah Jenkins` must be one consistent person across a document, or the
redacted text stops being readable as a narrative and a reviewer cannot tell
whether two mentions were the same customer. So the choice is a pure function
of the value:

    HMAC(key, sde_id || value) mod len(pool)

Keyed, so the mapping cannot be reproduced by anyone without the key — an
unkeyed hash over a pool of sixteen names is a lookup table anyone can build.
Per-SDE, so the same digits appearing as a card number and as a reference id do
not collapse to one fake.

**The pool is small and that is a disclosure.** With sixteen names, two
distinct people collide about 6% of the time in a document with three of them
and essentially always in a document with twenty. A surrogate is therefore a
*readable* redaction, not a *distinguishing* one: it does not promise that two
different fakes came from two different people, only that the same fake came
from the same input. Use `hash` or `encrypt` when distinctness matters.

**Some surrogates are re-detected, and which ones is not arbitrary.** Measured
per pool on the pattern path: SDE_01, SDE_03, SDE_11, SDE_45, SDE_57, SDE_80
and SDE_82 come back flagged on every entry, and SDE_05, SDE_08, SDE_35 and
SDE_81 never do. The split is the design showing through — where a fake is
invalid only in its *checksum*, the context-gated shape arm catches it, because
that arm exists so an instrument failing its own checksum still gets redacted;
where a fake is invalid in the value guard the shape arm itself uses (EIN
campus prefix 07, expiry month 13, a `ZZ` document series), both arms reject
it. Neither half is a defect here. `docs/redaction-types.md` has the table and
`test_which_surrogate_pools_survive_a_second_redaction_pass` pins it.
"""
from __future__ import annotations

from ..crypto import hmac_index
from ._pools import NO_POOL, POOLS

__all__ = ["NO_POOL", "POOLS", "has_pool", "surrogate"]


def has_pool(sde_id: str) -> bool:
    """Whether ``sde_id`` has a surrogate pool at all."""
    return sde_id in POOLS


def surrogate(key: bytes, sde_id: str, value: str) -> str | None:
    """The fake standing in for ``value``, or ``None`` if this SDE has no pool.

    ``None`` rather than an exception or an invented value: five detectable
    SDEs (see :data:`_pools.NO_POOL`) deliberately have no pool, and a run over
    a real document must not die halfway through because one password turned
    up. The caller renders the placeholder instead, which is a redaction either
    way.
    """
    pool = POOLS.get(sde_id)
    if pool is None:
        return None
    return pool[hmac_index(key, sde_id, value, modulus=len(pool))]
