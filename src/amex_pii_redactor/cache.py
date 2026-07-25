"""Content-addressed result caching: not scanning the same text twice.

## What is cached, and what deliberately is not

Only whole ``analyze``/``redact`` calls, keyed on everything that can change
their answer: the text, the ambient context, and a fingerprint of the config.
That key makes a hit **provably** the same answer the scan would have
produced, because ``analyze`` is a pure function of exactly those three things.

The tempting cache — one entry per *cell* of a spreadsheet, so that the
thousandth ``settled`` costs nothing — is not here, and `docs/performance.md`
records the measurement that rejected it. In short: `adapters.driver` packs a
whole batch into one string precisely so that neighbouring cells can act as
each other's context, and the model scores a span against the entire window it
lands in. Removing duplicate cells re-cuts those windows, and re-cutting
windows moves borderline scores across the threshold in both directions. On a
300-row document it left 444 characters of PII in the clear that the uncached
scan redacted.

So the cache sits where a call is already independent of its neighbours, and
nowhere else.

## Off unless asked for

``RedactorConfig.result_cache`` is 0 by default. A redactor that silently
retains the last N documents' findings has a different memory profile from one
that does not, and a long-running service should opt into that rather than
discover it. It is also pure overhead on the packed adapter path, where two
batches are never byte-identical.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from hashlib import blake2b
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import RedactorConfig
    from .recognizers.base import AmbientContext
    from .result import Finding

#: 256 bits. The key is a digest rather than the text itself so that one entry
#: costs the same whether it addresses a cell or a 200 KB document; at this
#: width a collision — which would serve one document's findings for another —
#: is far below the machine's own error rate.
_DIGEST_SIZE = 32

#: Lookups before the cache decides whether it is paying for itself.
#: Large enough that a column of 30 distinct names is warm long before it
#: (`tests/benchmarks/cache_bench.py` measures 62% inside the first 1 000 rows
#: of the tabular workload), small enough that a workload with no repetition at
#: all pays the overhead for 0.2% of its run instead of all of it.
_PROBE_LOOKUPS = 8192

#: Hit rate below which caching is a net loss. Measured, not chosen: on the
#: all-distinct worst case a lookup costs 4.5 us against a 38.9 us scan, so
#: break-even is 11.6%. The floor sits just above it, and a workload that
#: benefits at all clears it by a wide margin — the tabular case runs 77.7%.
_MIN_HIT_RATE = 0.15


def _canonical(value: object) -> str:
    """A stable string for any config value, order-independent for containers.

    The type name is included because ``1``, ``1.0`` and ``True`` share a
    ``repr`` under some spellings, and two configs that differ only in the type
    of a threshold must not share a cache entry.
    """
    if isinstance(value, Mapping):
        return "{" + ",".join(
            f"{_canonical(k)}:{_canonical(v)}" for k, v in sorted(value.items())
        ) + "}"
    if isinstance(value, (frozenset, set)):
        return "s{" + ",".join(sorted(_canonical(v) for v in value)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    if is_dataclass(value) and not isinstance(value, type):
        inner = ",".join(
            f"{f.name}={_canonical(getattr(value, f.name))}"
            for f in sorted(fields(value), key=lambda f: f.name)
        )
        return f"{type(value).__name__}({inner})"
    return f"{type(value).__name__}:{value!r}"


def config_fingerprint(config: RedactorConfig) -> bytes:
    """Digest every field of ``config``, so a new field cannot be forgotten.

    Derived from ``dataclasses.fields`` rather than a hand-written list of the
    settings that "matter". A hand-written list is one merge away from missing
    a new threshold, and the failure mode is a stale finding served under a
    config that would have rejected it. Fields that provably cannot change a
    finding (``cores``, ``model_cache_dir``) are included anyway: the cost of
    over-invalidating is a cache miss, and the cost of under-invalidating is a
    wrong answer.

    The contract this rests on is that ``RedactorConfig`` is frozen. Mutating a
    dict *handed to* one — ``per_label_thresholds`` — after the redactor is
    built is caller error, and this fingerprint (computed once) will not see it,
    exactly as the engine's precomputed per-SDE policy will not.
    """
    h = blake2b(digest_size=_DIGEST_SIZE)
    for f in sorted(fields(config), key=lambda f: f.name):
        _feed(h, f.name.encode("utf-8"))
        _feed(h, _canonical(getattr(config, f.name)).encode("utf-8"))
    return h.digest()


def _feed(h, blob: bytes) -> None:
    """Length-prefix every component so no two key parts can run together.

    Without this, text ``"ab"`` with no ambient context and text ``"a"`` with
    ambient ``"b"`` would hash identically.
    """
    h.update(len(blob).to_bytes(8, "big"))
    h.update(blob)


def make_key(text: str, ambient: AmbientContext, fingerprint: bytes) -> bytes:
    """The cache key for one ``analyze`` call.

    ``ambient`` is part of the key and not an afterthought: the same digits are
    a routing number under a column called ``routing_number`` and nothing at all
    under one called ``qty``. Both bounds and blobs are hashed, because
    ``AmbientContext.for_span`` consults both.

    ``surrogatepass`` rather than ``strict``: text decoded with
    ``errors="surrogateescape"`` carries lone surrogates, and a cache must not
    be the thing that raises on a document the scanner would have handled.
    """
    h = blake2b(digest_size=_DIGEST_SIZE)
    _feed(h, fingerprint)
    _feed(h, text.encode("utf-8", "surrogatepass"))
    for (lo, hi), blob in zip(ambient.bounds, ambient.texts):
        _feed(h, f"{lo}:{hi}".encode())
        _feed(h, blob.encode("utf-8", "surrogatepass"))
    return h.digest()


class FindingCache:
    """A bounded LRU from call key to that call's resolved findings.

    ``functools.lru_cache`` is not usable here for two reasons: it would key on
    the ``RedactorConfig`` object and retain it forever, and it offers no way to
    drop the entries when the config changes. An ``OrderedDict`` gives eviction
    and an explicit ``clear`` in about twenty lines.

    Thread-safe. The lock covers the dict, **not** the scan: two threads that
    miss the same key both compute it, and that is deliberate — holding a lock
    across inference would serialize the engine, and the second computation
    returns the same answer as the first because ``analyze`` is pure.

    **It switches itself off when it is not earning its keep.** A workload of
    entirely distinct values — 50 000 rows of unique identifiers — would
    otherwise pay a hash and an eviction per call and retain tens of megabytes
    to serve nothing. After :data:`_PROBE_LOOKUPS` the hit rate decides, and a
    cache that is losing drops its entries and stops. Disabling can only cost
    time, never change an answer, which is what makes an automatic decision
    acceptable here at all. :meth:`clear` re-arms it.
    """

    __slots__ = (
        "_capacity",
        "_enabled",
        "_entries",
        "_hits",
        "_lock",
        "_misses",
        "_probed",
    )

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"cache capacity must be >= 1, got {capacity}")
        self._capacity = capacity
        self._entries: OrderedDict[bytes, tuple[Finding, ...]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._enabled = True
        self._probed = False

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def enabled(self) -> bool:
        """False once the probe found the hit rate below the break-even floor.

        Deliberately **not** locked. It is read once per ``analyze`` call to
        decide whether to build a key at all, and taking the lock for a bool
        would put the cache's own overhead back into the path it just switched
        itself off to avoid. A bool is written atomically under the GIL, and the
        worst a stale read can do is compute one key that is then discarded, or
        skip one store — neither of which changes an answer.
        """
        return self._enabled

    def get(self, key: bytes) -> tuple[Finding, ...] | None:
        with self._lock:
            if not self._enabled:
                return None
            hit = self._entries.get(key)
            if hit is None:
                self._misses += 1
            else:
                self._entries.move_to_end(key)
                self._hits += 1
            self._probe()
            return hit

    def _probe(self) -> None:
        """Decide once, on the lookups seen so far, whether to keep going."""
        if self._probed:
            return
        total = self._hits + self._misses
        if total < _PROBE_LOOKUPS:
            return
        self._probed = True
        if self._hits / total < _MIN_HIT_RATE:
            self._enabled = False
            self._entries.clear()

    def put(self, key: bytes, findings: tuple[Finding, ...]) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._entries[key] = findings
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._enabled = True
            self._probed = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                size=len(self._entries),
                capacity=self._capacity,
                enabled=self._enabled,
            )


class CacheStats(tuple):
    """Hits, misses, size, capacity and whether the cache is still on.

    Reported rather than inferred. ``enabled`` is False when the probe found
    the workload had too little repetition to pay for the lookup, which is a
    thing an operator should be able to see rather than deduce from a flat
    hit rate.
    """

    __slots__ = ()

    def __new__(
        cls, hits: int, misses: int, size: int, capacity: int, enabled: bool = True
    ):
        return super().__new__(cls, (hits, misses, size, capacity, enabled))

    @property
    def hits(self) -> int:
        return self[0]

    @property
    def misses(self) -> int:
        return self[1]

    @property
    def size(self) -> int:
        return self[2]

    @property
    def capacity(self) -> int:
        return self[3]

    @property
    def enabled(self) -> bool:
        return self[4]

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups served from the cache; 0.0 when never asked."""
        total = self[0] + self[1]
        return self[0] / total if total else 0.0

    def __repr__(self) -> str:
        return (
            f"CacheStats(hits={self.hits}, misses={self.misses}, "
            f"size={self.size}, capacity={self.capacity}, "
            f"hit_rate={self.hit_rate:.3f}, enabled={self.enabled})"
        )
