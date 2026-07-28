"""Core budgeting: one user-facing number governs every parallelism knob.

`RedactorConfig.cores` is the whole story — it sets ONNX Runtime's thread count,
how many model windows run concurrently, and how many process-pool workers the
batch API spawns. Splitting those across independent settings (as v0.1 did with
`workers` and `intra_op_threads`) makes them trivially inconsistent, and
`intra_op_threads=0` silently meant "take every core on the machine".

Two measurements shape the allocation policy, both taken on a 24-core box with
a 197 MB quantized model, 127 windows of ~141 words:

*Threads per window buy very little.* One window costs 367/238/157/128/119 ms at
1/2/4/8/24 threads — a 3.1x speedup for 24x the threads. Aggregate throughput
under ``concurrency x threads <= N`` is maximised by maximising ``speedup/threads``,
which decreases monotonically. **One thread per window, many windows at once.**

*Concurrency saturates, then reverses.*

    concurrency   1     2     4     8    16    24
    wall       20.3s 11.1s  6.4s  4.9s  5.0s  5.4s
    per-window  160   174   203   306   635  1013 ms
    throughput  6.3  11.5  19.7  26.2  25.2  23.7 win/s

Past ~8 concurrent inferences the shared memory bus and L3 are saturated *at
that window size*: each window slows in proportion, so total throughput flattens
and then falls. Concurrency is therefore capped at a **saturation point**, not
at `cores`.

That cap depends on three things, none of which is a core count: the machine's
memory bus, the model's size, and **how much compute one window does against
them**. The third is easy to miss and this project did miss it — the table above
was taken at ~141-word windows, and under the shipping chunk configuration
(where the 464-token budget binds and windows run ~290 words) *this same box
knees at 16*. See `docs/performance.md`.

So :func:`calibrate_saturation` measures it where the library will actually run,
for the window size it will actually cut — a wider server may knee far higher, a
single-channel VM lower. It is never run implicitly: `DEFAULT_SATURATION` is
what an uncalibrated machine gets, and `RedactorConfig(saturation="auto")` is
what picks a measured value up. See :mod:`amex_pii_redactor.calibration` for the
ramp, the cache key and why auto-calibration on first use was rejected.

The cap is global to the process tree, not per process: three pool workers each
running eight windows would put 24 inferences on the same bus. `for_pool_worker`
divides the saturation allowance along with the cores.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

from .errors import ConfigError

#: Cores used when the caller does not say otherwise.
DEFAULT_CORES = 2

#: Cores never taken from the machine, so the OS and the calling application
#: keep one. This is what makes the ceiling ``cpu_count - 1``.
RESERVED_CORES = 1

#: Concurrent inferences before the memory bus saturates, and what an
#: uncalibrated machine gets.
#:
#: **A conservative floor, not this machine's knee.** 8 is what the reference
#: box measured at ~141-word windows; under the shipping chunk configuration
#: the same box measures **16** (`docs/performance.md`). It stays 8 because a
#: default that is too low costs unclaimed throughput on one machine, while one
#: raised to another machine's number oversubscribes every narrower bus — and
#: the honest fix for either is to measure, not to pick a better guess.
#:
#: :func:`calibrate_saturation` measures the real one for this machine, model
#: and window size; ``RedactorConfig(saturation="auto")`` uses it once it has
#: been measured. Neither happens on its own — see
#: :mod:`amex_pii_redactor.calibration`.
DEFAULT_SATURATION = 8


class CoreBudgetClamped(UserWarning):
    """A requested core count exceeded the machine ceiling and was reduced."""


_warned_clamp: set[tuple[int, int]] = set()


def _cgroup_quota() -> int | None:
    """Cores permitted by the cgroup CPU quota, if one is set."""
    # cgroup v2
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="ascii").split()
        if raw and raw[0] != "max":
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                return max(1, -(-quota // period))  # ceil
    except (OSError, ValueError, IndexError):
        pass
    # cgroup v1
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="ascii"))
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="ascii"))
        if quota > 0 and period > 0:
            return max(1, -(-quota // period))
    except (OSError, ValueError):
        pass
    return None


def detect_cpus() -> int:
    """Cores this process may actually use.

    Takes the minimum of every limit we can see. ``os.cpu_count()`` alone is
    wrong inside a container — it reports the *host's* cores, so a 2-core
    container would happily start 24 inference threads and thrash.
    """
    limits: list[int] = []
    sched = getattr(os, "sched_getaffinity", None)
    if sched is not None:
        try:
            limits.append(len(sched(0)))
        except OSError:
            pass
    quota = _cgroup_quota()
    if quota is not None:
        limits.append(quota)
    count = os.cpu_count()
    if count:
        limits.append(count)
    return max(1, min(limits)) if limits else 1


@dataclass(frozen=True, slots=True)
class CoreBudget:
    """A resolved allocation of cores across every parallel stage."""

    total: int
    """Cores this process tree may use (already clamped to the ceiling)."""
    ml_threads: int
    """ONNX ``intra_op_num_threads``. Always >= 1 — never 0/"all cores"."""
    ml_concurrency: int
    """Model windows evaluated at once, capped at the saturation point."""
    pool_workers: int
    """Process-pool workers for the batch API."""
    detected_cpus: int
    ceiling: int
    """``detected_cpus - RESERVED_CORES``; the most `cores` may ever be."""
    clamped: bool
    """True when the request was reduced to fit the ceiling."""
    latency_mode: bool
    saturation: int
    """Concurrent-inference allowance this budget may spend."""
    ml: bool = True
    """Whether the ML arm is active. When it is not, no stage is bound by the
    model's memory bandwidth, so every core goes to whole documents instead."""

    def __post_init__(self) -> None:
        if self.ml_threads < 1 or self.ml_concurrency < 1 or self.pool_workers < 1:
            raise ConfigError(f"core budget has a non-positive stage: {self}")
        if self.ml_concurrency * self.ml_threads > self.total:
            raise ConfigError(
                f"ml_concurrency({self.ml_concurrency}) * ml_threads({self.ml_threads}) "
                f"exceeds total({self.total})"
            )
        if self.total > self.ceiling:
            raise ConfigError(f"total({self.total}) exceeds ceiling({self.ceiling})")

    @classmethod
    def resolve(
        cls,
        requested: int | None = None,
        *,
        latency_mode: bool = False,
        cpus: int | None = None,
        saturation: int | None = None,
        ml: bool = True,
    ) -> CoreBudget:
        """Allocate `requested` cores (default 2) across the parallel stages."""
        want = DEFAULT_CORES if requested is None else int(requested)
        if want < 1:
            raise ConfigError(f"cores must be >= 1, got {want}")

        detected = detect_cpus() if cpus is None else max(1, int(cpus))
        ceiling = max(1, detected - RESERVED_CORES)
        total = min(want, ceiling)
        clamped = total < want
        if clamped:
            key = (want, ceiling)
            if key not in _warned_clamp:
                _warned_clamp.add(key)
                warnings.warn(
                    f"cores={want} exceeds this machine's ceiling of {ceiling} "
                    f"({detected} usable cores minus {RESERVED_CORES} reserved); "
                    f"using {total}.",
                    CoreBudgetClamped,
                    stacklevel=3,
                )

        sat = DEFAULT_SATURATION if saturation is None else max(1, int(saturation))

        if not ml:
            # No inference, no memory ceiling: pattern scanning is compute-bound
            # and scales with cores, so every core goes to a whole document.
            ml_threads, ml_concurrency = 1, 1
            pool_workers = total
        elif latency_mode:
            # One window at a time, all cores on it. Only worth it when the
            # document produces a single window: threads do help there
            # (238 ms vs 367 ms at two cores), just far less than concurrency.
            ml_threads, ml_concurrency = total, 1
            pool_workers = 1
        else:
            ml_threads, ml_concurrency = 1, min(total, sat)
            # Surplus cores go to whole documents in parallel — but the memory
            # ceiling is per machine, so more than `sat` workers cannot add
            # inference throughput either, only contention. Cores beyond that
            # are genuinely surplus for an ML-bound workload; see
            # `surplus_cores`.
            pool_workers = max(1, min(total // ml_concurrency, sat))
        return cls(
            total=total,
            ml_threads=ml_threads,
            ml_concurrency=ml_concurrency,
            pool_workers=pool_workers,
            detected_cpus=detected,
            ceiling=ceiling,
            clamped=clamped,
            latency_mode=latency_mode,
            saturation=sat,
            ml=ml,
        )

    def for_pool_worker(self) -> CoreBudget:
        """Budget for one spawned worker.

        Divides the saturation allowance as well as the cores: the memory
        ceiling belongs to the machine, so N workers each running the full
        concurrency would put N x concurrency inferences on one bus.
        """
        share = max(1, self.total // self.pool_workers)
        inner = CoreBudget.resolve(
            share,
            latency_mode=self.latency_mode,
            cpus=self.detected_cpus,
            saturation=max(1, self.saturation // self.pool_workers),
            ml=self.ml,
        )
        # A worker never spawns workers of its own.
        return replace(inner, pool_workers=1)

    @property
    def tree_concurrency(self) -> int:
        """Inferences in flight across the whole process tree at peak."""
        if not self.ml:
            return 0
        return self.pool_workers * self.for_pool_worker().ml_concurrency

    @property
    def surplus_cores(self) -> int:
        """Cores the budget cannot usefully spend on inference.

        Non-zero only on large machines: the model's memory bandwidth ceiling
        caps useful concurrency, so past it extra cores buy nothing for an
        ML-bound workload no matter how they are arranged.
        """
        return max(0, self.total - self.pool_workers * self.ml_threads * self.ml_concurrency)

    def env(self) -> dict[str, str]:
        """Environment for a spawned worker, applied *before* onnxruntime loads."""
        per = self.for_pool_worker()
        return {
            "OMP_NUM_THREADS": str(per.ml_threads),
            "MKL_NUM_THREADS": str(per.ml_threads),
            "OPENBLAS_NUM_THREADS": str(per.ml_threads),
        }

    def describe(self) -> str:
        """One-line human summary, for logs and the report header."""
        return (
            f"cores={self.total}/{self.ceiling} (detected {self.detected_cpus}) "
            f"ml_threads={self.ml_threads} ml_concurrency={self.ml_concurrency} "
            f"pool_workers={self.pool_workers} saturation={self.saturation}"
            + (" [clamped]" if self.clamped else "")
            + (" [latency_mode]" if self.latency_mode else "")
            + ("" if self.ml else " [pattern-only]")
        )


#: Names this module promises but whose implementation lives elsewhere.
#: :func:`calibrate_saturation` is documented here — beside the constant it
#: measures — but implemented in :mod:`amex_pii_redactor.calibration`, which
#: imports this module. Resolving it lazily is what keeps that from being an
#: import cycle, and keeps a catalog-only user from paying for a ramp they will
#: never run. Same idiom as the package root's lazy exports.
_LAZY = {"calibrate_saturation": "amex_pii_redactor.calibration"}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(target), name)
