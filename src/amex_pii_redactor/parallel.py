"""Process-pool batch execution with per-worker Redactor instances.

The pool is created lazily (spawn context — forking after an ONNX Runtime
session exists risks deadlocks), each worker builds its own Redactor once via
the initializer, and small batches bypass the pool entirely because spawn +
model load dwarfs the work.
"""
from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

from .config import RedactorConfig
from .result import RedactionResult

if TYPE_CHECKING:
    from .engine import Redactor

# Below either bound, sequential single-doc processing beats pool spawn cost.
#
# **These two are heuristics and stay heuristics.** Unlike the saturation point
# they are not derived, and `docs/performance.md` records why deriving them was
# rejected rather than left unsaid.
#
# The cost they guard is `spawn + import + model load` per worker, and the
# dominant term is the model load, which spans a **~10-30x range on one
# machine** depending only on where the weights sit. Measured here: two workers
# cost **1.06 s** of fixed spawn+load against a warm page cache (50.43 s for a
# 20-document batch, 49.37 s for the same batch on the already-warm pool);
# `docs/performance.md` records 10-30 s for the same 197 MB through drvfs/9p
# cold. A threshold derived warm is an order of magnitude too low the moment
# the weights move to a network mount, and one derived cold starves every
# legitimately parallel batch on a normal disk. No single number is right for
# both, and the real lever for the bad case is `model_cache_dir`, not a bigger
# threshold.
#
# Getting them wrong is also cheap and self-limiting in a way saturation is
# not. Too low costs one pool spawn that a sequential run would have beaten —
# a bounded, one-off constant. Too high costs the parallel speedup on batches
# just under the line. Saturation, by contrast, is paid on every window of
# every document forever, which is why that one is measured and these are not.
#
# What they are, concretely: 200 000 characters is roughly the point where the
# work exceeds a warm spawn+load on the reference box, and four texts per
# worker is the point where `chunksize` division stops handing some workers
# nothing. Override by passing `workers=1` to `redact_batch` to force the
# sequential path.
MIN_TEXTS_PER_WORKER = 4
MIN_TOTAL_CHARS = 200_000

_WORKER: Redactor | None = None


def _init_worker(config: RedactorConfig) -> None:
    global _WORKER
    from .engine import Redactor

    # Each worker gets its share of the machine, including a divided
    # saturation allowance: the memory ceiling is per machine, so N
    # workers each at full concurrency would oversubscribe the bus.
    #
    # `saturation=per.saturation` is load-bearing and was missing. Without it
    # the child re-resolved a `saturation=None` config back to
    # DEFAULT_SATURATION and ran the *full* 8 windows, so `for_pool_worker`'s
    # division existed only in the parent's arithmetic: on 24 cores the tree
    # ran 16 inferences against a claimed 8, and on 128 cores 64 against 8.
    # `CoreBudget.tree_concurrency` reported the intended number either way,
    # which is why the unit tests could not see it — they asserted the property
    # rather than what this function builds. `tests/integration/test_parallel.py`
    # now pins the child's budget itself.
    per = config.core_budget().for_pool_worker()
    os.environ.update(per.env())
    worker_cfg = dataclasses.replace(
        config, cores=per.total, saturation=per.saturation
    )
    _WORKER = Redactor(worker_cfg)


def _redact_one(text: str) -> RedactionResult:
    assert _WORKER is not None, "worker not initialized"
    return _WORKER.redact(text)


class LazyPool:
    """Spawn-context ProcessPoolExecutor created on first use."""

    def __init__(self, config: RedactorConfig, workers: int) -> None:
        self.config = config
        self.workers = workers
        self._executor: ProcessPoolExecutor | None = None

    def executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.config,),
            )
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


def run_batch(
    redactor: Redactor, texts: Sequence[str], workers: int
) -> list[RedactionResult]:
    """Redact ``texts``, choosing sequential vs pooled execution."""
    texts = list(texts)
    total_chars = sum(len(t) for t in texts)
    if (
        workers <= 1
        or len(texts) < workers * MIN_TEXTS_PER_WORKER
        or total_chars < MIN_TOTAL_CHARS
    ):
        return [redactor.redact(t) for t in texts]

    if redactor._pool is None or redactor._pool.workers != workers:
        if redactor._pool is not None:
            redactor._pool.close()
        redactor._pool = LazyPool(redactor.config, workers)
    chunksize = max(1, len(texts) // (workers * 8))
    return list(redactor._pool.executor().map(_redact_one, texts, chunksize=chunksize))
