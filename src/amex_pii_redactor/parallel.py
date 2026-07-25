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
MIN_TEXTS_PER_WORKER = 4
MIN_TOTAL_CHARS = 200_000

_WORKER: Redactor | None = None


def _init_worker(config: RedactorConfig) -> None:
    global _WORKER
    from .engine import Redactor

    # Each worker gets its share of the machine, including a divided
    # saturation allowance: the memory ceiling is per machine, so N
    # workers each at full concurrency would oversubscribe the bus.
    per = config.core_budget().for_pool_worker()
    os.environ.update(per.env())
    worker_cfg = dataclasses.replace(config, cores=per.total)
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
