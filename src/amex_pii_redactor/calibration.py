"""Measuring the memory-bus saturation point on the machine that will run.

`cores.DEFAULT_SATURATION` is 8 because 8 is where a 24-core WSL2 workstation
with a 197 MB quantized model stopped going faster *at ~141-word windows*. That
number is a property of a **memory bus** and of how much compute one window does
against it — not of a core count: a dual-socket server with eight populated
channels and a much larger L3 plausibly knees far higher, a single-channel cloud
VM lower, and a wider window higher again.

That last clause is not hypothetical, and it is why this module exists in the
shape it does. Re-measured under the shipping chunk configuration, where the
464-token budget binds and windows run ~290 words rather than ~141, **the same
workstation knees at 16** — 6.89 win/s against 6.49 at 8-way on an 80 KB
document, 7.20 s against 7.53 s end to end. The historical measurement was
sound; it was taken at a window size the library no longer defaults to. So even
the machine the constant was measured on has been running the wrong constant.

Shipping one box's number everywhere either leaves a multiple on the table or
oversubscribes a bus that never had the bandwidth. So this module measures it,
on the machine, the model *and* the window size that will actually run, and
caches the answer.

## The ramp

Concurrency levels 1, 2, 4, 8, ... up to ``detect_cpus() - RESERVED_CORES``,
each running the same synthetic window through the real ONNX session at one
intra-op thread per window — exactly the allocation `CoreBudget` ships. Each
rung runs ``rounds x concurrency`` windows, so its wall time is roughly
*constant* while throughput scales, and the comparison across rungs is windows
per second.

The window is **sized from the config**, not fixed, because the knee moves with
it — see :func:`window_words` for the measurement that forced that.

**Every rung asserts it actually ran at the concurrency it claims.** A peak
in-flight counter wraps `session.run` itself, and a rung whose peak never
reached its nominal level is recorded as unreached and excluded from the pick.
A benchmark that never reaches the thing it claims to measure looks exactly
like one that did, and this project has already been burned once by a process
pool that was measured on a corpus below the threshold where it spawns.

## Bounded three ways

A ramp that climbs to 127 on a 128-core box, three rungs past the knee, would
spend minutes proving something the second rung past the knee already showed.
So the climb stops at whichever comes first:

1. the ceiling (``detect_cpus() - RESERVED_CORES``) — so a 1- or 2-core machine
   runs a one-rung ramp, never a fixed 1/2/4/8/16;
2. two consecutive rungs more than `NOISE_MARGIN` below the best throughput
   seen — the knee is behind us and every further rung is slower *and* longer;
3. a wall-clock budget (`RAMP_BUDGET_S`), checked **before** each rung against
   an estimate of what that rung will cost. Checking only afterwards bounds the
   ramp at "budget plus one rung", and the last rung is the expensive one — on a
   128-core box that is the difference between half a minute and several. A ramp
   the budget cut short reports itself as a floor on the knee, not the knee.

## Picking the knee, not the maximum

The peak throughput rung is not automatically the answer. On the reference box
16-way measured 6.63 s against 8-way's 6.66 s — 0.5%, which is noise, for eight
more cores. The pick is therefore the **smallest** concurrency within
`NOISE_MARGIN` of the best measured throughput: a wider bus has to earn its
cores by 5% before it gets them.

## The cache key, and what makes it safe

A cache that survives a hardware change is worse than no cache — it would pin a
laptop's knee onto a server. The key is a digest of:

* **the machine** — CPU model string, host CPU count, the count this process
  may actually use (`detect_cpus`, so a cgroup change re-measures), total RAM,
  architecture and OS;
* **the model** — the resolved weights filename and its size in bytes. Size is
  not a lazy proxy here: saturation is a function of how much memory each
  inference streams, and that *is* the file. A re-export of the same size
  saturates the same bus.
* **the window shape** — `max_chunk_tokens`, `max_chunk_words` and the enabled
  label set. The knee moves with the window size (see :func:`window_words`), so
  a `max_chunk_words` caller must not inherit the default's number.
* **the schema version**, so changing the ramp invalidates every entry.

Built with `cache.py`'s length-prefixed blake2b idiom, so no two components can
run together into a colliding key.

Every filesystem operation here is best-effort. A missing, unwritable or
corrupt cache is a miss, never an exception: a redactor must not fail to start
because ``~/.cache`` is read-only.

## Invocation policy: measured on request, used automatically

Calibration **never runs implicitly**. Nothing in the library calls the ramp;
it happens when an operator runs::

    python -m amex_pii_redactor.calibration

or calls :func:`calibrate_saturation` directly. `RedactorConfig(saturation=
"auto")` then *reads* the cached number, falling back to
`cores.DEFAULT_SATURATION` on a miss.

The alternative — auto-calibrating on first use with a cold cache — was
rejected on cost. It puts a multi-second inference ramp inside the first
`Redactor()` of every fresh process that has not been calibrated: a CLI
invocation, a spawned pool worker, a serverless cold start, and every CI job.
That is a startup regression paid by everyone to benefit the large-server case,
and inside a test suite it is a flaky-timing generator. Lazy calibration on the
first large document has the same problem wearing a hat: it makes one
unpredictable document pay several seconds, and which document that is depends
on arrival order.

The cost of the chosen policy is that an uncalibrated machine keeps the
reference box's 8 — the status quo, and the documented default — until somebody
runs one command. That is a cost in *unclaimed* performance, which is the only
kind this library is willing to pay by default.
"""
from __future__ import annotations

import json
import os
import platform
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Protocol

from .cores import DEFAULT_SATURATION, RESERVED_CORES, detect_cpus

if TYPE_CHECKING:
    from .config import RedactorConfig

#: Bumped whenever the ramp, the synthetic window or the pick changes. Old
#: entries then miss rather than being reused under new semantics.
SCHEMA = 1

#: Windows per rung = ``RAMP_ROUNDS x concurrency``. Three is enough to average
#: out one slow scheduling quantum while keeping each rung near one round-trip
#: of wall time; more rounds buy precision the 5% pick margin then discards.
RAMP_ROUNDS = 3

#: Hard cap on the synthetic window, in words. The token budget below normally
#: binds long before this; the cap only exists so a config with an absurd
#: ``max_chunk_words`` cannot build a window the encoder would reject.
MAX_RAMP_WINDOW_WORDS = 512

#: Throughput a larger concurrency must beat the best rung by before it is
#: worth the cores. Also the "this rung is worse" test for the early stop.
NOISE_MARGIN = 0.05

#: Consecutive rungs below ``best * (1 - NOISE_MARGIN)`` before the climb stops.
#: One is too twitchy for a loaded machine; two past the peak is conclusive.
STALL_RUNGS = 2

#: Wall-clock ceiling for the whole ramp. Checked *before* each rung against an
#: estimate of what that rung will cost, not only after it — a naive
#: after-the-fact check bounds the ramp at "budget plus one rung", and the last
#: rung is the expensive one. The full six-rung ramp measures 29 s on the
#: reference box (24 cores, ~440-word windows), so 30 s lets it finish there and
#: truncates a larger machine rather than letting it run for minutes.
RAMP_BUDGET_S = 30.0

#: Where the record lives inside the cache directory.
CACHE_FILENAME = "saturation.json"

_MEMO: dict[str, int | None] = {}
_MEMO_LOCK = threading.Lock()


# --------------------------------------------------------------------- shapes


@dataclass(frozen=True, slots=True)
class Rung:
    """One concurrency level of the ramp, and whether it really ran there."""

    concurrency: int
    """The level this rung claims to measure."""
    observed: int
    """Peak inferences actually in flight. Measured, not assumed."""
    windows: int
    wall: float

    @property
    def reached(self) -> bool:
        """Whether the rung achieved the concurrency it is reporting on.

        False means the pool never had `concurrency` windows in flight at once,
        so its throughput number describes some *other* concurrency and must
        not be compared against the rungs that did.
        """
        return self.observed >= self.concurrency

    @property
    def throughput(self) -> float:
        """Windows per second — the only quantity comparable across rungs."""
        return self.windows / self.wall if self.wall > 0 else 0.0

    @property
    def latency_ms(self) -> float:
        """How long *one* window took under this much contention.

        ``concurrency x wall / windows``, not ``wall / windows`` — the second
        is inverse throughput and would fall monotonically forever, hiding the
        very effect the ramp exists to find. This is the column that rises
        1.9x, 4.0x, 6.3x past the knee in `docs/performance.md`.
        """
        if not self.windows:
            return 0.0
        return 1000.0 * self.concurrency * self.wall / self.windows


@dataclass(frozen=True, slots=True)
class Calibration:
    """The measured saturation point and the ramp that produced it."""

    saturation: int
    rungs: tuple[Rung, ...]
    key: str
    detected_cpus: int
    ceiling: int
    truncated: bool = False
    """The budget stopped the climb before the ceiling.

    Reported rather than hidden: a truncated ramp establishes a *floor* on the
    knee, not the knee, and an operator who wants the rest can re-run with a
    larger ``--budget``.
    """

    @property
    def unreached(self) -> tuple[Rung, ...]:
        """Rungs that did not achieve their nominal concurrency."""
        return tuple(r for r in self.rungs if not r.reached)

    def table(self) -> str:
        """The ramp as a readable table, for the CLI and for a report."""
        lines = [
            (
                f"{'conc':>5} {'observed':>9} {'windows':>8} {'wall':>8} "
                f"{'per-window':>11} {'throughput':>11}"
            )
        ]
        for r in self.rungs:
            flag = "" if r.reached else "  <- never reached this concurrency"
            lines.append(
                f"{r.concurrency:>5} {r.observed:>9} {r.windows:>8} "
                f"{r.wall:>7.2f}s {r.latency_ms:>10.0f}ms "
                f"{r.throughput:>8.2f}/s{flag}"
            )
        lines.append(f"saturation = {self.saturation}")
        if self.truncated:
            lines.append(
                f"ramp stopped at {self.rungs[-1].concurrency} of a possible "
                f"{self.ceiling} on the time budget — this is a floor on the "
                f"knee, not the knee. Re-run with a larger --budget to finish."
            )
        return "\n".join(lines)


class Probe(Protocol):
    """Runs ``windows`` inferences at ``concurrency`` and reports what happened.

    Injectable so the ramp's control flow — the early stop, the pick, the
    unreached-rung handling — is testable without loading a 197 MB model or
    spending a second of CI time on inference.
    """

    def run(self, concurrency: int, windows: int) -> tuple[float, int]:
        """Return ``(wall seconds, peak inferences in flight)``."""
        ...

    def close(self) -> None:
        ...


# ------------------------------------------------------------------- the ramp


def ramp_levels(ceiling: int) -> list[int]:
    """Concurrency levels to try, from 1 up to ``ceiling``.

    Powers of two, plus the ceiling itself when it is not one. A two-core
    machine has a ceiling of 1 and therefore a one-rung ramp — the ladder is
    derived from the machine, never a fixed 1/2/4/8/16.
    """
    ceiling = max(1, int(ceiling))
    levels = []
    level = 1
    while level <= ceiling:
        levels.append(level)
        level *= 2
    if levels[-1] != ceiling:
        levels.append(ceiling)
    return levels


def pick_saturation(rungs: Sequence[Rung]) -> int:
    """The smallest concurrency within `NOISE_MARGIN` of the best throughput.

    Not ``max(throughput)``: on the reference box 16-way beat 8-way by 0.5% for
    twice the cores, which is noise buying hardware. Rungs that never reached
    their nominal concurrency are excluded — their throughput describes a
    different experiment.
    """
    usable = [r for r in rungs if r.reached and r.throughput > 0]
    if not usable:
        return DEFAULT_SATURATION
    best = max(r.throughput for r in usable)
    floor = best * (1.0 - NOISE_MARGIN)
    # The best rung is itself within the margin, so this always returns.
    return min(
        (r.concurrency for r in usable if r.throughput >= floor), default=1
    )


def run_ramp(
    probe: Probe,
    *,
    ceiling: int,
    rounds: int = RAMP_ROUNDS,
    budget_s: float = RAMP_BUDGET_S,
) -> tuple[list[Rung], bool]:
    """Climb the ladder until the knee is behind us or the budget is spent.

    Returns the rungs and whether the climb was cut short by the budget — a
    truncated ramp may not have seen the real peak, and the caller has to be
    able to say so rather than present a floor as a knee.
    """
    rungs: list[Rung] = []
    best = 0.0
    stalled = 0
    truncated = False
    last_cost = 0.0
    last_level = 0
    started = perf_counter()
    for level in ramp_levels(ceiling):
        if rungs:
            # Estimate before spending. Each rung runs twice the windows of the
            # one below it, and past the knee throughput is flat, so cost grows
            # with the concurrency ratio — the worst case, which is the one a
            # budget has to be sized against. Measured wall clock, not the
            # probe's self-reported number, so probe overhead is inside the
            # bound too.
            estimate = last_cost * level / last_level
            if perf_counter() - started + estimate > budget_s:
                truncated = True
                break
        windows = max(1, rounds) * level
        rung_started = perf_counter()
        wall, observed = probe.run(level, windows)
        last_cost = perf_counter() - rung_started
        last_level = level
        rung = Rung(concurrency=level, observed=observed, windows=windows, wall=wall)
        rungs.append(rung)
        # An unreachable rung says nothing about the next one, so it neither
        # advances nor resets the stall count — but it still spent wall clock,
        # and the budget has to bind on a machine so busy that no rung lands.
        if rung.reached:
            if rung.throughput > best:
                best, stalled = rung.throughput, 0
            elif rung.throughput < best * (1.0 - NOISE_MARGIN):
                stalled += 1
                if stalled >= STALL_RUNGS:
                    break
        if perf_counter() - started >= budget_s:
            truncated = level != ramp_levels(ceiling)[-1]
            break
    return rungs, truncated


def calibrate_saturation(
    config: RedactorConfig | None = None,
    *,
    probe: Probe | None = None,
    max_concurrency: int | None = None,
    rounds: int = RAMP_ROUNDS,
    budget_s: float = RAMP_BUDGET_S,
    cache: bool = True,
) -> Calibration:
    """Measure this machine's concurrency knee for this model.

    Never called implicitly — see the module docstring for why. ``cache=True``
    writes the result where `RedactorConfig(saturation="auto")` will find it;
    a filesystem that refuses the write is reported by
    :func:`store_calibration` returning ``None``, not by an exception.
    """
    from .config import RedactorConfig as _Config

    cfg = config or _Config()
    detected = detect_cpus()
    ceiling = max(1, detected - RESERVED_CORES)
    if max_concurrency is not None:
        ceiling = max(1, min(ceiling, int(max_concurrency)))

    own_probe = probe is None
    probe = probe if probe is not None else _InferenceProbe(cfg)
    try:
        rungs, truncated = run_ramp(
            probe, ceiling=ceiling, rounds=rounds, budget_s=budget_s
        )
    finally:
        if own_probe:
            probe.close()

    result = Calibration(
        saturation=pick_saturation(rungs),
        rungs=tuple(rungs),
        key=calibration_key(cfg),
        detected_cpus=detected,
        ceiling=ceiling,
        truncated=truncated,
    )
    if cache:
        store_calibration(cfg, result)
    return result


# ------------------------------------------------------------------ the probe


#: A fixed word list, cycled to whatever length the config's window is.
#: Deterministic so a machine measures the same thing twice; ordinary prose so
#: the tokenizer produces a realistic subtoken-per-word ratio rather than a
#: degenerate one.
_RAMP_PROSE = (
    "the customer called about a statement balance and asked the agent to "
    "review recent charges on the account before the billing cycle closes "
    "please confirm the mailing address remains current for correspondence "
    "notes were recorded during this conversation for quality assurance and "
    "no further action is required at present from either party involved"
)
_RAMP_VOCAB: tuple[str, ...] = tuple(_RAMP_PROSE.split())


def synthetic_window(words: int) -> list[str]:
    """``words`` words of prose, cycled from a fixed vocabulary."""
    return [_RAMP_VOCAB[i % len(_RAMP_VOCAB)] for i in range(max(1, words))]


def window_words(config: RedactorConfig, tokenizer, labels: Sequence[str]) -> int:
    """How many words fill one window under ``config``'s chunking rules.

    **This is not cosmetic, and the cost of getting it wrong is measured.** The
    knee depends on how much compute each window does per byte of weights
    streamed, so it moves with the window size. On the reference box, the same
    80 KB document knees at **8** when cut into 141-word windows and at **16**
    under the shipping default, where the 464-token budget binds and produces
    ~290-word windows. A probe with a hard-coded window would therefore hand a
    caller who set `max_chunk_words` a number measured for a document shape
    they do not have — which is exactly how `DEFAULT_SATURATION = 8` came to be
    documented as this machine's knee when this machine's knee is 16.

    So the probe reproduces the chunker's own arithmetic: `GlinerOnnxModel`
    computes the same budget from `max_chunk_tokens`, the encoder's 512-token
    limit and the label prompt, and `max_chunk_words` caps it when set.
    """
    from .ml.prompt import MAX_SEQ_LEN, build_prompt

    prompt_cost = tokenizer.count_total(build_prompt(list(labels))) if labels else 0
    budget = max(16, min(config.max_chunk_tokens, MAX_SEQ_LEN - 2 - prompt_cost))
    per_word = tokenizer.count_tokens_per_word(list(_RAMP_VOCAB)) or [1]

    words = 0
    spent = 0
    while words < MAX_RAMP_WINDOW_WORDS:
        cost = per_word[words % len(per_word)]
        if spent + cost > budget:
            break
        spent += cost
        words += 1
    if config.max_chunk_words is not None:
        words = min(words, config.max_chunk_words)
    return max(1, words)


class _InferenceProbe:
    """The real thing: one ONNX session, one window, N threads on it.

    Mirrors the production allocation exactly — one intra-op thread per window,
    ``allow_spinning=0``, one window per ``session.run`` — because a ramp
    measured under a different policy calibrates a configuration the library
    never runs.
    """

    def __init__(self, config: RedactorConfig) -> None:
        from .ml.labels import ML_LABELS
        from .ml.prompt import build_batch_inputs
        from .ml.session import create_session, resolve_model_files
        from .ml.tokenizer import GlinerTokenizer

        onnx_path, tok_path = resolve_model_files(config)
        tokenizer = GlinerTokenizer(tok_path)
        labels = [lbl for lbl, sde in ML_LABELS.items() if config.is_enabled(sde)]
        labels = labels or list(ML_LABELS)
        self.words = window_words(config, tokenizer, labels)
        self._inputs = build_batch_inputs(
            tokenizer, [synthetic_window(self.words)], labels
        )
        self._session = create_session(
            onnx_path, config, threads=1, concurrent=True
        )
        # Pay first-run graph allocation before anything is timed.
        self._session.run(None, self._inputs)

    def run(self, concurrency: int, windows: int) -> tuple[float, int]:
        inflight = 0
        peak = 0
        lock = threading.Lock()
        session, inputs = self._session, self._inputs

        def one(_ignored: int) -> None:
            nonlocal inflight, peak
            with lock:
                inflight += 1
                peak = max(peak, inflight)
            try:
                session.run(None, inputs)
            finally:
                with lock:
                    inflight -= 1

        pool = ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="amex-pii-calibrate"
        )
        try:
            started = perf_counter()
            list(pool.map(one, range(windows)))
            wall = perf_counter() - started
        finally:
            pool.shutdown(wait=True)
        return wall, peak

    def close(self) -> None:
        self._session = None


# ------------------------------------------------------------------ the cache


def machine_fingerprint() -> dict[str, str]:
    """What identifies this box for a bandwidth measurement.

    Deliberately more than the CPU model: a cgroup that halves the usable cores
    changes the answer without changing the hardware, and RAM total is the
    cheapest available signal that the memory subsystem is not the same one.
    Everything is read defensively — an unreadable ``/proc`` yields ``""``,
    which still hashes, rather than an exception on a platform that lacks it.
    """
    return {
        "arch": platform.machine(),
        "system": platform.system(),
        "cpu": _proc_field("/proc/cpuinfo", "model name") or platform.processor(),
        "host_cpus": str(os.cpu_count() or 0),
        "usable_cpus": str(detect_cpus()),
        "memtotal": _proc_field("/proc/meminfo", "MemTotal"),
    }


def _proc_field(path: str, field: str) -> str:
    """First ``field:`` line from a ``/proc`` file, or ``""``."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                name, sep, value = line.partition(":")
                if sep and name.strip() == field:
                    return value.strip()
    except OSError:
        pass
    return ""


def model_fingerprint(config: RedactorConfig) -> dict[str, str]:
    """Filename and byte size of the weights this config will load.

    Size rather than a content digest, and that is a reasoned choice, not a
    shortcut: what saturates the bus is how many bytes each inference streams,
    which is the file. Two different exports of identical size stream identical
    volume and knee in the same place. Hashing 197 MB would also cost half a
    second on a lookup that has to be free.

    Read off ``model_dir`` directly rather than through
    :func:`ml.session.resolve_model_files`, because that function *copies* the
    weights when ``model_cache_dir`` is set — and a cache lookup must never be
    the thing that triggers a 197 MB copy. The copy is size-checked against
    this same source, so the two always agree on the only field that matters.
    """
    from .ml.session import _ONNX_REL

    path = Path(config.model_dir) / _ONNX_REL
    try:
        size = str(path.stat().st_size)
    except OSError:
        # A missing model is the Redactor's error to raise, not the cache's.
        size = ""
    return {"model": path.name, "bytes": size}


def workload_fingerprint(config: RedactorConfig) -> dict[str, str]:
    """The config fields that decide how big one window is.

    Part of the key because **the knee moves with the window size** — measured,
    not assumed: the same 80 KB document knees at 8 in 141-word windows and at
    16 under the shipping default. Without this, a caller who sets
    `max_chunk_words` would silently reuse a number measured for windows twice
    the size of theirs.

    The *parameters* rather than the derived word count, because deriving it
    needs the tokenizer loaded and a cache lookup has to stay free.
    """
    from .ml.labels import ML_LABELS

    labels = sorted(lbl for lbl, sde in ML_LABELS.items() if config.is_enabled(sde))
    return {
        "max_chunk_tokens": str(config.max_chunk_tokens),
        "max_chunk_words": str(config.max_chunk_words),
        "chunk_snap": f"{config.chunk_snap}:{config.chunk_snap_words}",
        "labels": "|".join(labels),
    }


def calibration_key(config: RedactorConfig) -> str:
    """Digest of machine + model + window shape + schema. Hex, for a JSON key."""
    h = blake2b(digest_size=16)
    _feed(h, str(SCHEMA).encode("ascii"))
    for source in (
        machine_fingerprint(),
        model_fingerprint(config),
        workload_fingerprint(config),
    ):
        for name in sorted(source):
            _feed(h, name.encode("utf-8"))
            _feed(h, source[name].encode("utf-8"))
    return h.hexdigest()


def _feed(h, blob: bytes) -> None:
    """Length-prefix every component, exactly as `cache.make_key` does.

    Without it, ``cpu="AMD"`` + ``host="24"`` and ``cpu="AMD2"`` + ``host="4"``
    hash identically, and two machines share a knee.
    """
    h.update(len(blob).to_bytes(8, "big"))
    h.update(blob)


def cache_dir(config: RedactorConfig) -> Path | None:
    """``model_cache_dir`` if set, else the XDG user cache. ``None`` if neither.

    ``model_cache_dir`` is the intended home — it is already the "put machine-
    local copies of model things here" setting, and a shared one can hold
    entries for several machines because the key names the machine. When it is
    unset the calibration still has to live somewhere the next process will
    look, and the user cache is that place.
    """
    if config.model_cache_dir:
        return Path(config.model_cache_dir).expanduser()
    env = os.environ.get("XDG_CACHE_HOME")
    try:
        base = Path(env).expanduser() if env else Path.home() / ".cache"
    except (RuntimeError, OSError):
        return None
    return base / "amex-pii-redactor"


def cache_file(config: RedactorConfig) -> Path | None:
    directory = cache_dir(config)
    return None if directory is None else directory / CACHE_FILENAME


def load_calibration(config: RedactorConfig) -> dict[str, Any] | None:
    """The stored record for *this* machine and model, or ``None``.

    Absent file, unreadable directory, truncated JSON, a record written by an
    older schema, a key belonging to a different box — all of them are a miss.
    None of them raise: a redactor whose start depends on a cache file being
    well-formed is a redactor that fails to start.
    """
    path = cache_file(config)
    if path is None:
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    record = raw.get(calibration_key(config))
    if not isinstance(record, dict):
        return None
    if record.get("schema") != SCHEMA:
        return None
    value = record.get("saturation")
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        return None
    return record


def cached_saturation(config: RedactorConfig) -> int | None:
    """The calibrated saturation for this machine and model, or ``None``.

    Memoized per process on the cache key: `core_budget()` is called on every
    `Redactor`, every worker and every session build, and a config that opts
    into ``"auto"`` must not pay a file read each time.
    """
    key = calibration_key(config)
    with _MEMO_LOCK:
        if key in _MEMO:
            return _MEMO[key]
    record = load_calibration(config)
    # `load_calibration` has already rejected anything that is not a positive
    # int, so this cannot widen what the ramp measured.
    value = None if record is None else int(record["saturation"])
    with _MEMO_LOCK:
        _MEMO[key] = value
    return value


def forget_cached(config: RedactorConfig | None = None) -> None:
    """Drop the in-process memo. For tests and for a re-calibration in place."""
    with _MEMO_LOCK:
        if config is None:
            _MEMO.clear()
        else:
            _MEMO.pop(calibration_key(config), None)


def store_calibration(config: RedactorConfig, result: Calibration) -> Path | None:
    """Write the record, atomically. ``None`` when the filesystem said no.

    Merges into whatever is already there rather than replacing it, so a shared
    ``model_cache_dir`` mounted on several machines accumulates one entry per
    machine instead of the last writer winning.
    """
    path = cache_file(config)
    if path is None:
        return None
    record = {
        "schema": SCHEMA,
        "saturation": result.saturation,
        "detected_cpus": result.detected_cpus,
        "ceiling": result.ceiling,
        "truncated": result.truncated,
        "ramp": [
            {
                "concurrency": r.concurrency,
                "observed": r.observed,
                "windows": r.windows,
                "wall": round(r.wall, 4),
                "throughput": round(r.throughput, 3),
            }
            for r in result.rungs
        ],
        # Stored for a human debugging a suspicious entry. Never read back:
        # the key is what decides reuse, so a mismatch here cannot make a
        # stale record look fresh.
        "machine": machine_fingerprint(),
        "model": model_fingerprint(config),
        "workload": workload_fingerprint(config),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}
        existing[result.key] = record
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return None
    forget_cached(config)
    return path


# --------------------------------------------------------------------- the CLI


def main(argv: list[str] | None = None) -> int:
    """``python -m amex_pii_redactor.calibration`` — the one-shot ramp."""
    import argparse

    from .config import RedactorConfig as _Config

    parser = argparse.ArgumentParser(
        prog="python -m amex_pii_redactor.calibration",
        description=(
            "Measure this machine's concurrent-inference saturation point and "
            "cache it. Run once per machine; RedactorConfig(saturation='auto') "
            "then uses the result."
        ),
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--cache-dir", default=None, help="defaults to the XDG cache")
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=RAMP_ROUNDS)
    parser.add_argument("--budget", type=float, default=RAMP_BUDGET_S)
    parser.add_argument("--no-cache", action="store_true", help="measure, do not store")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    kwargs: dict[str, object] = {}
    if args.model_dir:
        kwargs["model_dir"] = args.model_dir
    if args.cache_dir:
        kwargs["model_cache_dir"] = args.cache_dir
    config = _Config(**kwargs)  # type: ignore[arg-type]

    result = calibrate_saturation(
        config,
        max_concurrency=args.max_concurrency,
        rounds=args.rounds,
        budget_s=args.budget,
        cache=not args.no_cache,
    )
    if args.json:
        print(json.dumps(
            {
                "saturation": result.saturation,
                "key": result.key,
                "detected_cpus": result.detected_cpus,
                "truncated": result.truncated,
                "ramp": [
                    {
                        "concurrency": r.concurrency,
                        "observed": r.observed,
                        "wall": round(r.wall, 4),
                        "throughput": round(r.throughput, 3),
                        "reached": r.reached,
                    }
                    for r in result.rungs
                ],
            },
            indent=2,
        ))
    else:
        print(result.table())
        if result.unreached:
            levels = ", ".join(str(r.concurrency) for r in result.unreached)
            print(f"warning: rungs {levels} never reached their concurrency "
                  f"(machine busy?) and were excluded from the pick")
        if not args.no_cache:
            path = cache_file(config)
            print(f"cached in {path}" if path and path.is_file()
                  else "not cached (cache directory unavailable)")
        print("use it with RedactorConfig(saturation='auto')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
