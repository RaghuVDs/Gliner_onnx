# Performance Guide

Measured on 24 logical cores under WSL2, Python 3.12, onnxruntime 1.27
(CPUExecutionProvider), model on a Windows-mounted drive. Reproduce with:

```
python tests/benchmarks/latency.py --ml --batch
```

## Pattern-only mode (internal)

`RedactorConfig.pattern_only()` is a **test-only** construction — ML detection
is always on in production, because ten detectable SDEs (person names among
them) have no pattern detector at all. These numbers are the pattern path's
contribution in isolation, which is also what a document's non-inference cost
looks like inside the default mode.

| doc size | cold (ms) | p50 (ms) | p95 (ms) | p99 (ms) | throughput |
|---------:|----------:|---------:|---------:|---------:|-----------:|
| 1 KB | 1.1 | 0.89 | 1.00 | 1.83 | ~1.0 MB/s |
| 10 KB | 8.7 | 8.1 | 9.1 | 9.5 | ~1.2 MB/s |
| 100 KB | 94 | 83 | 88 | 91 | ~1.2 MB/s |
| 1 MB | 860 | 854 | 889 | 899 | ~1.2 MB/s |

Linear in input size (all scanning is single-pass; overlap resolution is
O(n log n); redaction build is a single segment join). No model load, no
ONNX dependency touched at runtime.

### The context prefilter

Twelve of the thirty-two recognizers require a context word and emit nothing
without one, yet they used to run every pattern over every document regardless.
If no context word appears anywhere the recognizer can see, its whole scan is
provably empty, so one search now replaces every pattern pass. Measured over
200 KB:

| document | before | after | |
|---|---:|---:|---|
| prose | 177 ms | **121 ms** | 1.46x |
| camelCase field data | 246 ms | **180 ms** | 1.37x |

The safety condition is that the prefilter must consult *every* channel the
per-candidate check would later use — each scanned view and the ambient
vocabulary — or a document whose context arrived by the other channel would be
skipped silently. Proven by differential run: identical findings on all 342
labeled and adversarial documents (5 of them ambient-only) with the prefilter
forced off, and the same assertion runs in CI.

## Pattern + ML mode (default)

| doc size | cold (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---------:|----------:|---------:|---------:|---------:|
| 1 KB | ~1 500 | 63 | 95 | 113 |
| 10 KB | ~1 500 | 1 288 | 1 470 | 1 547 |
| 100 KB | ~12 000 | 11 868 | 12 522 | 12 582 |

Cold start pays tokenizer + 197 MB session load (~1.5 s here; can reach
10–30 s from a cold Windows-mount cache — see `model_cache_dir` below).

The dominant term is encoder inference: **~60–130 ms per 464-token window**
for the UINT8-quantized DeBERTa-v3-small — a 10 KB doc is ~10 windows.
Pattern scanning is fully hidden behind it (the engine overlaps them; ORT
releases the GIL during `Run`). Practical guidance:

- **Interactive / per-message use:** the default is fine for chat-message and
  form-field sized inputs (≤ 2 KB ⇒ ≤ ~100 ms warm).
- **Bulk documents:** use `redact_batch` so documents fan out across
  process-pool workers.
- Restricting `enabled_sdes` to fewer ML labels shrinks the prompt, which
  slightly enlarges the text window per run.

### Two model levers, measured: one dead, one unsafe

Both were expected to be large wins. Neither is available, and the reasons are
worth recording so they are not re-litigated.

**Narrowing `max_width` is not worth it.** The span head scores every span up to
12 words wide while gold entities are at most 3, and profiling under the old
batched path attributed ~50% of inference to span-head ops. The width turns out
to be reachable: it is a single `Constant` node,
`/core/span_rep_layer/span_rep_layer/Constant_17`, holding `[12]` — 48 *other*
Constants carry 12 as well, but those are the transformer's twelve attention
heads and must not be touched. Patching that one node and re-running:

| `max_width` | 12 | 8 | 6 | 4 | 3 | 2 |
|---|---:|---:|---:|---:|---:|---:|
| ms/window | 230.8 | 214.5 | 202.8 | 200.1 | 199.8 | 182.4 |
| speedup | 1.00x | 1.08x | **1.14x** | 1.15x | 1.16x | 1.27x |

Even width 2 — which would make the model unable to see a three-word name — buys
1.27x. The earlier 50% attribution was measured when batching padded the span
tensor to the widest window in the batch; **one window per `session.run` already
collected that win**, and what remains does not justify a second model artifact,
a build step, and a numerical delta (logits moved up to 0.04 under the patch).
Rejected.

**Shrinking the window is faster and finds more — and leaks.** Cost per word is
flat to ~160 words and then climbs steeply:

| words | 100 | 140 | 180 | 220 | 260 | 300 | 340 | 380 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| us/word | 1083 | 1237 | 1192 | 1201 | 1221 | 1528 | 1771 | 1834 |

`max_chunk_tokens = 464` permits windows up to ~380 words — the worst point on
that curve. Charging the 24-word overlap to the words a window advances, the
optimum is 180-260 words. On a 30 KB document, capping at 220 words gives
**1.37x** and nets **+76 findings**.

It also leaves **152 characters of real PII in the clear**: eight instances of
one person name and four of another that the larger window redacts, each of them
redacted correctly elsewhere in the very same document. The cause is not the
chunker — every span still lies wholly inside some window, and that property is
now property-tested. It is the model: a span's score depends on the window it
was cut into, and person-name scores here run 0.333 to 0.677 against a 0.30
threshold, so re-cutting the text moves borderline names across it in both
directions. A net recall gain that drops a real name is not an improvement.

`max_chunk_words` therefore ships as a measured, documented, **off-by-default**
knob. Settling it needs the multi-window evaluation corpus: no labeled document
today exceeds 242 characters, so every one is a single window and this entire
effect is invisible to the gates.

### Latency vs `cores` on the target workload

End-to-end `redact()`, warm session, this machine (24 logical cores):

| `cores` | 30 KB | 80 KB |
|---:|---:|---:|
| 1 | 10 109 ms | 28 393 ms |
| 2 (default) | 5 871 ms | 15 609 ms |
| 4 | 3 817 ms | 9 595 ms |
| **8** | **3 155 ms** | **8 481 ms** |
| 16 | 3 253 ms | 8 491 ms |
| 23 | 3 109 ms | 8 374 ms |

**8, 16 and 23 cores are the same number because the budget refuses to spend
past the knee** — all three resolve to `ml_concurrency=8`, and the remainder is
reported as `surplus_cores`. That cap is not a guess; it is the measured
saturation point in the table further down, and honouring it is what keeps
24-way concurrency from being *slower* than 8-way. If you have cores to spare,
spend them on more documents (`redact_batch`), not on one.

Scaling is close to linear up to the knee: 1 → 8 cores is 3.2x on 30 KB and
3.3x on 80 KB.

### One window per `session.run` — a correctness rule, not a tuning choice

v0.1 evaluated 8 windows per `session.run`. That was measured at 14% *slower*
per window, which is why it was scheduled for removal — but implementing the
replacement turned up something worse: **a padded batch's rows are not
independent.**

The probe: build two batches whose first row is the same 7-word window, and
whose second row has the same word count *and* the same token count but
different words. All six of row 0's input tensors are then byte-identical
across the two batches. They are not supposed to produce different answers.

```
row 0 input input_ids       identical: True
row 0 input attention_mask  identical: True
row 0 input words_mask      identical: True
row 0 input text_lengths    identical: True
row 0 input span_idx        identical: True
row 0 input span_mask       identical: True

row 0 OUTPUT max |delta| = 1.5690        <- the neighbour's content leaked in
row 0 probability shift  = 0.1278
```

A 0.128 probability shift is decisive at a 0.30 threshold: in the same probe a
real `person name` span moved 0.399 → 0.274 purely because of what sat beside
it in the batch. Rows of *equal* length batch bit-exactly, so the fault is
padding rather than the batch dimension itself — which is why unit packing
(equal-width windows) remains a viable optimization later.

The recall cost on a 400-repetition document, where every instance is a gold
span:

| gold spans | batched (v0.1) | one window per run (v0.2) |
|---:|---:|---:|
| 120 | 89 | **97** |
| 600 | 401 | **492** |
| 1200 | 758 | **973** |

The labeled corpora did not catch this because no document in them exceeds 242
characters — every one is a single window, so padding never occurred. That
blind spot is the subject of the evaluation overhaul.

Windows therefore run **one per `session.run`, concurrently**, and the
equivalence is pinned by `tests/integration/test_ml_windows.py`: concurrent
results are bit-identical to serial ones, and repeated runs are bit-identical
to each other (results merge in window order, never in completion order).

## Batch scaling (pattern-only, 100 × 20 KB docs)

| cores | wall time | throughput |
|------:|----------:|-----------:|
| 1 | 1 666 ms | 1.18 MB/s |
| 2 (default) | 1 167 ms | 1.69 MB/s |
| 4 | 751 ms | 2.62 MB/s |

`redact_batch` stays sequential below the breakeven point
(`len(texts) < workers × 4` or total < 200 KB) because spawn + per-worker
model load dwarfs small workloads. The pool is created lazily with the
**spawn** context (forking after an ORT session exists risks deadlocks),
each worker builds its own `Redactor` once, and the pool is reused until
`close()`.

## Threading model: one number, and why more cores stop helping

`cores` (default 2, ceiling `cpu_count - 1`) is the only parallelism setting.
`CoreBudget` derives every stage from it — ONNX `intra_op_num_threads`, how
many model windows run concurrently, and the process-pool size — so they can
never drift apart. Two measurements decide the split.

**Threads per window buy very little.** One 141-word window costs
367 / 238 / 157 / 128 / 119 ms at 1 / 2 / 4 / 8 / 24 threads: a 3.1x speedup
for 24x the threads. Maximising aggregate throughput under
`concurrency x threads <= N` means maximising `speedup/threads`, which falls
monotonically. So: **one thread per window, many windows at once.**

**Concurrency saturates, then reverses.** 127 windows (an 80k-char document)
on a 24-core box:

| concurrency | 1 | 2 | 4 | **8** | 16 | 24 |
|---|---|---|---|---|---|---|
| wall | 20.3 s | 11.1 s | 6.4 s | **4.9 s** | 5.0 s | 5.4 s |
| per-window | 160 ms | 174 | 203 | 306 | 635 | 1013 |
| throughput | 6.3 | 11.5 | 19.7 | **26.2** | 25.2 | 23.7 win/s |

**This is why 8 cores and 24 cores give almost the same latency.** They do not
share a *thread* ceiling — they share a *memory* ceiling. Every inference
streams the same 197 MB quantized model through one memory bus and one shared
L3. At ~8 concurrent windows that bus is saturated; past it each additional
window slows all the others in proportion (per-window latency rises 1.9x, then
4.0x, then 6.3x) while total throughput flattens and falls. 24-way concurrency
is strictly worse than 8-way: it burns 16 extra cores to go slower.

Three consequences, all encoded in `cores.py`:

1. Window concurrency is capped at a **saturation point** (`DEFAULT_SATURATION
   = 8`), not at `cores`. The cap is a property of the machine and the model,
   so it is measured rather than assumed.
2. Cores beyond the knee go to **whole documents** (pool workers), not to more
   windows of the same one. `CoreBudget.surplus_cores` reports what even that
   cannot spend.
3. The cap is global to the process *tree*: three pool workers each running
   eight windows would put 24 inferences on one bus, so `for_pool_worker()`
   divides the saturation allowance along with the cores. It also exports
   `OMP/MKL/OPENBLAS_NUM_THREADS` before onnxruntime loads in the child.

There is therefore a hard per-document latency floor (~4.9 s for 80k chars
here) that no amount of hardware removes. The ways under it are a cheaper model
and doing less work at all — which is why model optimization and caching, not
more cores, are the remaining levers.

`intra_op_num_threads` is now always explicit and always ≥ 1. ORT's `0`
default means "every physical core", which is how a `cores=2` config could
previously spawn 24 threads; that value is unreachable by construction.
`session.intra_op.allow_spinning=0` is set whenever concurrency > 1, since
spinning threads burn cores the other in-flight windows need.

**Containers.** `detect_cpus()` takes the minimum of `sched_getaffinity`,
cgroup v2 `cpu.max`, cgroup v1 `cfs_quota/period`, and `os.cpu_count()`. Alone,
`os.cpu_count()` reports the *host's* cores, so a 2-core container would
happily start 24 inference threads and thrash. Over-ceiling requests are
**clamped with a warning**, not rejected: a config that is legal on a
workstation must still run in that container.

Regex scanning stays sequential by design — CPython `re` holds the GIL, so
threads add overhead rather than speed. Pattern-only budgets therefore skip the
saturation cap entirely and spend every core on a separate document.

## Slow filesystems (WSL `/mnt/*`, network mounts)

Loading 197 MB through drvfs/9p can take 10–30 s cold. Set

```python
RedactorConfig(model_cache_dir="~/.cache/amex_pii_redactor")
```

to copy the weights + tokenizer to local disk on first use (size-checked,
atomic rename); subsequent loads come from ext4 page cache.

## Complexity guarantees

- Normalization: O(n), vectorized identity fast path for ASCII.
- Each recognizer: one `finditer` pass; bounded separator repeats and
  digit-boundary lookarounds prevent catastrophic backtracking
  (`tests/adversarial` enforces ceilings on 10⁶-char pathological inputs).
- Context check: O(window) per candidate, precompiled alternation.
- Overlap resolution: O(n log n) sort + bisect sweep.
- Redaction build: O(n) segment join — never repeated `str.replace`.
