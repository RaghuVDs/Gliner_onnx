# Performance Guide

Measured on 24 logical cores under WSL2, Python 3.12, onnxruntime 1.27
(CPUExecutionProvider), model on a Windows-mounted drive. Reproduce with:

```
python tests/benchmarks/latency.py --ml --batch
```

## Pattern-only mode (`enable_ml=False`)

| doc size | cold (ms) | p50 (ms) | p95 (ms) | p99 (ms) | throughput |
|---------:|----------:|---------:|---------:|---------:|-----------:|
| 1 KB | 1.1 | 0.89 | 1.00 | 1.83 | ~1.0 MB/s |
| 10 KB | 8.7 | 8.1 | 9.1 | 9.5 | ~1.2 MB/s |
| 100 KB | 94 | 83 | 88 | 91 | ~1.2 MB/s |
| 1 MB | 860 | 854 | 889 | 899 | ~1.2 MB/s |

Linear in input size (all scanning is single-pass; overlap resolution is
O(n log n); redaction build is a single segment join). No model load, no
ONNX dependency touched at runtime.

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

- **Interactive / per-message use:** default mode is fine for chat-message
  and form-field sized inputs (≤ 2 KB ⇒ ≤ ~100 ms warm).
- **Bulk documents:** use `redact_batch` so documents fan out across
  process-pool workers, or run `enable_ml=False` when the pattern SDE set
  covers your data.
- Restricting `enabled_sdes` to fewer ML labels shrinks the prompt, which
  slightly enlarges the text window per run.

## Batch scaling (pattern-only, 100 × 20 KB docs)

| workers | wall time | throughput |
|--------:|----------:|-----------:|
| 1 | 1 666 ms | 1.18 MB/s |
| 2 (default) | 1 167 ms | 1.69 MB/s |
| 4 | 751 ms | 2.62 MB/s |

`redact_batch` stays sequential below the breakeven point
(`len(texts) < workers × 4` or total < 200 KB) because spawn + per-worker
model load dwarfs small workloads. The pool is created lazily with the
**spawn** context (forking after an ORT session exists risks deadlocks),
each worker builds its own `Redactor` once, and the pool is reused until
`close()`.

## Threading model

- Main-process ONNX session: `intra_op_threads=0` (default) leaves ORT its
  default of all physical cores — right for single-document latency.
- Pool workers: `parallel.py` sets each worker's `intra_op_threads` to
  `cpu_count // workers` so total ORT threads never oversubscribe the box.
- Regex scanning is sequential by design: CPython `re` holds the GIL, so
  threads add overhead, not speed. The one profitable thread is the single
  background ML thread the engine uses to overlap inference with scanning.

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
