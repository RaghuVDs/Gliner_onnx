# amex-pii-redactor

Enterprise PII redaction for American Express, driven by the 85-element
Sensitive Data Element (SDE) catalog. Hybrid detection engine:

- **Validated pattern recognizers** — regex candidates hardened by checksums
  (Luhn, ABA), allocation rules (SSN), and Presidio-style context-word
  scoring. These carry the near-100% F1 guarantee.
- **GLiNER ONNX model** (`knowledgator/gliner-pii-base-v1.0`, UINT8) — zero-shot
  span detection for entities patterns cannot express (person names, street
  addresses, health information, …), implemented directly on
  `onnxruntime + tokenizers + numpy`. No torch, no transformers.

```
pip install -e .          # from this repo; deps: onnxruntime, tokenizers, numpy
```

## Quick start

```python
from amex_pii_redactor import Redactor

with Redactor() as r:
    result = r.redact("Call John Smith at 555-867-5309, SSN 123-45-6789.")
    print(result.redacted_text)
    # Call <PERSON_NAME> at <PHONE_NUMBER>, SSN <SSN>.
    for f in result.findings:
        print(f.sde_id, f.mask, f.start, f.end, round(f.score, 2), f.source)
```

Masks are the data-element name in angle brackets (`<SSN>`,
`<EMAIL_ADDRESS>`, …). Recognizer implementation names never appear in
output. `analyze()` returns findings without redacting; offsets always index
the **original** text even when detection ran on a normalized view.

## Configuration

```python
from amex_pii_redactor import MaskMode, MaskPolicy, Redactor, RedactorConfig

cfg = RedactorConfig(
    model_dir="/path/to/gliner-pii-base",   # or env AMEX_PII_MODEL_DIR
    cores=2,                    # every parallel stage; default 2, max cpu_count-1
    latency_mode=False,         # True: all cores on one window (single-window docs)
    ml_threshold=0.30,          # global ML confidence floor
    pattern_threshold=0.50,     # pattern findings below this are dropped
    per_label_thresholds={"SDE_66": 0.55},          # per-SDE overrides (see below)
    enabled_sdes=frozenset({"SDE_11", "SDE_45"}),   # restrict detection scope
    mask=MaskPolicy(mode=MaskMode.FILL),            # mask style (see below)
    mask_overrides={"SDE_11": "SOCIAL"},            # rename the SDE token itself
    regions=("us",),            # v1 ships the US region
    model_cache_dir="~/.cache/amex_pii_redactor",   # copy model off slow mounts
)
with Redactor(cfg) as r:
    ...
```

### Cores

`cores` is the only parallelism setting. One number governs ONNX Runtime's
thread count, how many model windows run at once, and how many process-pool
workers `redact_batch` spawns, so those can never drift out of step.

It defaults to **2** and can never exceed **`cpu_count - 1`** — one core is
always left to the OS and the calling application. A larger request is
*clamped with a warning*, not rejected, so a config that is legal on a
workstation still runs inside a two-core container. The detected core count
respects `sched_getaffinity` and cgroup v1/v2 quotas, because `os.cpu_count()`
reports the host's cores inside a container.

More cores stop helping sooner than you would expect. Concurrent inferences
share one memory bus and one L3, and the measured throughput knee on a 24-core
box is at **8 concurrent windows** — past it, per-window latency rises faster
than concurrency, so total throughput *falls*. `cores` above that point is
therefore spent on whole documents in parallel rather than on more windows of
the same one. `docs/performance.md` has the measurements.

```python
budget = cfg.core_budget()
print(budget.describe())
# cores=8/23 (detected 24) ml_threads=1 ml_concurrency=8 pool_workers=1 saturation=8
```

### Mask styles

`Finding.mask` always stays the semantic SDE token (`SSN`) so the audit trail
keeps its meaning; the policy decides only how that token is *rendered*.

| mode | config | `SSN 123-45-6789` becomes |
|---|---|---|
| `placeholder` (default) | `MaskPolicy()` | `SSN <SSN>` |
| `fixed` | `MaskPolicy(mode=MaskMode.FIXED, literal="****")` | `SSN ****` |
| `fill` | `MaskPolicy(mode=MaskMode.FILL, fill_char="*")` | `SSN ***********` |
| `callable` | `MaskPolicy(mode=MaskMode.CALLABLE, func="mypkg.masks:render")` | whatever you return |

`per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FILL)}` mixes styles in one
document. `mask_template="[{mask}]"` remains a shorthand for a placeholder
policy.

> `fill` is **format-preserving, not privacy-maximising.** It keeps column
> alignment in fixed-width and tabular data, but an 11-character fill is
> recognisably an SSN and a 16-character fill a card number — the shape of the
> secret survives even though its value does not. `fill_max` caps the width.

> `func` is an import string (`"module:qualname"`), not a live callable:
> `RedactorConfig` is pickled into process-pool workers, and a lambda or
> closure would fail at spawn time rather than at configuration time. The
> return value is rejected if it is not a string or if it echoes the matched
> text back into the output.

### ML detection is always on

There is no way to turn the model off. Ten detectable SDEs — person names
among them — have **no pattern detector at all**, so a pattern-only run
silently under-redacts: measured overall F1 falls from 0.974 to 0.571 with the
model disabled. `enable_ml`, `workers`, and `intra_op_threads` were removed in
0.2 and now raise `ConfigError` naming their replacement, because a
silently-ignored setting is worse than a crash.

> **Raising an ML threshold can silently stop redacting an entity type.**
> Measured person-name (`SDE_55`) confidences on the evaluation corpus run from
> **0.333** to 0.677 — the weakest true positive clears the 0.30 default by only
> 0.033. Setting `per_label_thresholds={"SDE_55": 0.45}` leaves full names in the
> clear, and the CI gate is not sensitive enough to notice. Measure against your
> own data before raising any per-label threshold, and prefer lowering
> `ml_threshold` to raising it.

## Batch API

```python
results = r.redact_batch(texts)              # list[RedactionResult]
results = r.redact_batch(texts, workers=4)   # override the pool size for one call
```

Small batches run sequentially (pool spawn + per-worker model load costs more
than the work); large batches fan out to a spawn-context process pool where
each worker owns its own ONNX session. See `docs/performance.md`.

## Files

```python
result = r.redact_file("customers.csv", output_path="customers.redacted.csv")
print(result.report.summary())
```

`csv`, `tsv`, `json`, `jsonl`, `xml`, `html` and plain text are supported with
no extra dependencies; `yaml`, `xlsx`, `xls`, `parquet`, `orc` and `avro` are
declared and name their extra when one is missing. One traversal produces both
the redacted file and a `FindingsReport`, whose matched values are **salted
SHA-256 digests by default** — an audit listing every SSN in the input is a
higher-severity asset than the file just redacted.

Structured formats are where detection gets sharper, not weaker: the CSV
header, the JSON key path, the XML ancestor chain and the HTML `<label>`/`<th>`
reach every value beneath them, so a `routing_number` column redacts row
500,000 as reliably as row 1 — and a `qty` column holding the same digits
redacts nothing.

Two refusals are worth knowing about before you script against them: an
extension that disagrees with the file's magic bytes raises
`FormatMismatchError`, and bytes that will not decode losslessly raise
`DecodeError` rather than falling back to mojibake. Both failures otherwise
look exactly like a clean run. See `docs/formats.md`.

## What gets detected (v1)

35 of the 85 catalog SDEs are text-detectable; the full catalog ships as a
typed registry (`amex_pii_redactor.catalog`) with category, AXP
classification, risk level (P1–P3), and Primary/Affiliated/Secondary
classification for every element. Risk levels drive overlap resolution: a P1
finding always beats an overlapping P3 finding.

See `docs/sde_catalog.md` for the full table and `docs/recognizers.md` for
per-recognizer patterns, context words, and validators.

## Testing

```
pytest                     # fast suite (no model needed)
pytest -m model            # + real-ONNX integration tests
pytest -m "slow or model"  # + pathological-input latency ceilings
python tests/benchmarks/f1_harness.py --ml   # per-SDE P/R/F1 report
python tests/benchmarks/latency.py --ml --batch
python scripts/gen_fixtures.py               # regenerate labeled corpora
```

CI gates: structured-corpus exact-span F1 ≥ 0.99 (currently 1.000), messy
corpus ≥ 0.97 (currently 1.000), ML corpus overlap-F1 ≥ 0.70.

## Documentation

- `docs/architecture.md` — pipeline, modules, offset-mapping design
- `docs/sde_catalog.md` — all 85 SDEs with masks and risk metadata
- `docs/recognizers.md` — patterns, validators, context words per SDE
- `docs/performance.md` — latency numbers, threading/pool tuning guide
- `docs/formats.md` — file formats: dispatch, fidelity, encoding, the report
