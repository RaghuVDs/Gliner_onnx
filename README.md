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
from amex_pii_redactor import Redactor, RedactorConfig

cfg = RedactorConfig(
    model_dir="/path/to/gliner-pii-base",   # or env AMEX_PII_MODEL_DIR
    workers=2,                  # process-pool size for redact_batch (default 2)
    enable_ml=False,            # pattern-only mode: no ONNX load at all
    ml_threshold=0.30,          # global ML confidence floor
    pattern_threshold=0.50,     # pattern findings below this are dropped
    per_label_thresholds={"SDE_66": 0.55},          # per-SDE overrides (see below)
    enabled_sdes=frozenset({"SDE_11", "SDE_45"}),   # restrict detection scope
    mask_template="[{mask}]",                       # default "<{mask}>"
    mask_overrides={"SDE_11": "SOCIAL"},
    regions=("us",),            # v1 ships the US region
    model_cache_dir="~/.cache/amex_pii_redactor",   # copy model off slow mounts
)
with Redactor(cfg) as r:
    ...
```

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
results = r.redact_batch(texts, workers=4)   # override pool size per call
```

Small batches run sequentially (pool spawn + per-worker model load costs more
than the work); large batches fan out to a spawn-context process pool where
each worker owns its own ONNX session. See `docs/performance.md`.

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
