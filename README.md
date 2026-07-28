# amex-pii-redactor

Enterprise PII redaction for American Express, driven by the 85-element
Sensitive Data Element (SDE) catalog. Hybrid detection engine:

- **Validated pattern recognizers** — regex candidates hardened by checksums
  (Luhn, ABA), allocation rules (SSN), and Presidio-style context-word
  scoring. Measured per-SDE accuracy is in [Accuracy](#accuracy) below; it is
  not uniform, and the weak SDEs are named.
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
    saturation="auto",          # concurrency knee measured for this machine (see below)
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
share one memory bus and one L3, and past the throughput knee per-window latency
rises faster than concurrency, so total throughput *falls*. `cores` above that
point is therefore spent on whole documents in parallel rather than on more
windows of the same one. `docs/performance.md` has the measurements.

```python
budget = cfg.core_budget()
print(budget.describe())
# cores=8/23 (detected 24) ml_threads=1 ml_concurrency=8 pool_workers=1 saturation=8
```

The default knee is **8**, measured on a 24-core workstation at a smaller window
size than the library now uses by default. It is a property of memory bandwidth
and of how much compute one window does against it — not of core count — so it
is wrong on hardware unlike that one, and, as it turns out, wrong on that one
too: the same box measures **16** under the shipping chunk configuration. The
default stays at the conservative 8 rather than at another machine's number.
Measure it where the library will run:

```
python -m amex_pii_redactor.calibration    # once per machine, ~30 s
```

then `RedactorConfig(saturation="auto")` uses what it measured, falling back to
8 on a machine that has not been calibrated. Nothing calibrates on its own, so
no process pays a ramp it did not ask for. Concurrency is a pure performance
knob — identical findings at every concurrency, on both execution paths, over
the whole corpus; the run is in `docs/performance.md`.

### Mask styles

`Finding.mask` always stays the semantic SDE token (`SSN`) so the audit trail
keeps its meaning; the policy decides only how that token is *rendered*.

| mode | config | `SSN 123-45-6789` becomes | reversible | where the secret lives |
|---|---|---|---|---|
| `placeholder` (default) | `MaskPolicy()` | `SSN <SSN>` | no | nowhere |
| `fixed` | `MaskPolicy(mode=MaskMode.FIXED, literal="****")` | `SSN ****` | no | nowhere |
| `fill` | `MaskPolicy(mode=MaskMode.FILL, fill_char="*")` | `SSN ***********` | no | the span width |
| `partial` | `MaskPolicy(mode=MaskMode.PARTIAL, keep_last=4)` | `SSN ***-**-6789` | no | **in the output, on purpose** |
| `hash` | `MaskPolicy(mode=MaskMode.HASH, salt_env="AMEX_PII_SALT")` | `SSN sha256:9f2a…c41b` | no | the salt |
| `encrypt` | `MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_KEY")` | `SSN enc:kR9dMvQx7TnAa2Lp` | **yes** | the key |
| `surrogate` | `MaskPolicy(mode=MaskMode.SURROGATE, key_env="AMEX_PII_KEY")` | `SSN 666-14-2837` | no | the key + the pool |
| `callable` | `MaskPolicy(mode=MaskMode.CALLABLE, func="mypkg.masks:render")` | whatever you return | up to you | up to you |

`per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FILL)}` mixes styles in one
document. `mask_template="[{mask}]"` remains a shorthand for a placeholder
policy. **`docs/redaction-types.md` is the long version** — what each mode
gives up, how to choose, and the wrinkles below in full.

**A style can also be chosen per call**, without building a config:

```python
redact_any(source, mask="fill", fill_char="#")
redact_any(source, mask="mypkg.masks:render")      # a callable
redact_any(source, mask=MaskPolicy(...))           # full control
r.redact(text, mask="fixed")                       # the text API too
```

The call wins over `config.mask`; omitting `mask` renders exactly as before,
which is what makes every existing call byte-identical. A mode is looked up as
a string, so a mode added to `MaskPolicy` later needs no change at the door.

> **A mask parameter that does nothing is a `ConfigError`, not a no-op.**
> `mask="fill", literal="X"` is refused naming `literal`, because `fill` never
> reads it — accepting it would render a full-width fill while the caller
> believes they set the text, and the run would report success either way. So
> is a misspelling (`fillchar=`) and so is a parameter with no `mask=` beside
> it. `RedactOptions(mask=policy)` is the same setting on the options object,
> for callers who already build one.



> `fill` is **format-preserving, not privacy-maximising.** It keeps column
> alignment in fixed-width and tabular data, but an 11-character fill is
> recognisably an SSN and a 16-character fill a card number — the shape of the
> secret survives even though its value does not. `fill_max` caps the width.

> `partial` keeps part of the secret **by design**, so it refuses rather than
> renders when the window covers the whole value: `keep_last=4` is the PCI
> convention for a card and is the entirety of a four-digit security code.
> Measured over the twelve corpora, a bare `keep_last=4` refuses 60 of 2340
> findings (SDE_36, SDE_35, SDE_01, SDE_11, SDE_03, SDE_09 — all 3–5
> characters). It is a per-element policy, not a whole-document one; give the
> short elements a `per_sde` entry.

> `hash` and `encrypt` need a secret, and it is required rather than generated:
> a fresh salt would make the same document render differently on every run.
> Prefer `salt_env` / `key_env`, which hold a variable **name** resolved inside
> each process — raw `salt=` / `key=` bytes are pickled into every spawned pool
> worker. Setting both forms is refused. Neither ever appears in `repr`.

> `encrypt` is reversible on purpose: the secret has not gone away, it has
> moved into the key. `crypto.decrypt(key, token)` recovers it. The token also
> reveals the plaintext's byte length exactly, since nothing pads it — a
> non-issue for an SSN and a real leak for a name.

> `surrogate` values are **deliberately invalid**: SSNs fail `ssn_valid`, cards
> fail `luhn`, emails use `example.com`. That is what stops output being
> mistaken for a real identity — and it is also why the shape arms re-detect
> some of them if the same file is redacted twice. Six SDEs (`SDE_04`,
> `SDE_09`, `SDE_12`, `SDE_13`, `SDE_25`, `SDE_36`) have no pool on purpose and
> fall back to the placeholder: a plausible fake password is something a reader
> might try, and a CVV has no checksum, so no fake one can be invalid.

> `func` is an import string (`"module:qualname"`), not a live callable:
> `RedactorConfig` is pickled into process-pool workers, and a lambda or
> closure would fail at spawn time rather than at configuration time. The
> return value is rejected if it is not a string or if it echoes the matched
> text back into the output.

> `encrypt` is the only mode with a dependency: `pip install
> 'amex-pii-redactor[crypto]'`. The other three need nothing.

### ML detection is always on

There is no way to turn the model off. Ten detectable SDEs — person names
among them — have **no pattern detector at all**, so a pattern-only run
silently under-redacts. Measured 2026-07-25 on the ML-only corpus, recall falls
from **0.781 to 0.079** with the model disabled (9 of 114 gold entities, and
all nine are the street addresses the regex arm also covers); on the
2 400-word documents it falls from 0.864 to 0.393. `enable_ml`, `workers`, and
`intra_op_threads` were removed in 0.2 and now raise `ConfigError` naming their
replacement, because a silently-ignored setting is worse than a crash.

> **Raising an ML threshold can silently stop redacting an entity type.**
> Measured person-name (`SDE_55`) confidences run from **0.333** to 0.677 — the
> weakest true positive clears the 0.30 default by only 0.033. Setting
> `per_label_thresholds={"SDE_55": 0.45}` halves person-name recall (0.667 →
> 0.333) while the corpus *total* F1 **rises** (0.767 → 0.776), because dropping
> the weak spans improves precision. No aggregate gate can see that; the
> per-SDE floor `test_person_name_recall_floor` is what catches it. Measure
> against your own data before raising any per-label threshold, and prefer
> lowering `ml_threshold` to raising it.

## Batch API

```python
results = r.redact_batch(texts)              # list[RedactionResult]
results = r.redact_batch(texts, workers=4)   # override the pool size for one call
```

Small batches run sequentially (pool spawn + per-worker model load costs more
than the work); large batches fan out to a spawn-context process pool where
each worker owns its own ONNX session. See `docs/performance.md`.

## Files, frames and anything else

`redact_any` is the recommended way in. It takes a path, raw `bytes`, a
file-like object, a pandas `DataFrame` or plain text, and returns the same
result type with the same `FindingsReport` for all of them.

```python
from amex_pii_redactor import redact_any

redact_any("customers.csv", output_path="customers.redacted.csv")
redact_any("call John, SSN 123-45-6789").redacted_text
redact_any(open("export.parquet", "rb")).report.summary()
redact_any(frame, mask="fill").redacted_frame     # a redacted DataFrame
```

`redactor` is **optional**. Omitted, a process-wide cached `Redactor` is used
so a one-liner works; it is built once and released only by
`close_default_redactor()`, because it owns an ONNX session and a thread pool
and nothing here can know when you are done with them. Pass your own to
control cores, reuse a loaded model, or run two configs at once —
`redact_any(source, redactor=r)`, or the pre-0.3 order `redact_any(r, source)`,
which still works and is what every example below 0.3 was written as.

The specific entry points are still there: `r.redact_file(path, ...)`,
`r.redact_dataframe(frame)`, `r.redact(text)`.

`csv`, `tsv`, `json`, `jsonl`, `xml`, `html` and plain text are supported with
no extra dependencies; `yaml`, `xlsx`, `xls`, `parquet`, `orc`, `avro` and
`dataframe` are declared and name their extra when one is missing. One
traversal produces both the redacted output and a `FindingsReport`, whose
matched values are **salted SHA-256 digests by default** — an audit listing
every SSN in the input is a higher-severity asset than the file just redacted.

Structured formats are where detection gets sharper, not weaker: the CSV
header, the JSON key path, the XML ancestor chain, the dataframe column name
and the HTML `<label>`/`<th>` reach every value beneath them, so a
`routing_number` column redacts row 500,000 as reliably as row 1 — and a `qty`
column holding the same digits redacts nothing.

A **dtype is not a hiding place**: a dataframe is scanned by rendered value, so
an account number held as `int64` is found. `<SSN>` is not an `int64`, so the
write-back is a decision rather than a default —
`RedactOptions(frame_typed_writeback=...)` picks between `retype` (the default:
the column becomes `object`, untouched values keep their Python type), `null`
and `refuse`. None of the three ever leaves a found value in the frame.

Refusals worth knowing about before you script against them, because every one
of them otherwise looks exactly like a clean run: an extension that disagrees
with the file's magic bytes raises `FormatMismatchError`; bytes that will not
decode losslessly raise `DecodeError` rather than falling back to mojibake; a
`str` that is shaped like a filename and names nothing raises
`AmbiguousInputError` rather than being scanned as text (`kind="text"` or
`kind="path"` settles it); and an empty input — a zero-byte file, an empty
frame, a stream at EOF — raises `EmptyInputError` rather than reporting a
perfect zero-finding run over nothing. See `docs/formats.md`.

## What gets detected (v1)

35 of the 85 catalog SDEs are text-detectable; the full catalog ships as a
typed registry (`amex_pii_redactor.catalog`) with category, AXP
classification, risk level (P1–P3), and Primary/Affiliated/Secondary
classification for every element. Risk levels drive overlap resolution: a P1
finding always beats an overlapping P3 finding.

See `docs/sde_catalog.md` for the full table and `docs/recognizers.md` for
per-recognizer patterns, context words, and validators.

## Accuracy

There is no single accuracy number for this library, and the one that used to
be quoted — "F1 = 1.000" — measured 11 of the 35 detectable SDEs on documents
no longer than 242 characters. The corpora now carry gold data for **all 35**,
across documents up to 2 400 words, plus documents whose correct output is
unchanged text. Measured 2026-07-25:

| corpus | what it measures | P | R | F1 |
|---|---|---|---|---|
| `coverage` | all 25 pattern-detectable SDEs, in prose | 1.000 | 1.000 | 1.000 |  <!-- see the caveat below -->
| `negatives` | 86 documents that must yield **0** findings | 0 findings | – | – |
| `tabular` | CSV / JSON / fixed-width field spellings | 0.994 | 0.703 | 0.824 |
| `ocr_hard` | OCR corruption on entity edges | 1.000 | 0.778 | 0.875 |
| `ml_coverage` | the ten ML-only SDEs | 0.754 | 0.781 | 0.767 |
| `multiwindow` | 2 400-word documents, 7 model windows | 0.773 | 0.864 | 0.816 |

> **`coverage` reads 1.000 — treat that as a regression lock, not an accuracy
> claim.** It measured 0.928 when the corpus was built; the five defects it
> exposed were then fixed. A corpus written to cover the catalog cannot contain
> the phrasings nobody thought of, which is exactly how the previous
> "F1 = 1.000" came about. The rows below it are the honest ones.

> The `tabular` row scores CSV and JSON **as if they were prose**, with no
> ambient context — it is the wrong way to process those files and the number
> reflects that. Routed through their adapters, 663 of 691 gold values are
> removed (**0.959**), and csv and json leak nothing at all. See "Structured
> input" below.

Known weak spots, so they are not a surprise in production:

- **The ML-only F1 of 0.767 is mostly label confusion, not leakage.** The
  labels overlap by construction — an emergency contact *is* a person name —
  and the model routinely finds the right span under a neighbouring label,
  which label-exact scoring counts as two errors while the text is correctly
  redacted. Measured by whether the value actually left the text, **0.904** of
  gold values are removed — **0.956** after moving two of them off the model.
  `SDE_46` is the extreme case: label-exact recall 0.000, and eight of nine
  values redacted. Both numbers are gated, because
  they answer different questions — the first is the audit trail, the second is
  the leak.
- **The ML-only SDEs are still the weak half**, though two of them left. The
  model rarely emitted `SDE_83` (travel record locator) or `SDE_64` (mother's
  maiden name) above threshold — 6 of 9 values redacted apiece — and neither is
  hard to match once the context is used, so both now have pattern recognizers
  and score 1.000. What remains genuinely model-bound is `SDE_55` at 0.833 and
  `SDE_13` at 0.889.
- **Long documents cost recall, and window boundaries do not.** `SDE_55` scores
  0.773 on 2 400-word documents against 0.917 on 12-word ones, but all 13
  entities placed deliberately across a window seam were recovered. Length is
  the problem; chunking is not.
- **Fixed-width text leaks.** It has no adapter, because nothing in the bytes
  distinguishes a fixed-width table from aligned prose, and guessing wrong
  attributes one column's name to another's values. 28 of 249 account numbers
  survive; pinned by a strict `xfail`.
- **OCR'd leading/trailing digits are a documented recall gap**: `SDE_02` falls
  to 0.400 and `SDE_01` to 0.667 when corruption is allowed to hit an entity's
  first or last character.
- **An identifier containing no digit at all is not detected.** SDE_07/23/84
  require one, because without it their patterns match ordinary English.

### Structured input

A column header sits one line above the first cell and thousands of characters
above the last, so scanning a CSV as prose redacts the top of the file and
leaves the bottom in the clear — the worst shape of failure, because the output
looks redacted. `AmbientContext` attaches the header to the range its cells
occupy, and the format adapters supply it.

| path | gold values removed |
|---|---|
| scanned as plain text | 488 / 691 (0.706) |
| **through its adapter** | **663 / 691 (0.959)** |

The whole difference is the header-dependent SDE: bank and routing numbers go
from 0.185 to **0.888**. SSNs, cards, emails and phones score 1.000 either way.

The full per-SDE table, with 95% Wilson intervals and the placement analysis
that shows chunking is *not* the recall problem, is in
`docs/accuracy-and-latency-review.md` Part F.

## Testing

```
pytest                     # full suite; adds the model tests when one is present
pytest -m model            # + real-ONNX integration tests
pytest -m "slow or model"  # + latency ceilings and the corpus-scale gates
python tests/benchmarks/f1_harness.py --ml --cores 8   # per-SDE P/R/F1 + Wilson CIs
python tests/benchmarks/f1_harness.py --ml --json f1.json   # machine-readable
python tests/benchmarks/latency.py --ml --batch
python scripts/gen_fixtures.py               # regenerate labeled corpora (seeded)
```

CI gates are floors set at the measured value minus a margin, each documented
in `tests/benchmarks/test_f1_floor.py` with the date it was measured. Four of
them are frozen regression locks on the original corpora (structured and messy
exact-F1 1.000, OCR 0.986, ML overlap 0.974); the rest are the numbers in the
table above. One gate has no threshold at all: every detectable SDE must have
at least one gold entity somewhere, so coverage cannot silently rot.

## Documentation

- `docs/architecture.md` — pipeline, modules, offset-mapping design
- `docs/redaction-types.md` — the eight mask modes: what each gives up, which
  are reversible, where the secret lives, and the re-detection wrinkle
- `docs/sde_catalog.md` — all 85 SDEs with masks and risk metadata
- `docs/recognizers.md` — patterns, validators, context words per SDE
- `docs/performance.md` — latency numbers, threading/pool tuning guide
- `docs/formats.md` — file formats: dispatch, fidelity, encoding, the report
