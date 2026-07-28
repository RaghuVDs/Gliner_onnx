# Architecture

## Pipeline

```
text ──> normalize ──> views {std, dictation, deobf}
              │
              ├──> pattern recognizers (main thread)  ──┐
              │                                          ├──> threshold filter
              └──> GLiNER predict (bg thread)            │         │
                     └──> N windows, 1 per session.run ──┘         │
                                                          resolve_overlaps
                                                                  │
                                       propagate ──> restated ──> readback
                                       (verbatim)   (spelled)    (dictated)
                                                                  │
                                                          resolve_overlaps
                                                                  │
                                                           build_redacted
                                                                  │
                                                          RedactionResult
```

The three propagation passes run **after** resolution, so each sees the winning
label for a span rather than every candidate for it, and each is handed
everything the ones before it claimed. None of them identifies a value; all
three require one a detector already confirmed.

`Redactor.analyze` submits ML inference to a persistent single-thread
executor and scans all pattern recognizers on the calling thread while ONNX
Runtime runs (ORT releases the GIL during `Run`, so the two genuinely
overlap). Inside that submission the model fans its windows out across
`budget.ml_concurrency` threads, one window per `session.run` — batching
windows together is not just slower but *incorrect* for this export, and
`docs/performance.md` has the measurement. Results merge in window order, so
concurrency never changes an answer. Regex scanning itself is sequential —
CPython's `re` holds the GIL, so threading it buys nothing.

## Modules

| Module | Responsibility |
|---|---|
| `catalog/` | 85-SDE registry: dataclass model, literal data, validated lookup |
| `config.py` | `RedactorConfig` — frozen, validated, picklable |
| `cores.py` | `CoreBudget` — resolves `cores` into every parallel stage |
| `normalize/` | `NormalizedText` with exact char-offset mapping; confusables; de-obfuscation and dictation views |
| `recognizers/` | `PatternRecognizer` core, validators, context enhancement, global recognizers |
| `recognizers/base.py` | `ScanInput` (views + `AmbientContext`) — what a recognizer scans |
| `regions/us/` | US-specific recognizers (SSN, NANP phone, ABA, DL, passport, tax, address) |
| `ml/` | GLiNER ONNX pipeline: splitter, tokenizer, prompt tensors, chunking, decode |
| `resolution.py` | Risk-hierarchy overlap resolution (sort + sweep, O(n log n)) |
| `propagate.py` | Every other occurrence of a confirmed value — verbatim, and spelled out in the dictation view |
| `readback.py` | A confirmed value dictated aloud (`Capital T, r, zero`; `triple zero, twelve, thirty-four`) |
| `masking.py` | `MaskPolicy` render modes + single-pass segment-join builder (`docs/redaction-types.md`) |
| `crypto.py` | The package's one hashing scheme, deterministic AES-SIV, and the single path to secret material |
| `surrogates/` | Per-SDE pools of deliberately invalid stand-ins + the keyed selection |
| `engine.py` | `Redactor` facade orchestrating all of the above |
| `parallel.py` | Lazy spawn-context process pool for large batches |
| `adapters/` | File formats: dispatch, decode, the unit model, the findings report (`docs/formats.md`) |

## Offset mapping (correctness-critical)

Detection runs over `NormalizedText.text` (homoglyphs mapped, zero-width and
invisible marks stripped, any decimal digit folded to its ASCII value, NFKC
applied), but every finding is translated back through
`to_orig_start`/`to_orig_end` arrays before it leaves the engine, so
redaction splices the **original** string. Invariants (property-tested):

- `len(to_orig_start) == len(text)`; both arrays monotonic; O(1) lookup.
- ASCII input takes a vectorized identity fast path (`np.arange`).
- Derived views compose their mapping through the one they came from, so
  `john (at) gmail (dot) com` redacts the full original phrase. The chain is
  `std → dictation → deobf`: de-obfuscation is derived from the **dictation**
  view, not from the standard one, because `e-l-e-a-n-o-r dot v-a-n-c-e at
  example dot c-o-m` is only an address once both rewrites have run.
- A rewrite that matched nothing returns the view it was handed, by identity.
  `_build_views` tests `is` and omits the view entirely, which is what makes
  every derived view provably inert on text that lacks its construct.
- A derived character may map to a span **wider** than one original character,
  so `to_orig_end == to_orig_start + 1` holds for `normalize()` but *not* after
  a rewrite. Coverage — monotonic, in bounds, `end > start` — is the invariant
  redaction actually rides on.

Digit obfuscation (`1 2 3 - 4 5`, `O`/`0`, `l`/`1`) is handled inside
recognizer patterns (separator-tolerant digit atoms whose validators strip
separators, map lookalikes, then enforce exact length + checksum), not by a
lossy global rewrite. Separator-tolerant patterns anchor their first and last
characters to true digits so a stray `o`/`l` from a neighboring word can
never glue onto a number through a space.

## Messy-text / OCR tolerance (`recognizers/charset.py`)

Robustness to OCR'd / transcript text is per-entity (regex + validator), NOT
a global normalizer rewrite. Two reasons, both load-bearing:

1. **Offset exactness.** Separators and OCR letters are *matched, never
   deleted*, so `to_original` maps every character and finding spans stay
   exact with zero new offset code. A global "collapse separators between
   digits" view would emit fewer characters than it consumed and force every
   downstream consumer (recognizers, context windows, the ML tokenizer) onto
   a different string.
2. **Precision.** A global rule like "delete `.`/`!`/space between digits" or
   "map every `S`→5" would glue unrelated numbers (`"paid 12, owe 345"` →
   `12345`) and manufacture digit-runs before any validator sees them. The
   aggressive letter map (`B S G Z q`) is therefore excluded from the global
   `CONFUSABLES` table and lives only inside checksum/context-gated patterns.

### How the dictation view does not contradict this

The dictation view *does* delete separators, so it is worth being exact about
why it is not the rewrite this section rejects. Both objections are about a
**global, replacing** rewrite; the dictation view is neither.

- It is **additive, not replacing.** The standard view is still scanned, and
  `PatternRecognizer` de-duplicates the overlap by original span. So no
  downstream consumer is forced onto a different string — every recognizer that
  reads the dictation view reads `std` too, and a construction-time invariant
  enforces it. Offsets are not new code either: it uses `NormalizedText.derive`,
  the same mechanism the de-obfuscation view has always used.
- The **ML tokenizer never sees it.** GLiNER runs on `std` only. A rewritten
  view re-cuts the document into different windows, and a span's score depends
  on the window it was cut into (`docs/performance.md`).

  The model *is* shown a spelled run rejoined, and `ml/spelled.py` is careful to
  be a different thing from reading this view. It rewrites the `text` of the
  words `split_words` produced and leaves their `start`/`end` alone, so no
  offset map is involved and `to_original` is called on exactly the offsets it
  was called on before — the leak surface a rewritten view opens is never
  opened. The re-cut is real and is handled the same way: the pass is additive
  over the unmodified first pass, it runs only on windows containing a rejoined
  run, and its output is narrowed to spans that touch one. Narrowing it moved
  neither of the two measured numbers, which says the re-cut was contributing
  nothing rather than that it was safe to ignore.
- It is **not the rule described.** "Delete separators between digits" would
  indeed glue `"paid 12, owe 345"`. The dictation rule refuses that string three
  times over: the groups are two digits, not three; the run contains no dot; and
  a comma is not in its separator class. It fires only on a run of 4+ dot-bearing
  characters between two 3-digit groups, which `SEP_RUN` cannot already cross.

The general principle is unchanged and worth keeping: **precision comes from the
validator, and a widened net is only safe where one exists.** That is why the
dictation view is read by exactly the checksum-gated numeric recognizers
(`SDE_01`, `SDE_03`, `SDE_02` routing) and by no other *recognizer*. See
`docs/recognizers.md`.

One non-recognizer reads it, and it satisfies the principle rather than
excepting itself from it. `propagate.restated` looks in the dictation view for a
spelled-out restatement of a value **some recognizer already confirmed** —
`E-L-E-A-N-O-R` after `<PERSON_NAME>`. Its gate is not a checksum but is
stronger than one: it identifies nothing at all, so there is no candidate for a
validator to reject. Names, maiden names and passwords have no validator and so
could never have been added to the recognizer list; extending propagation is how
the same text gets covered without widening any net. See "Identity propagates"
in `docs/recognizers.md`.

`ml/spelled.py` is the one place a widened net is accepted with no validator
behind it, and the honest statement is that it is paid for rather than avoided.
It is not reading the dictation view — it never leaves the word list, so it adds
no offset arithmetic — but it does put a string the document does not literally
contain in front of a detector that cannot reject a wrong answer. What it buys,
over 120 documents holding a spelled name and no plain-text copy of it: 105
found becomes 120, 39 correctly labelled becomes 70, 86 whole-run spans become
120. What it costs, over 740 documents pairing real PII with a spelled acronym:
436 carrying a spurious finding becomes 492. Both numbers are pinned in
`tests/adversarial/test_spelled_ml.py`, the second as a ceiling, because the
hole GLiNER has on spelled text is narrowed by this change and is not closed by
it.

The ASCII fast path in `normalize()` is intentionally left in place: all
ASCII messiness (spaces, tabs, `!`, `..`, and the OCR letters `O l I B S G Z
q` — all ASCII) is handled at the regex+validator layer; the normalizer owns
only the non-ASCII layer (homoglyphs, zero-width, invisible marks, foreign
decimal digits, NFKC). The two compose —
`"ѕѕn 4S6-12-7B90"` → normalizer maps Cyrillic `ѕ→s`, then the aggressive SSN
pattern + `canonicalize_digits` handle `4S6…7B90`.

Gating is mechanical: `PatternRecognizer(ocr_aggressive=True)` selects the
aggressive digit class for the regex AND aggressive canonicalization in the
validator, and a construction-time assertion refuses `ocr_aggressive` unless
the recognizer is `context_required` or overrides `validate()`. See
`docs/recognizers.md` for the full conservative/aggressive split and the
per-entity map.

## GLiNER ONNX inference (no gliner/torch dependency)

Input semantics were validated empirically against the model
(`scripts/spike_onnx_io.py`) before the library was written:

1. Words split with GLiNER's whitespace splitter regex
   (`\w+(?:[-_]\w+)*|\S`) — spans inherit these boundaries.
2. Pretokenized encoding of `[<<ENT>>, label]×N + [<<SEP>>] + words`
   (`tokenizers`, Metaspace `prepend_scheme="always"` ⇒ per-word token counts
   are position-independent and cacheable).
3. Six tensors: `input_ids`, `attention_mask`, `words_mask` (sequential
   1-based index on first subtoken of each text word — the binary variant
   produces garbage), `text_lengths`, `span_idx` `(i, i+w)` for w<12,
   `span_mask` (bool).
4. Windows of ≤ `512 − 2 − prompt_tokens` text tokens, overlapping by 24
   words (> 2×max span width 12, so no detectable span straddles only window
   boundaries); windows run through the session in batches of 8.
5. Decode: sigmoid over `logits[:W]`, vectorized per-class thresholding
   (`np.argwhere`), greedy non-overlapping flat-NER selection, word span →
   normalized char span → original char span.

## Overlap resolution

Findings are sorted by dominance `(risk, −length, −score, source_rank)` and
swept greedily with a bisect neighbor check. This encodes the catalog
hierarchy: P1 SSN beats an overlapping P3 phone-shaped claim regardless of
score; at equal risk the longer span wins; deterministic pattern sources
outrank ML on exact ties.

## Parallelism model

- **Single doc:** zero pool overhead; one background thread overlaps ML with
  regex (see above).
- **Budget:** `cores` (default 2, ceiling `cpu_count - 1`) resolves once at
  `Redactor` construction into `CoreBudget(ml_threads, ml_concurrency,
  pool_workers)`. Concurrency is capped at a measured memory-bandwidth
  saturation point rather than at `cores`, and the cap is divided across pool
  workers because the bus belongs to the machine, not to a process. See
  `docs/performance.md` for the measurements behind the policy.
- **Calibration:** the saturation point is a property of the machine's memory
  bus, the model's size and the window size, so `amex_pii_redactor.calibration`
  measures it where the library runs. It never fires on its own:
  `python -m amex_pii_redactor.calibration` runs a bounded ramp and caches the
  result, and `RedactorConfig(saturation="auto")` reads it, falling back to
  `cores.DEFAULT_SATURATION` on an uncalibrated machine.
- **Batch:** below breakeven (`len(texts) < workers×4` or total < 200 KB) the
  batch runs sequentially. Above it, a lazy `ProcessPoolExecutor`
  (spawn context — forking after an ORT session exists risks deadlock) with a
  per-worker `Redactor` initializer processes the batch. Each worker resolves
  `budget.for_pool_worker()` and exports the matching `OMP/MKL/OPENBLAS`
  thread counts before onnxruntime loads, so total threads never oversubscribe
  the machine. The pool stays alive on the `Redactor` until `close()`.

## Error handling

- `ConfigError` at construction for any invalid config value.
- `ModelNotFoundError` on first ML use if model files are absent.
- `ConfigError` for the settings removed in 0.2 (`workers`,
  `intra_op_threads`, `enable_ml`), naming the replacement — a
  silently-ignored parallelism setting is worse than a crash.
- Recognizers never raise on content: pathological inputs are bounded by
  design (bounded separator repeats, digit-boundary lookarounds) and covered
  by latency-ceiling tests.
