# Accuracy & Latency Review

Point-in-time engineering review of `amex_pii_redactor` v0.1.0 (2026-07-25).
Every number below was measured on this machine (24 logical cores, WSL2,
Python 3.12.3, onnxruntime 1.27); every defect was reproduced against the
running library. Findings that could not be reproduced were discarded.

> **Reading this doc:** Part A is a correctness defect that leaks PII and
> should be fixed before anything else. Part B explains why the published F1
> numbers overstate accuracy. Parts C and D are the recall and latency
> backlogs. Part E is the prioritized roadmap.

---

## Summary

| # | Finding | Impact |
|---|---|---|
| **A1** | Overlap resolution **drops** the losing finding instead of trimming it — unredacted PII leaks | **Leak.** Reproduced 3 ways |
| **B1** | Corpora cover 11 of 35 detectable SDEs; the ML gate scores 12 name spans | "F1 = 1.000" is a regression lock, not an accuracy measure |
| **B2** | No corpus document exceeds 242 chars, so chunking is never exercised | The largest ML accuracy bug (D5) is invisible to CI |
| **C1** | README's example threshold (`SDE_55: 0.45`) leaks names — weakest true positive scores 0.333 | Copy-pasteable config that disables name redaction |
| **C2** | 10 SDEs — including person names — have **zero** coverage when `enable_ml=False` | Pattern-only mode is far weaker than it appears |
| **D1** | 12 context-required recognizers = 47% of scan time, 0 findings without their trigger | **1.5x** scan speedup, proven equivalent |
| **D5** | `max_chunk_tokens` 464 → 192 is **1.46x faster and finds more entities** | Config-only; both a latency and an accuracy win |
| **D6** | Window batching is counterproductive; ORT scales poorly to 24 cores | **2.25x** on inference when combined with D5 |
| **D10** | ~120–160 ms/window suggests the UINT8 model may be missing its int8 kernel | Untested; potentially the largest ML lever of all |

Headline: the pattern path gets **~1.35x** from one proven-equivalent change
(D1), and plausibly **~1.8x** once the smaller mechanical items land; the ML
path **~2x** measured, with a larger unexplored lever in D10. One of the
latency fixes *also* improves recall. Separately, one genuine data-leak defect
needs fixing.

> **One proposed optimization was found unsafe and must not be adopted as
> written** — the `len(normalized) == len(original) ⇒ identity offset map`
> shortcut for `normalize()`. See the warning in D3; it silently corrupts
> offsets on exactly the adversarial input this library exists to handle.

### How to reproduce

```bash
V=~/.venvs/gliner_onnx/bin/python
$V tests/benchmarks/latency.py --ml --batch     # baseline latency
$V tests/benchmarks/f1_harness.py --ml          # baseline F1
$V -m pytest -q                                 # 386 tests
```
Profiling scripts used for this review are reproduced inline in each section.

---

## Part A — Correctness defect (fix first)

### A1 [Critical] `resolve_overlaps` drops a finding instead of trimming it, leaking PII

`resolution.py:53-59` walks candidates in dominance order and **discards** any
that overlaps something already kept. There is no trimming and no re-scan, so
when two findings overlap by even one character, *everything the loser covered
outside the overlap is emitted in the clear*.

This is not theoretical. All three reproduce today:

```
in : Verified SSN 123-45-6789 and mailing 1600 Market Street Suite 300
out: Verified SSN <SSN> and mailing 1600 Market Street Suite 300
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 28 chars of address leaked

in : Auth declined. CVV 419 mismatch, trace id 550e8400-e29b-41d4-a716-446655440000 for review.
out: ... trace id <CARD_SECURITY_CODE>e<CARD_SECURITY_CODE>-e29b-41d4-a716-446655440000 ...

in : security code 419, call back 602-555-0143
out: security code <CARD_SECURITY_CODE>, call back <CARD_SECURITY_CODE>-555-0143
```

Each entity **redacts correctly on its own** — adding a second PII item makes
the first one *less* redacted, the exact inverse of the intended risk
hierarchy. Mechanism for case 1:

```
SDE_11 [13, 24) '123-45-6789'                                    score=1.00   P1
SDE_80 [20, 65) '6789 and mailing 1600 Market Street Suite 300'  score=0.90   P2
                 ^^^^ the address pattern anchored on the SSN's trailing digits
overlap = 4 chars -> P1 wins -> the entire 45-char SDE_80 span is dropped
```

**Two independent causes, both worth fixing:**

1. `resolution.py` — a loser should be **trimmed to its uncovered remainder and
   re-queued**, not dropped. Drop only when the remainder is empty or below a
   minimum width. This alone converts every case above from a leak into a
   correct double-redaction.
2. `regions/us/address.py:25` — `\b\d{1,6}\s+…` can start *inside* another
   number. Add a digit-boundary lookbehind `(?<![\d\-])`. Likewise
   `CardSecurityCodeRecognizer` (`payment_card.py:144`) matches bare 3–4 digit
   runs *inside* a GUID; it needs an isolation guard.

**Regression test to add:** for every finding dropped by the resolver, assert
that its span is nonetheless fully covered by the union of kept spans. That
invariant — *resolution may relabel, never unmask* — is the property that
matters, and nothing currently checks it.

---

## Part B — What the published F1 numbers actually measure

The scores are real, but they measure a much narrower thing than they suggest.
This matters because tuning decisions are being made against them.

### B1 [Critical] Coverage: 11 of 35 detectable SDEs

`scripts/gen_fixtures.py:127-140` defines 12 generators spanning 11 SDEs.

| corpus | docs | entities | distinct SDEs | max doc length |
|---|---|---|---|---|
| structured | 168 (48 negative) | 440 | 11 | 122 ch |
| messy | 54 | 199 | 11 | 156 ch |
| ocr | 70 | 70 | 6 | 29 ch |
| ml | 12 | 20 | **2** | 75 ch |

**24 detectable SDEs have zero gold entities anywhere** — including SDE_36
(CVV) and SDE_05 (driver's licence). SDE_36 is one of the two recognizers
implicated in the A1 leak, and nothing in CI exercises it.

### B2 [Critical] The ML gate scores 12 name spans, and the model isn't judged on the rest

Running the *same* ML corpus with the model switched off:

```
enable_ml=False : F1=0.571   SDE_55 (0 tp, 12 fn)   SDE_80 (8 tp, 0 fn)
enable_ml=True  : F1=0.974   SDE_55 (11 tp, 1 fn)   SDE_80 (8 tp, 0 fn)
```

All 8 `SDE_80` spans are found by the **regex** address recognizer. The model
is therefore evaluated on **12 person-name spans, of which 11 are correct**.
A 95% Wilson interval on 19/20 is roughly **[0.76, 1.00]** — the third decimal
of "0.974" is noise, and the CI floor of 0.70 leaves ~5 misses of slack.
**9 of the 11 ML labels are never evaluated at all** (SDE_13, 25, 46, 49, 64,
66, 77, 83, 85).

### B3 [Critical] Chunking has zero coverage — which hides the biggest ML bug

Every ML corpus document is 12–15 words; the chunk budget is 464 tokens. **No
corpus document is within an order of magnitude of a window boundary**, so
`ml/chunking.py`, the 24-word overlap, and cross-window dedup are never
exercised. Finding D5 below — that the default window size materially
suppresses detections — is invisible to the gate for exactly this reason.

### B4 [Important] The OCR corpus is generated to avoid the known OCR failure

`gen_fixtures.py:285-289` protects the first and last character of every entity
from corruption, commented *"to match the recognizers' first/last-strict
no-glue rule, so the corrupted entity stays detectable."* The recognizer
docstring calls the unprotected case a "documented recall gap." **The generator
does not sample from the failure mode it documents.** Confirmed consequence:

```
'Amex card B78282246310005'   (B for 8, leading)   -> MISS
'routing number O21000021'    (O for 0, leading)   -> MISS
'routing number 02100002l'    (l for 1, trailing)  -> MISS
'Amex card 378282246310OO5'   (interior only)      -> redacted
```

### B5 [Important] A calibration comment in the code is not true

`ml/labels.py:23-26` states the SDE_66/SDE_49 thresholds were *"Calibrated on
the labeled ML corpus."* Neither SDE has a single entity in that corpus. Those
two values (0.40, 0.45) are unmeasured constants documented as measured.

**Recommendation:** stop quoting 1.000 / 0.974 as accuracy figures. Rename them
in the docs to what they are — regression locks — and gate on a corpus with
gold entities for all 35 detectable SDEs, multi-window documents, and
real negatives before doing any further threshold tuning.

---

## Part C — Accuracy / recall gaps

Ordered by expected real-world frequency on Amex servicing data. All verified.

### C1 [Critical] The README's example threshold disables name redaction

Measured `SDE_55` true-positive scores across the ML corpus:

```
[0.333, 0.486, 0.502, 0.522, 0.538, 0.578, 0.587, 0.627, 0.645, 0.666, 0.677]
```

The weakest clears the 0.30 default by **0.033**. `README.md:47` documents
`per_label_thresholds={"SDE_55": 0.45}` as an example — applying exactly that:

```
default                       -> Call <PERSON_NAME> at <PHONE_NUMBER>, SSN <SSN>.
README example (SDE_55: 0.45) -> Call John Smith at <PHONE_NUMBER>, SSN <SSN>.
```

CI would not notice. **Fix:** delete that value from the README (or use one
below the measured floor) and add a per-label score-margin assertion.

### C2 [Critical] Pattern-only mode has no person-name coverage at all

10 of 35 detectable SDEs are **ML-only** — `SDE_13, 25, 46, 49, 55, 64, 66, 77,
83, 85`. Under `enable_ml=False` (a documented production option, and the mode
all three pattern CI gates run in) those have **zero** detection, including
**person names**. This is defensible but must be stated prominently in the
README and `docs/recognizers.md`; today it is not.

### C3 [Important] Short form-label layouts miss names

```
'Name: Emily Carter'              -> unchanged          (MISS)
'Cardmember Name:  Emily Carter'  -> <PERSON_NAME>      (hit)
'Emily Carter called about ...'   -> <PERSON_NAME>      (hit)
```

The zero-shot arm needs surrounding context; the bare `label: value` line —
the dominant shape in CRM and servicing exports — falls under threshold.
**Fix:** add a pattern arm for `(cardmember |customer |account holder )?name\s*[:=]\s*(…)`
→ SDE_55, and add form-layout documents to the ML corpus.

### C4 [Important] Only the first row under a header is protected in tabular data

```
in : ACCT NO           BALANCE
     000111222333      10.00
     000123456789      1240.55
out: ACCT NO           BALANCE
     <BANK_ACCOUNT_NUMBER>      10.00
     000123456789      1240.55        <-- leaked
```

Context windows are **character** counts (`context.py:26-40`), so only rows
within ~48 chars of the header see the trigger. A 500-row CSV redacts row 1 and
leaks rows 2–500. This is the highest-volume silent failure mode for bulk data.
**Fix:** a column-aware adapter (the `adapters/` seam already anticipates
csv/json), or propagate a header-derived context down each column.

### C5 [Important] `snake_case` / `camelCase` keys defeat multi-word context words

`context.py:19` compiles phrases with literal spaces, so `"account number"`
cannot match `account_number`:

```
{"account_number": "4012888812345678"}      MISS
{"accountNumber": "4012888812345678"}       MISS
{"routingNumber": "021000021", ...}         MISS
{"bank_routing_number":"021000021"}         HIT   (only because "bank" is standalone)
```

JSON payloads and log lines are how PII actually moves between systems.
**Fix:** normalize `[_\-.]`→space in the searched window, or emit `\W+` between
phrase tokens.

### C6 [Important] Context windows are too small for natural phrasing

| input | window | gap | result |
|---|---|---|---|
| `read me the security code from the back of the card: 419` | (32,12) | 28 | MISS |
| `Driver's License issued by the State of Arizona expires soon: D12345678` | (56,16) | 46 | MISS |
| `Account Number for the primary cardmember on this file .... 000123456789` | (48,12) | 46 | MISS |

The CVV case is near-verbatim agent script language. **Fix:** widen to ≥120
chars for context-required recognizers, or make the window line-aware.

### C7 [Important] Checksum-validated identifiers are invisible without a keyword

`RoutingNumberRecognizer` scores 0.40 against a 0.50 threshold, so a
checksum-valid ABA number with no nearby keyword is not redacted:

```
'Please send the funds to 021000021 before Friday.'  -> unchanged
```

A passing mod-10 checksum plus a valid prefix range is far stronger evidence
than 0.40 implies. Same shape: card expiry (0.40), bare-10 phone (0.35),
bare-9 SSN (0.35). **Fix:** derive base scores from validator strength rather
than hand-set constants, and add margin assertions so a 0.05 retune cannot
silently disable an SDE.

### C8 [Important] Narrow recall gaps, each cheap to close

| Gap | Example that misses |
|---|---|
| Partial-disclosure wording | `Amex ending 10005` (no "in"); `the last four of the card are 1005` |
| Masked PANs | `Card 3782-XXXXXX-10005` — still SDE_01 per the catalog ("Full/**Partial**/Scrambled") |
| 2-digit-year DOB | `DOB 04/12/85` — all four date arms hard-code `(?:19\|20)\d{2}` |
| 7-digit / international phone | `555-0143`; `+44 20 7946 0958`; `+91 98765 43210` |
| Non-US national IDs | Canadian SIN, UK NIN, Aadhaar all pass through |
| Credential without copula | `Your temporary password Hunter2x expires today` |

Note the spelled-out phone actively mis-fires: `Cell 6 0 2 5 5 5 0 1 4 3` →
`Cell 6 <SSN>` — the SSN spaced arm hijacks it and leaks a digit.

---

## Part D — Latency

### Baseline

| Path | 10 KB | 100 KB | Throughput |
|---|---|---|---|
| Pattern-only | 8.6 ms | 91 ms | ~1.1 MB/s |
| Pattern + ML | ~1 100 ms | ~11 900 ms | ~0.01 MB/s |

The ML path costs **~120x** the pattern path per byte. Fixed overhead is
already negligible (`Redactor()` 0.3 ms, `redact("ok")` 15.5 µs).

### Pattern path — where the 91 ms goes (100 KB)

| Stage | ms | % |
|---|---|---|
| **recognizer scan** | **79.13** | **86.7** |
| deobfuscation view | 5.66 | 6.2 |
| `_to_findings` | 1.99 | 2.2 |
| `resolve_overlaps` | 1.28 | 1.4 |
| `build_redacted` | 0.40 | 0.4 |
| normalize (std view) | 0.21 | 0.2 |

Scan cost is **input-independent** — clean prose costs 70 ms vs 91 ms for
PII-dense text. We pay ~0.7 ms/KB to look for things that usually aren't there.
No single recognizer dominates (top-10 of 32 = 60%), so micro-optimizing one
regex is not the lever.

#### D1 [High impact, low risk] Context-gated prefilter — **1.5x scan, proven equivalent**

12 recognizers are `context_required`: they scan the whole document with a
generic pattern (`\d{7,9}`, `[A-Za-z0-9\-]{5,19}`, 3–4 digit runs), then
discard **every** candidate because no trigger word is nearby. On a 100 KB
document they cost **34.2 ms (47% of scan time) and produce 0 findings.**

If none of a recognizer's trigger words appears *anywhere*, it cannot produce a
finding — so one cheap `search()` can skip the whole pass. Measured:

```
12 context-required scanners : 34.23 ms
one combined trigger probe   :  3.62 ms      -> 89% of that group is avoidable
```

Prototyped without modifying the library and checked for exact equivalence:

```
corpus_structured  168 docs  mismatches: 0
corpus_messy        54 docs  mismatches: 0
corpus_ocr          70 docs  mismatches: 0
corpus_ml           12 docs  mismatches: 0
15 adversarial strings       mismatches: 0
-> 304 docs, 0 mismatches (EQUIVALENT)

scan phase:  PII-dense 100KB  73.08 -> 48.97 ms  (1.49x)
             clean     100KB  57.82 -> 37.87 ms  (1.53x)
```

**Implementation:** precompile each context-required recognizer's trigger
alternation at construction (`compile_context` already exists), then in
`build_recognizers` or `PatternRecognizer.analyze` short-circuit when
`probe.search(view.text_lower) is None`. Worst case (all triggers present) adds
one early-exiting `search` per recognizer. **End-to-end pattern path: ~1.35x.**

#### D2 [Medium] The de-obfuscation view is built on every call — 5.66 ms/100 KB

Only `EmailRecognizer` reads it. A naive "is obfuscation present" probe does
*not* work, because `deobfuscate.py:20` rewrites every `" at "` between word
characters — ordinary prose like `"required at this time"` triggers it. That
same looseness also mis-spans real addresses:

```
'reach me at john dot smith at example dot com'
  -> 'reach <EMAIL_ADDRESS> at example dot com'      # domain left in the clear
```

**Fix both at once:** require the bare ` at ` / ` dot ` rewrite to sit inside a
plausible email shape (or prefer the rightmost `at`). That improves correctness
*and* makes a cheap skip-probe viable — worth ~6% of the pattern path.

#### D3 [Medium] Non-ASCII text falls off a cliff — and the cost is per *run*, not per character

`normalize()` has a vectorized ASCII fast path (`normalizer.py:118`) but falls
back otherwise. Measured on 1 MB documents:

| input | non-ASCII chars | ASCII runs | ms | vs fast path |
|---|---|---|---|---|
| pure ASCII | 0 | — | **2.8** | 1.0x |
| ASCII + **one** em-dash | 1 | 1 | **10.0** | 3.6x |
| smart quotes (~1 in 60 ch) | 16 786 | 7 195 | **20.2** | 7.3x |
| 7 % accented (`café`, `naïve`) | 79 135 | 79 135 | **211.3** | **76x** |

The driver is **~2.7 µs per ASCII run**, not per character —
`normalizer.py:137-139` allocates `np.arange(ms, me)` *and* `idx + 1` for every
run. Scattered accents fragment the document into tens of thousands of runs,
each paying two NumPy allocations. One smart quote anywhere is enough to leave
the fast path entirely, and real transcripts (and any customer with an accented
name) hit this constantly.

**Fix:** avoid the per-run array construction. When every character maps 1→1,
the offset map is exactly `arange(n)` and no per-run work is needed at all.

> **⚠ A tempting version of this fix is wrong.** The obvious guard — "if
> `len(normalized) == len(original)`, use an identity map" — is **unsafe**. A
> dropped zero-width character and an expanding ligature cancel in total length
> while shifting every offset:
>
> ```
> in='​ﬁ' (len 2) -> out='fi' (len 2)   equal length, but
> to_orig_start = [1, 1]                      not [0, 1]
> ```
>
> Fuzzing found **183 of 477** equal-length cases with a non-identity map. Since
> a wrong offset map redacts the wrong characters — leaking PII while *appearing*
> to redact — this must be guarded on **"every character maps 1→1"** (no drops,
> no expansions), not on total length. That stronger guard tested clean (294
> cases, 0 non-identity). Gate any change here on an offset fuzz test that
> includes zero-width characters and ligatures **together**.

### ML path — where the ~1 100 ms goes (10 KB)

| Stage | ms | % |
|---|---|---|
| **`session.run`** | **1 082** | **73** |
| `build_batch_inputs` | 5.7 | 0.4 |
| `count_tokens_per_word` | 2.5 | 0.2 |
| `decode_logits` | 0.8 | 0.1 |
| `split_words` | 0.7 | 0.05 |

Inference dominates; the Python around it is noise. Per-op breakdown from the
ONNX Runtime profiler is the interesting part:

| op | % | |
|---|---|---|
| `Expand` | 22.0 | ⎫ |
| `Where` | 10.8 | ⎬ **span-representation machinery ≈ 50%** |
| `GatherElements` | 9.7 | ⎪ |
| `Transpose` + `Tile` | 7.3 | ⎭ |
| `DynamicQuantizeMatMul` | 17.7 | ⎫ |
| `FusedMatMul` + `MatMul` + `MatMulIntegerToFloat` | 11.2 | ⎬ **all transformer matmuls ≈ 29%** |

**Half the inference cost is building span representations, not running the
transformer.** The model scores `W × max_width` spans per window, and
`max_width` is 12 — while gold ML entities in the corpus are at most **3 words**
(distribution: 2 words ×12, 3 words ×8).

#### D4 [Blocked] `max_width` cannot be reduced at runtime

Passing fewer span widths fails — the value is baked into the exported graph:

```
Reshape node '/core/span_rep_layer/.../Reshape_2':
  input shape {1, 3390, 768} cannot be reshaped to {1, 339, 12, 768}
```

**Re-exporting the ONNX model with `max_width=4–6`** should remove a large share
of that ~50%, since Expand/Where/GatherElements scale with span count. This is
the single largest remaining ML win but requires a model export step, not a
config change. Validate recall on multi-word addresses before adopting.

#### D5 [High impact, config-only] Smaller windows are faster **and** more accurate

Span-head cost is superlinear in window size:

| window | ms | ms/word |
|---|---|---|
| 84 words | 19.9 | 0.236 |
| 169 words | 42.2 | 0.250 |
| 254 words | 69.1 | 0.272 |
| 339 words | 125.1 | **0.369** |

So the current 464-token budget is the *expensive* end of the curve. Sweeping
`max_chunk_tokens` end-to-end on a 10 KB document:

| budget | windows | ms | speedup | findings |
|---|---|---|---|---|
| **464 (default)** | 6 | 1 093.7 | 1.00x | **46** |
| 256 | 12 | 839.7 | 1.30x | 82 |
| **192** | 16 | **748.9** | **1.46x** | **84** |
| 128 | 26 | 748.2 | 1.46x | 90 |
| 96 | 42 | 962.3 | 1.14x | 116 |

The **finding count roughly doubles** as windows shrink. That is not noise —
on a name-rich document the default budget finds one entity and a 192-token
budget finds seven:

```
budget=464 : 6 findings   {SDE_49: 1}
budget=192 : 27 findings  {SDE_55: 3, SDE_49: 1, SDE_80: 2, SDE_85: 1}
found only by 192: 'John Smith', 'Maria Gonzalez', 'Wei Chen',
                   '742 Evergreen Terrace', '742 Evergreen Terrace, Springfield'
found only by 464: (none)
```

**The default window size is suppressing real detections**, and because no
corpus document is longer than 242 characters (B3), the F1 gate cannot see it.
Lowering the default to ~192 is a one-line config change that is simultaneously
1.46x faster and materially higher-recall. **Do this after adding multi-window
documents to the corpus**, so the gain is measured rather than assumed.

#### D6 [High impact] Batching hurts; window concurrency helps

`ml/gliner.py` batches 8 windows per `session.run` (`_RUN_BATCH = 8`). Measured
per-window cost:

| batch | ms/window |
|---|---|
| 1 | **138.1** |
| 4 | 153.3 |
| 8 | 156.8 |
| 16 | 162.1 |

Batching is **14% *slower* per window** — it pads to the longest window and
inflates the span tensor without improving throughput. Meanwhile ORT scales
poorly within a single run (24 threads buys only 3x over 1 thread: 367 → 119 ms).
Running windows **concurrently over one session with fewer threads each** wins:

```
current: 1 batched run of 6 windows, intra_op=default : 1 148 ms
best   : intra_op=8, 6 concurrent workers            :   745 ms   (1.54x)
```

Combined with D5:

| config | ms | vs baseline |
|---|---|---|
| budget=464, batched, default threads (**current**) | 1 148 | 1.00x |
| budget=464, intra_op=8, 6 workers | 745 | 1.54x |
| budget=256, intra_op=8, 6 workers | 572 | 2.01x |
| **budget=192, intra_op=8, 6 workers** | **511** | **2.25x** |

**~2x end-to-end on the ML path.** ONNX Runtime sessions are safe for
concurrent `Run` calls, so this is a change to `_run_batch` plus session
options — no new dependency. Thread budget must stay coordinated with
`parallel.py`, which already divides cores across process-pool workers.

> **Follow-up (0.2): batching was not merely slow, it was incorrect.** While
> implementing this item, a padded batch was found to be **row-dependent** —
> two windows of different lengths in one `session.run` change each other's
> logits. With row 0's six input tensors byte-identical, swapping only the
> *content* of the neighbouring row moved row 0's logits by 1.57 (0.128 in
> probability), enough to push a real person name under the 0.30 threshold.
> Equal-length rows batch exactly, so the fault is padding, not the batch
> dimension itself. On a 400-repetition document this cost real recall:
> 758 of 1200 gold spans batched versus **973 unbatched**. Fixed in
> `feat: core budget` by issuing one window per `session.run`; pinned by
> `tests/integration/test_ml_windows.py`. See `docs/performance.md`.

#### D7 [Medium] Non-context recognizers with mandatory literals also scan blindly

D1 covers the 12 `context_required` recognizers. A further group is *not*
context-required but still has a **mandatory literal** without which the
pattern cannot match — and each scored 0 matches on the benchmark corpus while
burning real time (~100 ms/MB combined):

| recognizer | cost /100 KB | mandatory anchor |
|---|---|---|
| `SecurityQaRecognizer` | 4.60 ms | `security` \| `secret` \| `challenge` \| `maiden name` \| … |
| `GeoCoordinatesRecognizer` | 1.62 ms | `,` **and** a `\d\.\d\d\d` run |
| `OtherPartialPanRecognizer` | 1.36 ms | `visa` \| `mastercard` \| `discover` \| `jcb` |
| `Ipv6Recognizer` | 1.33 ms | `:` |
| `TrackDataRecognizer` | ~0.9 ms | `%B` or `;` |
| `AmexPartialPanRecognizer` | ~0.6 ms | (`amex`\|`card`) **and** (`ending in`\|`last `) |
| `PasswordRecognizer` | ~0.4 ms | `pass` \| `pwd` \| `pin` |

`"@" in text` costs **0.0005 ms/MB** — five orders of magnitude below the pass
it would gate. Add an optional `prefilter: tuple[str, ...]` to
`PatternRecognizer`, checked once per view. **Only take the phrase-anchored
ones**; `.` and `-` (IPv4, GUID) are near-universal and would gate nothing.
Unlike D1 this is hand-written per recognizer, so a wrong literal silently
costs recall — add a generated test asserting every corpus positive for an SDE
passes its own prefilter.

#### D8 [Low effort] Two recognizers scan the identical compiled regex twice — ~24 ms/MB

`AmexPanRecognizer` and `OtherPanRecognizer` both use
`_pan_candidate(aggressive=True)`. Verified they hold the **same compiled
object** (Python's `re` cache), yet each runs its own `finditer` — 324 matches
each per 100 KB, with `canonicalize_digits` run twice per candidate. Their
validators (`is_amex_pan` / `is_other_network_pan`) are disjoint, so merging
into one pass that fans matches to both validators is mechanical. Gate on the
structured and OCR corpora, which cover SDE_01/SDE_03 at 1.000.

#### D9 [Low effort] `_to_findings` recomputes per-SDE config per finding — ~17 ms/MB

`engine.py:126-152` costs ~1.3 µs per finding. Two avoidable parts:

- `engine.py:139` — `if not cfg.is_enabled(r.sde_id): continue` is **provably
  dead**. `build_recognizers` already filters by the same predicate
  (`recognizers/__init__.py:16`) and `GlinerOnnxModel` filters labels
  identically, so no finding can ever fail it. Verified under both default and
  restricted `enabled_sdes`.
- `per_label_thresholds.get(...)` and `mask_for(...)` (another registry lookup)
  recompute a constant for every finding. Precompute a
  `{sde_id: (threshold, mask)}` map once in `__init__`.

#### D10 [Correctness of documentation] The ML thread handoff buys ≈0 %, and may be net-negative

`engine.py:67-74` submits ML to a background thread so regex can overlap it.
`docs/architecture.md` calls this "the one place threads genuinely help." The
measurement does not support that: ORT is **99.4 %** of ML latency, so the
overlap window is bounded by the pattern scan — **≤1 %** of the ML-enabled call.

Worse, it can cost more than it saves. `ml/session.py:51-52` only sets
`intra_op_num_threads` when the config value is non-zero, and the default is 0
— so ORT claims every core and the regex thread then steals one. On a low-core
box that is a ~25 % haircut on the term that is 99 % of the time, to overlap the
term that is 1 %.

**Fix:** run ML inline, or keep the thread and reserve a core explicitly. Either
way, correct the claim in `docs/architecture.md`.

**Bigger question this raises:** ~120–160 ms per window for a 6-layer
DeBERTa-v3-small is slow for this hardware, which is characteristic of a
dynamically-quantized model falling back to QDQ rather than hitting a true int8
kernel. **Benchmarking an fp32 or fp16 export against `model_quint8.onnx` is
the highest-value ML experiment available** — it could dwarf every other item
here for ML-enabled callers. The repo ships only the UINT8 variant today.

#### D11 [Low effort] ML input construction: vectorize spans, cache the prompt

Small next to ORT, but free:

- **`ml/prompt.py:77-83`** builds `span_idx`/`span_mask` with a Python triple
  loop — ~27 000 iterations and **3.2 ms per batch**, 45 % of
  `build_batch_inputs`. A `np.repeat`/`np.tile` construction is bit-identical at
  **0.09 ms** (**34x**).
- **The label prompt is re-tokenized every window** (`prompt.py:41,44`) — ~7 %
  of each window's tokens, redone per window, despite `ml/tokenizer.py`
  documenting that counts are position-independent.
- **The document is tokenized ~2.1x**: once for `count_tokens_per_word`
  (ids discarded), then again per window.
- **Padding waste ~10 %** — sorting windows by length before batching recovers
  most of it, and is safe because results are keyed by `(sde_id, start, end)`.

#### D12 [Low effort] `resolve_overlaps` — 50 ms/MB, with a latent O(n²)

At 26 k findings the resolver costs ~50 ms, mostly in the dedup dict and the
dominance sort. The `insort` into `kept_starts` (`resolution.py:58`) is
genuinely O(n²) but measures only 1.8 ms at 26 k — it becomes a real problem
around 250 k findings (10 MB documents), at roughly 180 ms.

A boolean occupancy array over the text is exactly the same predicate ("does
any kept interval overlap this span?") and measured **14.7 ms** for the same
26 k findings, in O(total span length). It also removes `kept_starts` /
`kept_by_start` entirely. **Note this interacts with fix A1** — implement the
trimming semantics first, then optimize the structure underneath it.

#### D13 [Low effort] Allocation churn

- The `seen` dedup dict (`base.py:107`) is allocated per recognizer per call but
  is **unreachable for ~20 of 32 recognizers** — a single-pattern, single-view
  recognizer over an identity-mapped view yields non-overlapping spans that
  cannot collide. Guard with `if len(self.patterns) > 1 or len(self.views) > 1`.
- `canonicalize_digits` (`charset.py:68`) builds a per-character list
  comprehension then joins then translates, at 0.63 µs per candidate. Two
  chained `str.translate` calls do the same work entirely in C.

---

## Part E — Prioritized roadmap

| # | Change | Type | Measured win | Risk |
|---|---|---|---|---|
| 1 | **A1** — trim losers in `resolve_overlaps`; anchor `address.py`; isolate CVV | Correctness | Closes a PII leak | Low; add the coverage invariant test |
| 2 | **C1** — remove the README's `SDE_55: 0.45` example | Correctness | Closes a config-induced leak | None |
| 3 | **B1–B5** — corpus for all 35 SDEs, multi-window docs, unprotected OCR, real negatives | Evaluation | Makes items 5, 9, 11 measurable | None; must precede tuning |
| 4 | **D1** — context-gated prefilter | Latency | **1.5x** scan / ~1.35x path | Very low — proven equivalent on 304 docs |
| 5 | **D5 + D6** — chunk budget ~192, drop batching, concurrent windows | Latency + accuracy | **2.25x** inference, more findings | Medium — re-tune thresholds after |
| 6 | **D8 + D9 + D13** — merge the duplicate PAN pass, precompute per-SDE config, guard `seen` | Latency | ~55 ms/MB, all mechanical | Very low — semantics-preserving |
| 7 | **C2/C3** — document pattern-only gaps; add a `name:` pattern arm | Accuracy | Closes the biggest name gap | Low |
| 8 | **D10** — benchmark fp32/fp16 export vs `model_quint8.onnx`; fix the threading claim in the architecture doc | Latency | Unknown, plausibly large | Low to measure; export is the cost |
| 9 | **C4/C5/C6** — line-aware context windows, key normalization, wider windows | Accuracy | Highest-volume silent failures | Medium — watch precision |
| 10 | **D2 + D7** — de-obfuscation prechecks, literal-anchor prefilters | Latency + accuracy | ~135 ms/MB | Low–medium; per-recognizer care in D7 |
| 11 | **C7/C8** — derive scores from validator strength; close the narrow gaps | Accuracy | Broad recall | Medium |
| 12 | **D3** — remove the per-run array cost in `normalize()` | Latency | Up to 76x on accented text | **Medium-high** — offset map is the leak surface; see the D3 warning |
| 13 | **D11 + D12** — vectorize span construction, cache prompt ids, occupancy-array resolver | Latency | ~35 ms/MB + removes a latent O(n²) | Low; do D12 *after* A1 |
| 14 | **D4** — re-export the model with `max_width=4–6` | Latency | Targets ~50% of inference | High — needs export tooling + revalidation |

**Sequencing notes**

- **Item 3 gates item 5.** Item 5 changes *which entities are found*; the current
  gate scores the old and new behaviour identically at 0.974, so without a
  corpus that spans windows the improvement cannot be distinguished from noise.
- **Item 1 gates item 13.** The occupancy-array resolver in D12 rewrites the
  same code A1 must fix; land the trimming semantics first, then optimize
  underneath them.
- **Items 4 and 6 are safe to land immediately** — D1 is validated equivalent on
  304 documents, and D8/D9/D13 are semantics-preserving by construction.
- **Item 12 deserves disproportionate review.** It is the largest single latency
  multiplier in the list and touches the offset map, which is the mechanism that
  keeps redaction aligned with the original text. A wrong map here does not
  crash — it silently redacts the wrong characters.

### What is already good

Worth preserving through any refactor: the offset-mapping design (detection on
a normalized view, redaction spliced into the original) is correct and
property-tested; validators genuinely gate the OCR-tolerant patterns; risk
hierarchy in resolution is the right model (it just needs trimming); the
adapters/regions seams are in the right places; and fixed per-call overhead is
already negligible. None of the findings above require an architectural change.
