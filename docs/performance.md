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
| 1 KB | 0.9 | 0.59 | 0.72 | 0.86 | ~1.6 MB/s |
| 10 KB | 5.6 | 5.02 | 5.35 | 5.47 | ~2.0 MB/s |
| 100 KB | 51 | 49 | 52 | 54 | ~2.0 MB/s |
| 1 MB | 545 | 558 | 620 | 647 | ~1.8 MB/s |

Linear in input size (all scanning is single-pass; overlap resolution is
O(n log n); redaction build is a single segment join). No model load, no
ONNX dependency touched at runtime.

### Where the pattern path stands

`tests/benchmarks/pattern_latency.py` is the fixed set of documents every
change to this path is judged on — prose, camelCase field data, accented text
and 1 MB — median of 7 warm runs. Reproduce with:

```
python tests/benchmarks/pattern_latency.py
```

| document | after the context prefilter | now | |
|---|---:|---:|---|
| prose, 200 KB | 129.7 ms | **99.0 ms** | 1.31x |
| camelCase field data, 200 KB | 190.5 ms | **150.9 ms** | 1.26x |
| non-ASCII (7 % accented), 200 KB | 139.8 ms | **86.5 ms** | 1.62x |
| prose, 1 MB | 695.6 ms | **539.7 ms** | 1.29x |

Both columns measured back to back on the same machine, alternating the two
trees so drift cancels. Together with the context prefilter that preceded
them, prose is 177 ms → 99 ms, **1.78x**.

Four changes got there, each with its own differential proof and each
documented below: the mechanical scan shortcuts, the literal-anchor
prefilters, the de-obfuscation gating, and `normalize()`'s non-ASCII path. The
F1 gates are unchanged throughout — structured 1.000, messy 1.000, OCR
0.986 — which is the point: none of these is allowed to be a recall trade.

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

### Mechanical shortcuts on the scan path

Four changes that provably cannot alter a finding, each proven by a
differential run against a reimplementation of the code it replaced
(`tests/unit/test_scan_shortcuts.py`), over all four labeled corpora plus 38
adversarial strings:

| change | what it removes | prose | camelCase |
|---|---|---:|---:|
| shared PAN candidate pass | one of two identical `finditer` passes | 1.02x | 1.01x |
| single-pattern dedup shortcut | the `seen` dict for 20 of 32 recognizers | 1.00x | 1.01x |
| fused canonicalization table | a per-character list comprehension | 1.03x | 1.03x |
| precomputed per-SDE policy | 3 mapping lookups per finding | 1.01x | 1.00x |
| **all four** | | **1.06x** | **1.05x** |

Individually most of these sit at or under the run-to-run noise on this box;
they are worth having together and as a group, not as separate levers.
Measured by interleaving the two variants run-by-run so machine drift cancels.

Two of them rest on arguments worth stating:

- **The dedup dict is not always removable.** A recognizer with one pattern and
  one view can still emit the same *original* span twice, because an expanding
  normalization folds two normalized spans onto one original one (`ﬁ` -> `fi`).
  What makes the shortcut sound is that `finditer` yields ordered
  non-overlapping spans and `to_original` is monotonic, so a repeat can only
  ever be the immediately preceding emission — which `out[-1]` answers. Two
  patterns or two views interleave arbitrarily and keep the dict.
- **The enablement check in `_to_findings` was dead, not redundant.** A
  disabled SDE never gets a detector: `build_recognizers` filters on exactly
  that predicate and `GlinerOnnxModel` filters its label list on it, so no raw
  finding can carry a disabled SDE id.

### Literal-anchor prefilters

The context prefilter only helps `context_required` recognizers. Five others
carry a **mandatory literal** in every one of their patterns — no `ending in`,
no partial-PAN disclosure; no `pass`/`pwd`/`pin`, no credential — and scanned
the whole document to discover that. Declaring the literal turns each into one
search. Per 200 KB of prose:

| recognizer | anchors | without | with |
|---|---|---:|---:|
| `SecurityQa` | security, secret, challenge, maiden name, … | 10.13 ms | 0.51 ms |
| `AmexPartialPan` | ending in, ends in, last four, last 4, last 5 | 3.69 ms | 0.55 ms |
| `OtherPartialPan` | (same) | 2.86 ms | 0.54 ms |
| `Password` | pass, pwd, pin | 1.74 ms | 0.05 ms |
| `SsnPartial` | ending in, ends in, last four, last 4 | 0.92 ms | 0.51 ms |

End to end: prose **1.17x**, camelCase **1.10x**, non-ASCII **1.11x**.

Two things decide whether an anchor is worth declaring at all:

- **The literal must be unreachable by the engine's own prescan.** `TrackData`
  has a mandatory `%B`/`;` too, but both patterns *begin* with it, so `re`
  already scans for it and the whole recognizer costs 0.06 ms. It is not
  anchored. The wins above all come from literals sitting behind an
  alternation or a lookbehind.
- **The probe must not cost what it saves.** Run `IGNORECASE` over the cased
  text — the obvious choice, since the patterns are `IGNORECASE` — and the
  10-phrase `SecurityQa` probe costs **8.0 ms**, eating the entire saving; a
  case-insensitive alternation cannot use the literal prescan. Run it over the
  precomputed `text_lower` and it costs **0.5 ms**.

That last one is a correctness question, not just a speed one: `str.lower` and
`re.IGNORECASE` do not agree on every character. `re` folds `ı` (U+0131) and
`İ` (U+0130) onto `i`, and `ſ` onto `s`, while `str.lower` leaves them alone —
so `pın is 1234` matches the recognizer's pattern but not a naive lowercase
probe. `AnchorMatcher` therefore holds two patterns, exactly as
`ContextMatcher` does: a plain alternation for documents whose lowered view is
pure ASCII, and one that spells those characters out for everything else. The
divergent code points are enumerated exhaustively over all 1.1 M in
`test_anchor_prefilter.py`, not by example.

An anchor is hand-written, so unlike the context prefilter a wrong one is a
silent non-detection with nothing to derive it from. Two generated tests guard
that: every positive from all four labeled corpora, the adversarial set and
**every string literal in the functional recognizer tests** must produce
identical findings with the prefilter on and off; and every candidate an
anchored pattern produces must literally contain one of its anchors, which is
what makes the probe a necessary condition rather than a correlation with
today's corpus.

### The bare " at " de-obfuscation rule

`" at "` is ordinary English, and rewriting every one of them to `@` was both
the largest wasted term in view construction and a source of wrong spans:

```
in : reach me at john dot smith at example dot com
old: reach <EMAIL_ADDRESS> at example dot com     <- domain left in the clear
new: reach me at <EMAIL_ADDRESS>

in : contact me at john.smith@example.com
old: contact <EMAIL_ADDRESS><EMAIL_ADDRESS>       <- a second @ spliced in
new: contact me at <EMAIL_ADDRESS>
```

The bare form now fires only where an address is plausible: a word before it,
a host with an alphabetic TLD after it, and no *later* `" at "` competing for
the same address. The bracketed forms (`(at)`, `[dot]`) stay loose — prose
does not contain them, so they cost nothing in precision.

Rule order became load-bearing: the dot rules run first, so `example dot com`
is already `example.com` when the at-rule looks for a host to its right.

On 200 KB of servicing prose this removes 649 spurious rewrites per document,
which is what lets the view be dropped entirely (below): `deobfuscate` falls
from 19.4 ms to 9.9 ms, and the whole path from 121 ms to 105 ms.

Differential over 355 documents — all four labeled corpora, the adversarial
set and 14 de-obfuscation cases — changed exactly the two shown above, both
from wrong to right. No corpus document changed.

### Gating the de-obfuscation view

The view was built for every document whether or not any rule could fire, at
19.4 ms per 200 KB. Two skips, in order of how much they remove:

- **Per rule.** Each rule declares a literal that every one of its matches must
  contain — `" at "`, `" dot "`, or one of `([{`. Checked with
  `str.__contains__` (0.03 ms) instead of a regex pass (2–3 ms). The bare rules
  spell their separator `' '+` rather than `\s`, so the substring is exact.
- **Per view.** `derive` returns the input unchanged when no rule matched, and
  the engine then omits the view entirely. That also removes `EmailRecognizer`'s
  second pass, which was scanning a byte-identical copy of the standard view
  and having its duplicate spans thrown away by dedup.

| document | before | after | |
|---|---:|---:|---|
| prose | 155 ms | **147 ms** | 1.05x |
| camelCase field data | 186 ms | **164 ms** | 1.13x |
| non-ASCII | 121 ms | **109 ms** | 1.11x |

Omitting the view is safe only because a recognizer that reads the
de-obfuscated view must also read the standard one; `PatternRecognizer`
rejects any other combination at construction, so the invariant cannot decay.
Differential with both gates disabled: identical findings on all 362
documents.

### `normalize()` on non-ASCII text

`normalize()` used to walk the document run by run and allocate two NumPy
arrays per ASCII *run*, so cost tracked how finely the non-ASCII characters
chopped the document up rather than how many of them there were. Scattered
accents are the worst case for that, and a customer with an accented name is
not an edge case. It now walks only the characters that actually change:

| input (1 MB) | ASCII runs | before | after | |
|---|---:|---:|---:|---|
| pure ASCII | — | 8.6 ms | 8.6 ms | 1.00x |
| ASCII + one em-dash | 1 | 13.8 ms | 12.7 ms | 1.09x |
| ASCII + one zero-width space | 1 | 7.6 ms | 10.2 ms | **0.75x** |
| smart quotes (~1 in 60) | 6 493 | 26.9 ms | 14.8 ms | 1.85x |
| ligature every 60 chars | 3 247 | 17.1 ms | 14.1 ms | 1.21x |
| **7 % accented** | 47 057 | **138.9 ms** | **10.9 ms** | **12.8x** |

The one regression is honest and bounded: finding the document's distinct
characters is a flat `set(text)`, 2.8 ms/MB regardless of density, and a
document with a single non-ASCII character has almost nothing for it to save.
Building that set from the non-ASCII characters alone would be cheaper there
and would materialize one string object per character on a document written in
a non-Latin script, which is the worse failure. Break-even is around a thousand
non-ASCII characters per MB.

Three tiers, in order of how much work they avoid:

1. **Pure ASCII** — returns immediately, as before.
2. **Every character maps 1→1** — no drop, no expansion, so nothing shifts and
   the offset map is exactly `arange(n)`. Accented text lands here and is not
   rewritten at all (`é` is already NFKC), which is where the 12.8x comes from.
3. **Something drops or expands** — the map is built, but unchanged stretches
   are *views* into one shared `arange` rather than a fresh allocation each.

> **The guard in tier 2 is "one character in, one character out", never
> `len(normalized) == len(original)`.** Those are different conditions: a
> dropped zero-width character and an expanding ligature cancel in total length
> while shifting every offset between them. `"​ﬁ"` → `"fi"` has equal
> length and maps to `[1, 1]`, not `[0, 1]`. Fuzzing found 183 of 477
> equal-length cases with a non-identity map. A wrong map here does not
> crash — it redacts the wrong characters, leaking the entity while the output
> looks redacted.

The two Unicode-evasion rules land in different tiers, which is why one of them
is free and the other is not. Folding any decimal digit to its ASCII value is
1→1, so a document whose only non-ASCII characters are foreign digits stays in
tier 2 and still gets `arange(n)`. Stripping an invisible mark is 1→0, so it
drops to tier 3 exactly as a zero-width character already did — and it can
cancel against an expanding ligature the same way, so `"<U+FE0F>ﬁ"` is pinned
alongside `"<U+200B>ﬁ"` as an equal-length string whose map is not the identity.

`tests/unit/test_normalize_offsets.py` is the deliverable, not the speedup:
6 000 generated strings mixing zero-width characters, ligatures, bidi marks,
homoglyphs, fullwidth forms, combining marks, foreign decimal digits and
invisible marks are asserted bit-identical
against the previous implementation (text, lowercase, both offset arrays); the
map invariants are checked on all of them; `original[f.start:f.end] ==
f.matched_text` is checked for every finding; and 1 200 obfuscated entities are
redacted and then re-scanned to prove the digits are actually gone rather than
merely masked somewhere nearby.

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

### Sentence- and paragraph-aware boundaries: rejected, and the premise with them

The two strategies the chunker does not implement. Both were built behind a
`chunk_snap` knob, measured on all twelve corpora on both paths, and removed.
Nothing here ships; what follows is why, and why the motivating measurement was
wrong before the strategies were.

**The premise was that the loss is at the edges. It is not.** The brief for this
work reported, over `corpus_multiwindow` (10 documents, 280 gold entities),
0.982 detection within 300 characters of a window edge against 1.000 well
inside one. Re-measured on the shipping configuration, under both readings of
"near an edge" — the best framing any containing window gives an entity, and
the raw distance to the nearest cut — the gap is not there:

| bucketing | near an edge | well inside |
|---|---|---|
| best framing over containing windows | 74/77 = **0.961** | 199/203 = **0.980** |
| distance to the nearest interior cut | 70/73 = **0.959** | 203/207 = **0.981** |

There are seven misses, not three, and the interior is not clean. More to the
point, **three of the seven are not misses**: `SDE_82` phone numbers returned at
byte-identical offsets under `SDE_80`, so the characters are redacted and the
harness is counting a label disagreement. A fourth is `Elena Duarte` returned as
`Elena` — 7 characters, and the only real leak in the set.

The remaining three are the `SDE_49` employer names the brief names, and they
sit **979, 1019 and 1099 characters from the nearest cut** — as deep inside a
window as this corpus gets. Scored in isolation they are 0.872 and 0.812 against
a 0.45 threshold. So the mechanism is long-context dilution, which is what
`rescore_floor` already documents, and *not* a ragged edge. No boundary strategy
can reach them, because moving a cut a few words does not change where they sit.

**Measured anyway.** `boundary_words` finds sentence and paragraph starts;
`chunk_words` pulls each cut backwards onto one within `chunk_snap_words`.
Backwards only, so an overlap can grow but never shrink and containment holds by
construction. Tolerance is not a guess: in `corpus_multiwindow` the mean gap
between sentence starts is 11 words and the maximum is 15, so 32 always finds a
boundary and windows shrink by single-digit words.

| variant | `SDE_49` recall | chars in the clear, per-call | chars in the clear, packed | multiwindow P / R / F1 | 30 KB | 80 KB |
|---|---:|---:|---:|---|---:|---:|
| **shipped (no snap)** | 0.850 | – | – | 0.986 / 0.975 / 0.980 | **1.00x** | **1.00x** |
| sentence, 32 words | **0.800** | **45** | **205** | 0.982 / 0.971 / 0.977 | 1.03x | 0.96x |
| paragraph, 32 words | 0.850 | 0 | **147** | 0.986 / 0.975 / 0.980 | 1.02x | 1.01x |
| `rescore_floor=0.55` | **1.000** | 0 | 0 | 0.767 / 0.989 / 0.864 | 0.30x | 0.46x |

"Chars in the clear" is the metric the rejections above use — characters the
shipped scan redacts that the variant leaves readable — and it is computed by
*coverage*, not by span identity, so a value returned under a different SDE id
or at a wider span does not count as lost. That distinction turns out to decide
the table: every one of `rescore_floor`'s five apparently-dropped spans is a
relabel at identical offsets (`SDE_84` → `SDE_13`, `SDE_68` → `SDE_13`) or a
widening (`Elena` → `Elena Duarte`), and the three that really do vanish are
false positives (`agent` as a person name, the literal word `Iban`).

**Sentence-aware loses the entities it was built to recover.** It recovers one
of the three `SDE_49` names and breaks two others that the shipped chunker
finds, taking `SDE_49` recall from 0.850 **down** to 0.800 and leaving 45
characters of employer name in the clear on the per-call path. This is the
`max_chunk_words` result exactly: a re-cut moves borderline scores in both
directions, and one of those directions is a leak.

**Latency is not the objection.** Both strategies are inside noise end-to-end —
the snap costs one extra window on 80 KB — so the brief's second concern does
not materialise. The objection is entirely the first one.

**The packed-adapter path is where it does real damage, for the opposite reason
to the one expected.** The brief anticipated that packed tabular data has no
sentence boundaries and asked that the strategy degrade gracefully. It has the
opposite problem: `driver.UNIT_SEP` is a newline and `GROUP_SEP` is twenty-five
of them, so packed data is boundary-**saturated**, every cell is a paragraph
start, and snapping re-cuts every window in the batch. Paragraph mode is
completely inert on the per-call corpora — zero findings changed across all
twelve — and still leaves 147 characters in the clear once packed, including
`Bank of America`, `Bramble & Vine Catering`, `t.bergstrom` and
`Halcyon Dental Group`. Sentence mode leaves 205. Both are worse than the 152
characters that made `max_chunk_words` off-by-default and comparable to the 444
that deleted the per-cell cache.

**Against the alternative, it is not close.** `rescore_floor=0.55` takes
`SDE_49` recall to 1.000, recovers the `Elena Duarte` widening, and leaks
**nothing** on any corpus on either path — because it never re-cuts the primary
pass, which is the structural property the whole section above is about. Its
price is precision and time, both larger than previously recorded:
`corpus_multiwindow` precision falls 0.986 → 0.767 on 81 new `SDE_66`
occupation findings (`compliance reviewer`, `team lead`), and it costs **3.3x**
on 30 KB and **2.2x** on 80 KB, not the "one extra inference per near-miss" its
docstring implies. It remains off by default and remains the right tool for this
gap.

So: no boundary strategy ships. The `SDE_49` gap is real, it is a long-context
dilution problem, and `rescore_floor` is the lever that addresses it.

### Quantization: four exports measured, the shipped one wins

With re-cutting ruled out (see "Why this keeps happening") and `max_width`
surgery rejected above, a genuinely cheaper *model* was the last untested
lever. It is now tested and there is nothing there.

All four exports are the same weights from the same vendor snapshot
(`61726e0ad791dcab3e29339bbec3ad42ded65641`); the shipped
`onnx/model_quint8.onnx` is byte-identical to the cached vendor artifact
(`md5 a0201f9076118436db1dd581c73ada26`), so these rows differ only in
precision. Build with `scripts/quantize_export.py`, measure with
`scripts/quant_bench.py` and `scripts/quant_eval.py` — all three are
**build-time only** and none of them may be imported from `src/`, which
`tests/unit/test_runtime_dependencies.py` now enforces.

Per-window is one `session.run` at 1 intra-op thread over a 372-word window,
median of 15, variants interleaved one rep at a time so machine drift is
common-mode. Read the ratios, not the milliseconds.

| variant | size MB | ms/window | vs shipped | 30 KB | 80 KB | peak RSS | removal | `corpus_ml` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UINT8 dynamic (shipped)** | **196.8** | **521.7** | **1.00x** | **3237** | **7489** | **1954** | **0.956** | **0.974** |
| fp32 (unquantized) | 664.8 | 1209.5 | 0.43x | 6013 | 13850 | 2627 | 0.930 | 0.909 |
| fp16 | 332.7 | 1291.4 | 0.40x | 6461 | 15013 | 2448 | 0.930 | 0.909 |
| static QDQ UINT8 | 474.4 | 601.8 | 0.87x | 3805 | 9030 | 2155 | 0.904 | 0.857 |

The shipped export is the fastest, the smallest, the lowest-RSS **and** the most
accurate of the four. Every alternative fails the 0.94 ML-removal floor.

- **fp16 is the slowest**, not the fastest. x86 has no native fp16 compute
  kernels, so ORT casts to fp32 and back around every matmul — the conversion
  is pure overhead. fp16 is a GPU optimization. (The vendor's own
  `model_fp16.onnx` is moot regardless: it does not load under onnxruntime
  1.27, failing with a type error at an embeddings `Cast`.)
- **static QDQ is slower than dynamic**, 1.15x, which is the opposite of the
  usual expectation. Dynamic re-quantizes activations on every call, but ORT
  fuses that into `DynamicQuantizeMatMul`; QDQ's explicit
  `QuantizeLinear`/`DequantizeLinear` pairs cost more than the re-quantization
  they remove. It is also 2.4x the file size, because restricting the quantized
  op set leaves DeBERTa's 128k-row embedding table in fp32.
- **static QDQ also opens new leaks.** `SDE_25` (health) drops 1.000 -> 0.833,
  leaving `a herniated disc` and `a torn rotator cuff` in the clear, and
  `SDE_46` drops to 0.778. Note that it has the *best* `corpus_multiwindow` F1
  of the four (0.898 against the shipped 0.816) — it fires less, which flatters
  precision-weighted F1 while leaking more. This is the clearest case on record
  for why the removal gate exists and why F1 alone never decides.

### The name-recall gap is the base model, not quantization

`SDE_55` (person name) sits at 0.833 removal and `SDE_13` at 0.889. The
unquantized model settles which of those is a quantization loss, and the answer
differs by SDE:

- **`SDE_13` is quantization damage.** fp32 scores strictly higher on all nine
  gold spans (`voiceprint` MISS -> 0.3745, `fingerprint` 0.4621 -> 0.7325) and
  reaches 1.000.
- **`SDE_55` is the base model's limit.** fp32 is *worse*: 0.556 removal,
  10 of 18 spans found against the shipped model's 13.

The 18 `SDE_55` gold spans are six sentence templates x three names, and the
failures group by template, not by name:

| context template | UINT8 | fp32 |
|---|---:|---:|
| `Cardmember <name> called about...` | 3/3 | 3/3 |
| `<name> disputed the annual fee` | 3/3 | 2/3 |
| `Escalation accepted on behalf of <name>` | 2/3 | 3/3 |
| `Please have <name> call the fraud team` | 3/3 | 1/3 |
| `...authorized user on the account is <name>` | 1/3 | 0/3 |
| **`Name: <name>`** | **1/3** | **1/3** |

`Name: Tomas Bergstrom` and `Name: Ngozi Adeyemi` are missed by *every* export
including the unquantized one, while `Cardmember Ngozi Adeyemi called...` is
found by all of them. Where the exports disagree they disagree in both
directions — `Colin O'Rourke` 0.3041 -> 0.6086 but `Tomas Bergstrom`
0.3665 -> MISS — which is a reshuffle around the threshold, not a recovery.

Raw logits on a shared window differ by 0.96 mean absolute (max 4.54,
correlation 0.9745) between UINT8 and fp32. Person-name logits sit in a flat
band where that noise is comparable to the distance to the threshold, so
**which** borderline names clear 0.30 is substantially luck: the minimum
true-positive `SDE_55` score is 0.3015 against a 0.30 threshold. Treat the 0.833
as a draw, not a property — an ORT upgrade or a different CPU can reshuffle it
without any code change and without moving F1.

The consequence for future work: the person-name gap is not reachable by a
different export, and threshold tuning is already known to make borderline
spans less stable. It needs either a larger model or a pattern recognizer for
the field-label spelling — `SDE_55` is ML-only today, and `SDE_64`/`SDE_83`
went from 6-of-9 to 1.000 when they were given exactly that.

**The larger model has since been measured, and it is not the answer** — see the
next section. It exists, it is from the same vendor, and it is a different
output head with worse recall. The pattern recognizer is the remaining route.

### The runtime is not a lever either: two providers, three checkpoints

With `max_width`, window shrinking, per-cell caching and three of four
quantizations already rejected above, the two remaining candidates were outside
our code entirely: a different **execution provider** and a different **model
checkpoint**. The three-dependency constraint was lifted to allow either.
Neither moves the frontier, and one of them cannot be reached at all.

Per-window is one `session.run` at 1 intra-op thread over the same 372-word
window, median of 15, variants interleaved one rep at a time so machine drift is
common-mode. Accuracy is `scripts/quant_eval.py`'s three numbers over the same
corpora. Read the ratios, not the milliseconds.

| candidate | size MB | ms/window | vs shipped | removal (floor 0.96) | `corpus_ml` F1 (floor 0.95) | `ml_coverage` F1 | `multiwindow` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UINT8 dynamic, CPU EP (shipped)** | **196.8** | **566** | **1.00x** | **0.991** | **1.000** | **0.858** | **0.980** |
| `gliner-pii-edge-v1.0` | 45.8 | 313 | **1.81x** | 0.868 | 0.976 | 0.542 | 0.486 |
| `gliner-pii-small-v1.0` | 82.7 | 529 | 1.07x | 0.904 | 0.636 | 0.419 | 0.455 |
| `gliner-pii-large-v1.0` | 647.9 | 2359 | **0.24x** | 0.447 | 0.667 | 0.606 | 0.796 |
| OpenVINO EP, `device_type=CPU` | 196.8 | — | *will not load* | — | — | — | — |
| OpenVINO EP, `device_type=AUTO` † | 196.8 | 597 | 1.02x † | *runs no node* | — | — | — |
| oneDNN EP | — | *no wheel exists* | — | — | — | — | — |

† The two OpenVINO rows are measured in the throwaway `onnxruntime-openvino`
1.24.1 venv, so their ratio is against **that venv's own CPU EP** (607.6 ms), not
against the 566 ms above from onnxruntime 1.27. Comparing an EP has to hold the
runtime fixed; comparing the two runtimes is a different experiment and not one
this table makes.

The shipped configuration is still the fastest thing that passes, and the only
thing that passes at all — scored against the gates the tree actually enforces,
not F1 alone:

| candidate | removal ≥ 0.96 | the eight 1.000 SDEs | `SDE_55` ≥ 0.90 | `SDE_13` ≥ 0.85 | `corpus_ml` F1 ≥ 0.95 |
|---|---|---|---|---|---|
| **shipped** | **PASS** 0.991 | **PASS** | **PASS** | **PASS** | **PASS** 1.000 |
| edge @0.30 | FAIL 0.868 | FAIL `SDE_25`, `SDE_77` | PASS | FAIL | PASS 0.976 |
| edge @0.10 | PASS 0.974 | PASS | PASS | FAIL | FAIL 0.613 |
| small @0.30 | FAIL 0.904 | PASS | FAIL | FAIL | FAIL 0.636 |
| small @0.15 | PASS 0.991 | PASS | PASS | PASS | FAIL 0.476 |
| large @0.30 | FAIL 0.447 | FAIL ×4 | FAIL | FAIL | FAIL 0.667 |
| large @0.05 | PASS 0.983 | FAIL `SDE_25` | PASS | PASS | FAIL 0.783 |

`small` at 0.15 is the row to read twice: it passes **every removal gate there
is** — 0.991 overall, all eight perfect SDEs intact, `SDE_55` and `SDE_13` above
their floors — and its `corpus_ml` F1 is 0.476, because it reaches that removal
by redacting 2 739 things that are not PII. Removal alone does not decide either.

#### The OpenVINO EP never runs a single node of this graph

`onnxruntime-openvino` 1.24.1 installs cleanly — in a throwaway venv, because it
conflicts with the installed `onnxruntime` and must never go near the project's.
With `device_type=CPU` it refuses the model outright, and so do
`disable_dynamic_shapes`, `num_streams`, `enable_qdq_optimizer` and
`precision=FP32`:

```
CPU plug-in doesn't support If operation with dynamic rank.
Operation name: If_1328
```

The export carries six `If` nodes and ONNX shape inference cannot give them a
static rank.

`device_type=AUTO` does load and does run — and does nothing, which the numbers
say before the profiler does: its logits are **bit-identical** to the CPU EP's
(0 of 49 104 elements differ) at 1.02x. Two different kernel libraries do not
agree to the last bit. ORT's own profile settles it:

```
execution provider          nodes        us   share
CPUExecutionProvider         1190    647640  100.0%
```

**AUTO is a silent, total fallback.** Every node ran on the CPU EP; OpenVINO
claimed none. The reason to record this is that the 1.02x looks like a
measurement of an execution provider and is not one — a provider that reports
success while executing nothing is more dangerous than one that fails.

#### The oneDNN EP has no wheel, and would not pay for a source build

`onnxruntime-dnnl` returns 404 from both the PyPI JSON API and the simple index:
it has never been published. Evaluating it means building ORT from source, so it
was priced first, using the EP's own partitioning rule.
`DnnlExecutionProvider::GetSupportedNodes` walks the graph in topological order
accumulating **contiguous runs** of supported nodes, breaking at every
unsupported one; each surviving run becomes one fused subgraph with a tensor copy
in and out. Against oneDNN's op list (`dnnl_op_manager.cc` @ rel-1.24.0):

| | |
|---|---:|
| top-level nodes (excluding `Constant`) | 1 783 |
| claimable by oneDNN | 1 189 (66.7%) |
| contiguous runs they form | **199** |
| median run length | **2 nodes** |
| runs of a single node | 87 |
| **measured node time on ops oneDNN supports** | **29.1%** |

Two thirds of the *nodes*, under a third of the *time*, in 199 pieces. What it
cannot take is exactly what costs:

| op oneDNN cannot take | share of node time |
|---|---:|
| `DynamicQuantizeMatMul` | 37.1% |
| `GatherElements` | 13.6% |
| `Expand` | 8.1% |
| `MatMulIntegerToFloat` | 4.9% |
| `Where` | 3.4% |

`DynamicQuantizeMatMul` is a `com.microsoft` fusion and is absent from oneDNN's
list, so oneDNN would take the *unfused* `MatMulInteger` and give up the fusion
that makes dynamic quantization fast — the same fusion static QDQ failed to beat
above. Even running its whole 29.1% at **zero cost** the ceiling is 1.41x, before
199 subgraph boundaries and before losing that fusion.

#### Every alternative checkpoint is a different head, and all three leak

The vendor ships four PII checkpoints. Three — `edge`, `small`, `large` — are
`span_mode: token_level`, not the shipped `markerV0`:

| | shipped `base` | `edge` / `small` / `large` |
|---|---|---|
| input tensors | 6 | 4 (no `span_idx`, no `span_mask`) |
| logits | `[B, words, max_width, classes]` | `[B, words, classes, 3]` (start/end/inside) |

None is a drop-in artifact: swapping one in rewrites `ml/prompt.py` and
`ml/decode.py`. They were scored anyway, through a subclass that reuses the real
chunker, splitter, offset mapping, engine and corpora and changes only the input
builder and the decoder, so the comparison is about the checkpoint.

Their thresholds cannot be the shipped 0.30/0.40/0.45 — those were calibrated
against the span head's score distribution — so each was swept:

| checkpoint | threshold | removal (floor 0.96) | `corpus_ml` F1 (floor 0.95) | `multiwindow` precision |
|---|---:|---:|---:|---:|
| **shipped** | **0.30** | **0.991** | **1.000** | **0.986** |
| edge | 0.50 | 0.667 | 0.974 | 0.790 |
| edge | 0.30 | 0.868 | 0.976 | 0.357 |
| edge | 0.20 | 0.912 | 0.800 | 0.063 |
| edge | 0.15 | 0.956 | 0.741 | 0.039 |
| edge | 0.10 | 0.974 | 0.613 | 0.024 |
| small | 0.30 | 0.904 | 0.636 | 0.297 |
| small | 0.15 | 0.991 | 0.476 | 0.089 |
| large | 0.30 | 0.447 | 0.667 | 1.000 |
| large | 0.20 | 0.728 | 0.919 | 0.963 |
| large | 0.10 | 0.912 | 0.900 | 0.750 |
| large | 0.05 | 0.983 | 0.783 | 0.292 |

**There is no operating point where any of them passes both floors.** The two
gates move in opposite directions: every threshold that lifts removal over 0.96
drops `corpus_ml` F1 far under 0.95 and floods the long documents — `edge` at
0.15 produces 3 402 false positives on the multi-window corpus against the
shipped model's 4, and `small` at 0.15 produces 2 739. This is the clearest
confirmation on record of why the removal gate exists alongside F1 and why
neither decides alone: read either column by itself and two of these
checkpoints look shippable.

`edge`'s 1.81x is real and is not available. It is a 32M-parameter encoder, and
what it does not know it cannot be thresholded into knowing: at its best removal
setting it still leaves biometrics in the clear (`SDE_13` 0.667), and at its best
F1 setting it leaves every biometric *and* every health item (`SDE_13` 0.000,
`SDE_25` 0.000). `large` is both worse and 4.2x slower — 2 359 ms/window would
put an 80 KB document past 20 s.

**These three are a live hazard, not just a dead end.** They present the
identical directory layout `resolve_model_files` looks for — same vendor, same
`onnx/model_quint8.onnx`, same `tokenizer.json` — so pointing
`AMEX_PII_MODEL_DIR` at one loads without complaint and then fails at the first
inference with ORT's `Invalid input name: span_mask`, which names a tensor
rather than the problem. `test_ml_model.py` now asserts the export's IO contract
directly: six named inputs matching what `prompt.py` builds, and rank-4 logits
whose third axis is `max_width`. Both assertions pass on the shipped model and
fail on all three token-level checkpoints.

#### The shape/layout plumbing is not recoverable

An op profile attributes ~13% of node time to shape and layout work (`Shape`,
`Unsqueeze`, `Concat`, `Reshape`, `Slice`, `Transpose`, `Cast`) — the signature
of a dynamic-shape export, and attractive because removing it changes no
arithmetic. Three variants of the same weights:

One interleaved run, 21 reps, same window:

| variant | ms/window | vs shipped | numerics |
|---|---:|---:|---|
| shipped | 618.4 | 1.00x | reference |
| ONNX shape inference, dims left dynamic | 614.6 | 1.01x | **bit-identical** |
| ORT's own optimized graph, serialized | 625.1 | 0.99x | **bit-identical** |
| every input dim pinned to this window | 577.9 | **1.07x** | **every logit changed** |

The numerically neutral half buys **nothing**, because ORT already does it:
`ORT_ENABLE_ALL` runs constant folding and every shape transform at load, and
writing that graph out and reloading it is bit-identical and no faster.

The half that buys 1.07x is not numerically neutral. Pinning the input shapes
changed **49 104 of 49 104 logits** — mean |Δ| 0.614, max 3.607, maximum
probability shift **0.107**. The batching probe above calls a 0.128 shift
decisive at a 0.30 threshold, and the minimum true-positive `SDE_55` score on
record is 0.3015. It is unshippable regardless: windows vary in token count, so a
static graph would have to pad every one of them, and padding is precisely what
that probe proved changes a neighbour's logits.

One trap is worth recording because it produced a wrong answer first. **The
export reuses `dim_param` names across semantically different axes.** The output
is declared `[batch_size, sequence_length, num_spans, num_classes]` but returns
`(1, 372, 12, 11)`: on the output `sequence_length` means the word count and
`num_spans` means `max_width`, not the 503 and 4 464 those names mean on the
inputs. `make_dim_param_fixed` by name therefore stamps `[1, 503, 4464, C]` onto
the output and shape inference propagates it inward. Pin input shapes by
position, never by dim name.

#### Also measured and declined: shipping ORT's pre-optimized graph

Serializing what `ORT_ENABLE_ALL` builds (`SessionOptions.optimized_model_filepath`)
and loading that instead is provably safe — bit-identical logits, and identical
`(sde_id, start, end, score, source)` on all **1 523 documents** of the twelve
corpora, 2 692 findings. It is not shipped, because the win is smaller than it
first looked and lands nowhere the frontier is measured:

| | shipped | pre-optimized | |
|---|---:|---:|---|
| session build, both files on ext4 | 1.167 s | **0.558 s** | 2.09x |
| session build, shipped file on `/mnt/j` (drvfs) | 2.354 s | — | |
| peak RSS through a 30 KB `redact()` | 1 898 MB | 1 889 MB | 1.00x |
| cold `redact()`, 30 KB, end to end | 6.76 s | 6.67 s | 1.01x |
| ms/window, warm | 618.4 | 625.1 | 0.99x |

The first measurement of this claimed 4.17x, which was wrong: it compared the
shipped export on the Windows mount against the optimized graph on ext4, so half
the gap was the filesystem. Put both on ext4 and it is 2.09x — **0.61 s, once per
process**. The larger half of that cold start is the mount, and `model_cache_dir`
already recovers it without a derived artifact. The load-time RSS gap
(463 → 324 MB) does not survive inference; peak RSS is unchanged.

So it buys 0.6 s of one-time session build, nothing warm, nothing on RSS, in
exchange for a second 185 MB artifact in the session path that is pinned to the
ORT version and CPU that produced it. Recorded rather than shipped.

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

Note the flatness above 8 in this table is the *cap*, not the hardware: with
`saturation=16` this machine runs an 80 KB document in **7.20 s** against 7.53 s
at 8 (see [Calibrating the saturation point](#calibrating-the-saturation-point-on-the-machine-that-will-run)).
The default declines to assume that, which is the point of measuring it.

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

## Caching: one shipped, four deleted

Caching was expected to be the largest remaining lever, on the reasoning that a
500k-row CSV has only a few thousand distinct values per column and every
repeat pays a full scan. That reasoning is sound, and one cache does ship on the
strength of it. The other four proposals did not survive their own
measurements, and the measurements are recorded here so they are not
re-litigated.

Reproduce every number below with:

```
python tests/benchmarks/cache_bench.py         # pattern path
python tests/benchmarks/cache_bench.py --ml    # with the model
```

### The result cache (`RedactorConfig.result_cache`, off by default)

Whole `analyze`/`redact` calls, keyed on `blake2b(config_fingerprint, text,
ambient bounds and blobs)`. Those three things are exactly what decides the
answer, so a hit is provably the scan's own result — that is asserted, not
asserted-ish: `tests/integration/test_result_cache.py` runs all ten labeled
corpora plus the adversarial set with the cache on and off and requires
identical `(sde_id, start, end, score, source)`.

| workload | cache off | cache on | | hit rate | peak |
|---|---:|---:|---|---:|---:|
| tabular, 400 000 cells (89 354 distinct) | 11.12 s | **4.17 s** | **2.67x** | 77.7% | 25.1 MB |
| prose, 8 × 200 KB, all distinct | 0.528 s | 0.528 s | 1.00x | 0.0% | 1.8 MB |
| worst case, 400 000 distinct cells | 15.22 s | 14.87 s | 1.02x | 0.0% | 1.3 MB |
| reprocess, same 8 documents twice | 1.053 s | **0.538 s** | **1.96x** | 50.0% | 1.8 MB |

With the model on — which is the production configuration, and where a scanned
cell costs ~21 ms rather than ~39 us:

| workload | cache off | cache on | | hit rate |
|---|---:|---:|---|---:|
| tabular, 1 200 cells (356 distinct) | 23.89 s | **8.11 s** | **2.94x** | 70.3% |
| prose, 2 × 40 KB, all distinct | 11.496 s | 11.506 s | 1.00x | 0.0% |
| worst case, 1 200 distinct cells | 25.496 s | 25.497 s | 1.00x | 0.0% |
| reprocess, same 2 documents twice | 22.04 s | **11.49 s** | **1.92x** | 50.0% |

The worst case is exactly 1.00x here without the bail-out firing at all (1 200
lookups is inside the 8 192 probe): against 21 ms of inference the key is free.
The bail-out exists for the pattern path, where the ratio is 500x tighter.

**The prose row is the honest one.** Every call is distinct, so every lookup is
a miss and the key is pure overhead — 200 KB of blake2b against a 66 ms scan,
which is why it does not show. The cache cannot win on prose and does not
pretend to; it is off by default partly for that reason.

**The key includes the ambient context**, because the same `021000021` is a
routing number under a column called `routing_number` and a quantity under one
called `qty`. Serving the first answer for the second is a false redaction and
the reverse is a leak.

**The fingerprint is derived from `dataclasses.fields`, not hand-listed.** A
hand-written list of "the settings that matter" is one merge away from missing
a new threshold, and the failure mode is a stale finding served under a config
that would have rejected it. Fields that provably cannot change a finding
(`cores`, `model_cache_dir`) are folded in anyway: over-invalidating costs a
miss, under-invalidating costs a wrong answer. `test_cache.py` fails if a field
is added without an entry in its alternatives table.

**It switches itself off when it is losing.** On the all-distinct worst case a
lookup costs 4.5 us against a 38.9 us scan, so break-even is an 11.6% hit rate;
below that the cache is a tax. After 8 192 lookups the hit rate is compared
against a 15% floor once, and a cache under it drops its entries and stops —
which is what turns the worst case from **0.90x and 59 MB retained** into
break-even and 1.3 MB. (The 1.02x above is run-to-run noise, not a speedup: the
only honest reading is that the penalty is gone.) The `enabled` flag is checked
*before* the key is built, because hashing the text would otherwise be the
entire remaining cost of a cache that has stopped doing anything. Disabling can
only cost time and never changes an answer, which is what makes deciding it
automatically acceptable. `clear_cache()` re-arms it.

**Where it is not wired: the packed adapter path.** `redact_file` batches cells
into one string on purpose, and nothing there is per-call, so the cache would
never hit; `test_the_packed_adapter_path_is_unchanged_by_the_cache` asserts
both the byte-identical output and the zero hits. The win above is available to
callers who scan values one at a time — a dataframe column, a message queue, a
re-run over yesterday's rows.

### Deleted: the per-cell finding cache

This was the headline proposal and the largest number on offer: key each *cell*
of a batch, so the thousandth `settled` costs nothing. On 300 rows of realistic
column data it deduplicates 72.7% of units and runs **2.73x** faster.

It also changes the answers, and one direction of the change is a leak:

```
units whose findings changed          286 / 2400   (11.9%)
findings                              480 -> 553
chars the full scan redacted and the cache left in the clear     444
chars redacted only under the cache (over-redaction)            1411
```

The cause is the one already recorded above for `max_chunk_words`. Removing
duplicate cells re-cuts the model's windows, a span's score depends on the
window it lands in, and person-name scores here run 0.31 to 0.41 against a 0.30
threshold. Borderline names move across it in both directions — some names the
uncached scan redacts are left in the clear, and unrelated cells (an `amount`
of `811.35`) acquire findings they should not have. The label moved too: the
same name came back as `SDE_55` uncached and `SDE_85` cached.

A net gain in findings that drops a real name is not an improvement — the same
verdict, for the same reason, as the window-size knob. Rejected.

### Why this keeps happening, and what does not fix it

Three separate optimizations have now been rejected for the same reason:
batched inference (padding changed a neighbour's logits by 1.57), the
`max_chunk_words` knob (152 characters of names left in the clear), and the
per-cell cache (444 characters). All three are re-cuts: they change which
window a span lands in, and the model's score for a span depends on the context
it was cut with.

Both obvious remedies were measured, and neither works.

**More overlap helps but does not close it.** Scoring every span in two windows
instead of one, so no span depends on a single cut:

| window / overlap | ms | spans | spans lost vs default | chars lost |
|---|---:|---:|---:|---:|
| default (token-bound, 24) | 2748 | 616 | – | – |
| 220 / 24 | 1948 | 692 | 12 | 152 |
| 220 / 110 | 3463 | 730 | 4 | 36 |
| 180 / 90 | 3213 | 743 | 3 | 18 |

Half-window overlap cuts the loss by 8x and costs 1.17x — but it is still a
loss, and it buys instability down rather than away.

**A wider threshold margin makes it worse.** If the problem were only that
person-name scores sit at 0.31–0.41 against a 0.30 threshold, moving the
threshold down would give the borderline cases room:

| `ml_threshold` | 0.30 | 0.25 | 0.20 | 0.15 | 0.10 |
|---|---:|---:|---:|---:|---:|
| chars lost by re-cutting | 152 | 92 | 201 | 275 | 404 |

It gets *worse* below 0.25. There is no gap in the score distribution to hide
in — lowering the threshold only recruits more borderline spans to be unstable.

**The conclusion is structural, not a tuning failure.** A span's score is a
function of its window, so any optimization that re-cuts the document changes
which borderline entities are found, in both directions, and "both directions"
includes leaving a real name in the clear. That rules out cell-level caching,
dynamic window sizing and window packing — permanently, for this model.

What remains available is work that does not re-cut anything: a cheaper model,
and caching keyed on whole documents scanned identically. The latter is what
shipped.

The pattern arm has a second, independent objection: `adapters/driver.py` packs
a batch into one string precisely so that neighbouring cells act as each other's
context, and cells of one record are one newline apart. A per-cell cache
discards those neighbours by construction.

### Deleted: the per-word token memo, and the encode-the-prompt-once change

Both were sized against the wrong denominator. Inference is not most of the ML
path, it is essentially all of it:

| 66 KB tabular document, 28 windows | time | share of ML |
|---|---:|---:|
| `count_tokens_per_word`, whole document | 15.9 ms | 0.11% |
| `build_batch_inputs`, all 28 windows | 29.1 ms | 0.20% |
| — of which re-encoding the label prompt | 1.1 ms | **0.007%** |
| `session.run` | 523 ms/window | **99.7%** |

A perfect per-word memo saves 15.9 ms of a 14.7 s document. The prompt figure
is the more instructive error: the prompt really is ~7% of each window's
*tokens*, but those tokens still have to pass through the encoder, so encoding
them once saves the tokenization and none of the inference. 1.1 ms. Neither
change is worth a cache, a bound, and an eviction test.

### Deleted: the prefilter negative cache

The proposal was to compute a trigger-absent verdict once per recognizer rather
than once per pattern. It already is: `PatternRecognizer.analyze` calls
`_any_trigger` once, at the top, and returns immediately — that is what the
context prefilter above did. The remaining cost is 20.5 ms per 200 KB across
all twelve `context_required` recognizers, and it is not shareable: all twelve
hold *different* context-word sets, so each asks a different question. Only one
pair of recognizers anywhere shares a set. There is nothing to cache.

### Also measured: ML windows never repeat

A window-level cache would be exactly semantics-preserving — `_run_window` is
pure, so identical words give identical logits — and it is worthless. A window
is ~380 words, and two are identical only if 47 consecutive rows are:

```
tabular, 800 rows : 28 windows, 28 distinct -> 0.0% repeat
prose,   200 KB   : 77 windows, 77 distinct -> 0.0% repeat
```

Whole-document repetition is real, but the document is the right level for it,
which is what `result_cache` does.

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

> **The table above is reproducible, and it is not the shipping default.** It
> was taken at ~141-word windows. The library's default leaves `max_chunk_words`
> unset, so the 464-token budget binds and the same 80 KB document cuts into 46
> windows of ~290 words instead of 127 of ~141 — and the knee moves with it. See
> [Calibrating the saturation point](#calibrating-the-saturation-point-on-the-machine-that-will-run)
> for the re-measurement: **8 was right for that window size and is wrong for
> this one.**

Three consequences, all encoded in `cores.py`:

1. Window concurrency is capped at a **saturation point** (`DEFAULT_SATURATION
   = 8`), not at `cores`. The cap is a property of the machine and the model,
   so it is measured — by `calibrate_saturation`, on the machine that will run
   — rather than assumed.
2. Cores beyond the knee go to **whole documents** (pool workers), not to more
   windows of the same one. `CoreBudget.surplus_cores` reports what even that
   cannot spend.
3. The cap is global to the process *tree*: three pool workers each running
   eight windows would put 24 inferences on one bus, so `for_pool_worker()`
   divides the saturation allowance along with the cores. It also exports
   `OMP/MKL/OPENBLAS_NUM_THREADS` before onnxruntime loads in the child.

   **This was true of the arithmetic and false of the pool, for two releases.**
   `parallel._init_worker` rebuilt the child config with `cores=per.total` and
   nothing else, so a `saturation=None` config re-resolved in the child back to
   `DEFAULT_SATURATION` and each worker ran the full eight windows. Measured on
   the budget the pool actually builds:

   | machine | pool workers | claimed `tree_concurrency` | actually in flight |
   |---|---:|---:|---:|
   | 24 cores, `cores=23` | 2 | 8 | **16** |
   | 64 cores, `cores=24` | 3 | 6 | **24** |
   | 128 cores, `cores=64` | 8 | 8 | **64** |

   `CoreBudget.tree_concurrency` reported the intended number in every case,
   which is why `tests/unit/test_cores.py` could not see it — those tests assert
   the *property*, and nothing asserted what `_init_worker` builds.
   `tests/integration/test_parallel.py` now runs `_init_worker` and inspects the
   Redactor it produced.

   Note what fixing it costs on this box, because it is the argument for
   calibrating rather than against the fix: a 20-document, 247 KB batch at
   `cores=23, saturation=2, workers=2` runs 2 inferences in flight where it
   previously ran 16. That was faster — because this machine's real knee is 16.
   The answer is to *measure* 16, not to keep exceeding a documented 8 by
   accident.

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

## Calibrating the saturation point on the machine that will run

`DEFAULT_SATURATION = 8` is a memory-bandwidth property of one 24-core WSL2 box
measured at one window size. Shipping it everywhere is a guess in both
directions: a dual-socket server with eight populated channels and a much larger
L3 plausibly knees far higher, and a single-channel cloud VM lower. So
`cores.calibrate_saturation` measures it where the library will actually run.

```
python -m amex_pii_redactor.calibration     # once per machine
RedactorConfig(saturation="auto")           # uses what it measured
```

### What the ramp does

Concurrency 1, 2, 4, 8, … up to `detect_cpus() - RESERVED_CORES`, each rung
scoring `3 x concurrency` synthetic windows through the real ONNX session at one
intra-op thread per window and `allow_spinning=0` — the allocation `CoreBudget`
actually ships, via the same `create_session`. Rung wall time is therefore
roughly constant while throughput scales, and windows-per-second is comparable
across rungs.

**Every rung asserts it ran at the concurrency it claims.** A peak in-flight
counter wraps `session.run`; a rung whose peak never reached its nominal level
is recorded as unreached and excluded from the pick. A benchmark that never
reaches the thing it claims to measure looks exactly like one that did.

### The measurement on this box

Six rungs, 29 s total, `python -m amex_pii_redactor.calibration`:

| concurrency | 1 | 2 | 4 | **8** | **16** | 23 |
|---|---|---|---|---|---|---|
| observed peak | 1 | 2 | 4 | 8 | 16 | 23 |
| wall | 1.73 s | 2.12 s | 2.71 s | 3.98 s | 7.46 s | 10.87 s |
| per-window latency | 577 ms | 707 | 902 | 1325 | 2485 | 3623 |
| throughput | 1.73 | 2.83 | 4.43 | **6.04** | **6.44** | 6.35 win/s |

**The knee on this machine is 16, not 8.** Seven consecutive runs picked 16;
the curve is stable across `--rounds 3`, `8` and `16`.

That is not the ramp disagreeing with the table above — it is the table above
having been measured at a window size the library no longer defaults to. Held
against the *real* pipeline on an 80 KB document:

| `max_chunk_words` | windows | 1 | 2 | 4 | 8 | 16 | 23 | knee |
|---|---:|---|---|---|---|---|---|---:|
| default (token budget binds, ~290 words) | 46 | 1.93 | 3.15 | 4.92 | 6.49 | **6.89** | 6.75 | **16** |
| 141 (the window the table above used) | 131 | 6.02 | 10.39 | 17.17 | 23.91 | 24.81 | 23.84 | **8** |
| 105 | 190 | 8.32 | 14.40 | 23.70 | 34.21 | **37.98** | 35.41 | **16** |

The middle row reproduces the original table almost exactly (6.3 / 11.5 / 19.7 /
26.2 / 25.2 / 23.7 win/s, 127 windows) — so the historical measurement was
sound, and it was taken at `max_chunk_words≈141`. At that size 16 beats 8 by
3.8%, inside the pick's 5% margin, so 8 wins. Under the shipping default 16
beats 8 by 6.2%, outside it, so 16 wins. End-to-end `Redactor.analyze` on the
same document agrees: 7.53 s at 8, **7.20 s at 16**, 7.48 s at 23.

**Do not read a rule into those three rows.** 105-word windows knee at 16 while
141-word windows knee at 8, so "smaller window, lower knee" is not what is
happening — 141 simply lands where 16's advantage over 8 falls inside the pick
margin. The defensible claim is the weaker one: *the knee moves with the window,
by enough to change the answer, and not predictably enough to derive.* That is
precisely why the probe measures it per config instead of scaling a constant.

**Consequence for the probe.** Because the knee moves with the window, the probe
sizes its synthetic window from the *config* — `max_chunk_tokens`, the encoder's
512-token limit, the label prompt, and `max_chunk_words` when set — reproducing
`GlinerOnnxModel`'s own arithmetic. A fixed 141-word probe would hand a caller
who set `max_chunk_words` a number measured for windows twice the size of
theirs. `max_chunk_tokens`, `max_chunk_words` and the enabled label set are all
in the cache key for the same reason.

### Picking the knee, not the maximum

The pick is the **smallest** concurrency within 5% of the best measured
throughput, not `argmax`. On the original ramp 16-way beat 8-way by 0.5% for
twice the cores; that is noise buying hardware. A wider bus has to earn its
cores by 5% before it gets them.

### Bounded three ways

A ramp that climbs to 127 on a 128-core box would spend minutes proving what the
second rung past the knee already showed. It stops at whichever comes first:

1. the ceiling, `detect_cpus() - RESERVED_CORES` — so a 1- or 2-core machine
   runs a **one-rung** ramp, never a fixed 1/2/4/8/16;
2. two consecutive rungs more than 5% below the best throughput seen;
3. a 30 s wall-clock budget, checked **before** each rung against an estimate of
   what that rung will cost. Checking only afterwards bounds the ramp at "budget
   plus one rung", and the last rung is the expensive one. A truncated ramp says
   so, in the CLI and in the stored record: it establishes a floor on the knee,
   not the knee.

### The cache, and what makes it safe

Keyed on a length-prefixed blake2b digest (the `cache.py` idiom) of:

- **the machine** — CPU model string, host CPU count, `detect_cpus()` (so a
  cgroup change re-measures), total RAM, architecture, OS;
- **the model** — resolved weights filename and **byte size**. Not a lazy proxy:
  saturation is a function of how much memory each inference streams, and that
  *is* the file. Hashing 197 MB would also cost half a second on a lookup that
  must be free. The lookup deliberately does not go through
  `resolve_model_files`, because that copies the weights when `model_cache_dir`
  is set — a cache *miss* must not cost a 197 MB copy;
- **the window shape** — `max_chunk_tokens`, `max_chunk_words`, enabled labels;
- **a schema version**, so changing the ramp invalidates every entry.

Stored as JSON in `model_cache_dir`, or `$XDG_CACHE_HOME/amex-pii-redactor` when
that is unset, merged rather than replaced so a shared mount accumulates one
entry per machine. Every filesystem operation is best-effort: a missing,
unwritable, unreadable or corrupt cache is a **miss**, never an exception. A
redactor must not fail to start because `~/.cache` is read-only.

### Invocation policy: measured on request, used automatically

Calibration **never runs implicitly**. Nothing in the library calls the ramp.
`saturation="auto"` *reads* the cached number and falls back to
`DEFAULT_SATURATION` on a miss; `saturation=None` (the default) does not even
read the cache.

The rejected alternative is auto-calibration on first use with a cold cache. It
puts a 29 s inference ramp inside the first `Redactor()` of every fresh process
that has not been calibrated — a CLI invocation, a spawned pool worker, a
serverless cold start, and every CI job. That is a startup regression paid by
everyone to benefit the large-server case, and inside a test suite it is a
flaky-timing generator. Lazy calibration on the first large document is the same
cost wearing a hat: it makes one unpredictable document pay 29 s, and which
document depends on arrival order.

The cost of the chosen policy is that an uncalibrated machine keeps 8 — the
status quo — until somebody runs one command. That is a cost in *unclaimed*
performance, which is the only kind worth paying by default.

### Concurrency must not change a finding, and here is the run

Calibration is only safe if the number it produces is a pure performance knob.
The argument is structural — one `session.run` per window, and `predict` merges
in window order rather than completion order — but every optimization rejected
in this document had a structural argument too, and all of them changed which
spans the primary pass saw. So it was measured.

All 1 439 labeled documents from the eleven corpora, packed into 9 multi-window
blobs (281 262 characters, 184 model windows) plus the 37 adversarial strings:

| path | configuration | peak in flight | wall | findings |
|---|---|---:|---:|---|
| single doc | concurrency 1 | 1 | 78.3 s | reference |
| single doc | concurrency 2 | 2 | 50.6 s | **identical** |
| single doc | concurrency 8 | 8 | 26.7 s | **identical** |
| single doc | concurrency 16 (the calibrated pick) | 16 | 24.6 s | **identical** |
| process pool | 2 workers, saturation 1 | pool verified spawned | 50.5 s | **identical** |
| process pool | 2 workers, saturation 2 | pool verified spawned | 50.2 s | **identical** |
| process pool | 2 workers, saturation 4 | pool verified spawned | 51.2 s | **identical** |

Identical means every field of every finding — SDE id, offsets, mask, score to
nine places, source, matched text — in the order `analyze` returned them, not as
a set.

**The packing is not incidental.** `GlinerOnnxModel._score` skips the thread
pool entirely when a document produces one window, and no labeled document in
this repository exceeds 242 characters. Run over the raw corpus this experiment
would have compared concurrency 8 against concurrency 8 against concurrency 8,
and looked exactly like a run that proved something. A first attempt at 12 KB
blobs did fail its own rung assertion — concurrency 16 peaked at 14, because
most blobs had fewer than 16 windows — which is the check doing its job.
`tests/integration/test_saturation_determinism.py` pins a bounded version, rung
assertions included.

### `MIN_TOTAL_CHARS` and `MIN_TEXTS_PER_WORKER` stay heuristics

`parallel.MIN_TOTAL_CHARS = 200_000` and `MIN_TEXTS_PER_WORKER = 4` are the
other two machine-specific constants. They are **not** derived, and that is a
decision with a measurement behind it rather than an omission.

What they guard is `spawn + import + model load` per worker, and the dominant
term is the model load. Measured here on a warm page cache: an in-process load
plus first predict costs **1.07–1.48 s**, and a two-worker pool costs **1.06 s**
of fixed overhead (50.43 s for a 20-document batch against 49.37 s for the same
batch on the already-warm pool). The same 197 MB through drvfs/9p cold costs
**10–30 s**. That is a 10–30x range *on one machine*, decided by where the
weights sit rather than by the CPU — so a threshold derived warm is an order of
magnitude too low the moment the weights move to a network mount, and one
derived cold starves every legitimately parallel batch on a normal disk. There
is no single number right for both, and the lever for the bad case is
`model_cache_dir`, not a bigger threshold.

Getting them wrong is also cheap and self-limiting in a way saturation is not.
Too low costs one pool spawn a sequential run would have beaten — a bounded,
one-off constant. Too high costs the parallel speedup on batches just under the
line. Saturation is paid on every window of every document forever. That
asymmetry is the whole reason one of the three is measured and two are not.

They are, however, a trap for a benchmark. A 16-document, 197 760-character
batch built while measuring the spawn cost for this section sat 2 240 characters
under `MIN_TOTAL_CHARS` and silently ran sequentially — reporting
`pooled: 41.66s` against `sequential: 41.67s` and looking like a pool at its
ceiling. Anything measuring the pool must assert that it spawned.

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

## Re-scoring near-misses: the one re-cut that is safe, and why it still ships off

Every optimization rejected above failed the same way: it changed which window a
span was cut into, and a span's score depends on that. Re-scoring is the
exception in *form* — it leaves the primary pass untouched and re-examines only
what that pass already declined, so it can add findings but never remove one.
That makes it structurally safe where the others were not.

It also works, on exactly the input that motivated it. In a 5.5 KB call
transcript the model scored real person names at **0.246–0.274** against a 0.30
threshold, having scored the same names **0.341–0.510** with a few words either
side. Re-scoring recovered three of the four names that were leaking.

It still ships **off**, because on the labeled corpora it is a pure loss:

| corpus | precision off | precision on | recall |
|---|---:|---:|---|
| multiwindow | 0.794 | **0.582** | 0.979 either way |
| ml_coverage | 0.800 | 0.806 | 0.877 either way |

Long-document precision falls from 0.794 to 0.582 — 71 false positives to 197 —
for **no** recall gain at all, because a name found once is already carried
everywhere by propagation. A tight window inflates every score, not only the
right ones. Requiring agreement across two window widths only halved the damage
(0.512 to 0.582), which says the inflation is systematic rather than noise.

So it is a deliberate tool for conversational text whose names the primary pass
misses entirely, exposed as `rescore_floor` and documented with both numbers.
Anyone turning it on should measure both directions against their own data, not
just the direction they were hoping for.
