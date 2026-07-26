# Recognizer Reference

How each v1 SDE is detected. **Pattern** recognizers emit findings above
`pattern_threshold` (default 0.50); a context hit adds the boost (capped at
1.0). *Context-required* recognizers emit nothing without a context word in
the window. **ML** entities come from the GLiNER model with per-label
thresholds (default `ml_threshold` 0.30, calibrated overrides noted).

Scores are designed against the default threshold: a recognizer whose bare
pattern is weak (e.g. a 9-digit number) has a base score *below* 0.50, so
only context promotes it into a finding — but a lowered threshold surfaces
the weak candidates for high-recall use.

## How context words are matched

A context term in the table below is not matched literally. One entry covers
every way the same field is spelled once data leaves prose, because a context
miss on a *context-required* recognizer is a **silent non-detection** rather
than a visible error — nothing in the output says the value was skipped.

`routing number` matches all of:

```
routing number   routing  number   routing_number   routing-number
routing.number   Routing Number    ROUTING_NUMBER   routingNumber
```

Two rules produce that:

- **Separator flexibility.** Each phrase is split into words and rejoined with
  a bounded run (0–3) of ` `, `\t`, `_`, `-`, `.`. The bound is what keeps the
  alternation linear-time. It also repairs hyphenated catalog entries: `e-mail`
  could not previously match `email`, the commoner spelling.
- **camelCase awareness.** `accountNumber` is a single word to `\b`, so a
  one-word term like `routing` cannot reach the `routing` inside
  `routingNumber`. A second compiled pattern treats a lower-to-upper hump as a
  word boundary.

Both directions are tested, because widening a context term widens what a
context-required recognizer will fire on:

| text | `routing` matches? | why |
|---|---|---|
| `routingNumber` | yes | hump is a boundary |
| `customerRoutingId` | yes | hump on both sides |
| `routingnumber` | **no** | nothing marks where the word ends |
| `ROUTINGNUMBER` | **no** | an all-caps run has no hump |
| `BANKRUPTCY` (term `bank`) | **no** | same rule; splitting would be invented |
| `rerouting` | **no** | no boundary before the term |

The camel-aware pattern needs a case-insensitive search over cased text, which
costs about twice a plain lowercase search. It is selected per *document* from
`NormalizedText.has_camel_hump`, computed in one scan during normalization, so
prose pays ~2% and only field-name-dense data pays the rest.

### Ambient context (structured input)

Widening how a context word is *spelled* does not help when it is simply too
far away. A CSV column header sits one line above the first cell and thousands
of characters above the last, so a distance-based window redacts the top of a
file and leaves the bottom in the clear — the worst shape of failure, because
the output looks redacted.

`Redactor.analyze`/`redact` therefore take an optional `AmbientContext`:
half-open **original-coordinate** ranges paired with the context blob that owns
them. Every candidate inside a range sees that blob regardless of distance, so
a `routing_number` column boosts row 1 and row 500 identically. Format adapters
are the intended producer — they are the only layer that knows which bytes
belong to which column, key path, or form label. Plain text passes nothing and
behaves exactly as before.

Two deliberate limits:

- **A span straddling two regions belongs to neither.** Guessing an owner would
  attach one column's name to another's values.
- **Ambient is a positive channel only.** A column named `notes` says nothing
  about whether its contents are a card number — the Luhn check does. Letting
  an unrecognized column name suppress a finding would turn every unmapped
  field into a redaction hole. A field name that mentions no context word
  already suppresses weak candidates by leaving them below threshold.

### Why four recognizers require a digit

SDE_07, SDE_23, SDE_84 and SDE_56 match any long alphanumeric run and require a
context word nearby. In prose that combination turns on itself: the context word
satisfies the requirement and the surrounding long words satisfy the pattern, so
the recognizer redacts *the sentence describing the identifier* rather than the
identifier. Measured on the coverage corpus, it produced 80 false positives —
`merchant`, `transaction`, `settlement`, `reference`, `onboarding`, `unusually`,
`mid-afternoon`, and the recognizers' own context words, which are long words
sitting next to themselves.

All 67 gold identifiers for these three SDEs contain a digit; no English word
does. Requiring one took coverage precision from **0.882 to 0.982** with recall
unchanged at 0.979, and cleared both false positives on the negatives corpus.

The accepted cost is an all-letter identifier, which is indistinguishable from a
word by shape alone. It is tested as a known gap rather than left to be
discovered.

SDE_56 (insurance policy) requires a **letter as well**, and the extra rule
earns its keep on a shape the other three do not have: a hyphenated token.
`2026-07-24` sitting beside `policy number` is all digits and hyphens, so the
digit rule alone accepts it and the recognizer redacts the date. Requiring a
letter rejects every date format while every gold policy number keeps one. The
cost is the all-digit policy number, pinned as a known gap.

## Pattern recognizers

| SDE | Element | Detection | Validator | Context words (sample) | Base / +boost |
|-----|---------|-----------|-----------|------------------------|----------------|
| SDE_01 | Amex PAN | 13–19 digit run, separators & lookalikes tolerated | 15 digits, IIN 34/37, Luhn | card, amex, pan | 0.90 / +0.10 |
| SDE_03 | Other-network PAN | same candidate | Visa 13/16/19, MC 51–55 & 2221–2720, Discover, JCB; Luhn | card, visa, mastercard | 0.90 / +0.10 |
| SDE_12 | Track data | `%B…^…^…` / `;…=…` shapes | embedded PAN Luhn | — | 0.95 |
| SDE_35 | Card expiry | `MM/YY`, `MM/YYYY`, `MM-YY` | month 1–12, year 2000–2099 | exp, valid thru, card | 0.40 / +0.40 |
| SDE_36 | CVV | 3–4 digits, **context required** | — | cvv, cvc, security code | 0.50 / +0.40 |
| SDE_45 | Email | RFC-lite grammar; runs on std + de-obfuscated views | — | email, contact | 0.95 / +0.05 |
| SDE_57 | IP address | strict dotted quad; ≥2-colon hex for v6 | octet range / `ipaddress` | ip, server, host; **negative:** version, release, build | 0.70–0.80 / +0.20–0.30 |
| SDE_11 | SSN | 3-2-4 formatted; fully-spaced digits; bare 9 digits; "ending in NNNN" phrases | SSA allocation rules + fake list | ssn, social security | 0.75 / 0.55 / 0.35 +0.30 |
| SDE_82 | NANP phone | separated, parenthesized, +1, bare 10-digit | area/exchange 2–9, no N11 area | phone, call, cell, fax | 0.70 / 0.35 +0.30 |
| SDE_02 | Routing (ABA) | bare 9 digits | ABA prefix + weighted checksum | routing, aba, wire, ach | 0.40 / +0.50 |
| SDE_02 | Bank account | 6–17 digits, **context required** | length after separator strip | account number, checking | 0.45 / +0.40 |
| SDE_02 | IBAN | `CC` + 2 check digits + 11–30 alnum; grouped form too | ISO 3166 registry country, registry length, ISO 7064 MOD-97-10 | iban, wire, swift | 0.90 / +0.10 |
| SDE_02 | IBAN shape | same compact shape, **context required** | ISO 3166-1 country code, and MOD-97 must *fail* | iban, international bank account | 0.45 / +0.40 |
| SDE_05 | Driver's license | common state shapes, **context required** | — | driver's license, dl# | 0.40–0.50 / +0.40 |
| SDE_05 | Driver's license (`DL-` prefixed) | `DL-` + 5–12 digits, optional `-ST`; **no context needed** | state suffix must be a USPS code | driver's license, dl# | 0.70–0.80 / +0.15 |
| SDE_08 | Passport | 9 digits / letter+8, **context required** | — | passport | 0.40–0.50 / +0.45 |
| SDE_06 | Green card | 3 letters+10 digits / A+8–9, **context required** | — | green card, uscis, a-number | 0.50–0.55 / +0.40 |
| SDE_07 | National ID | generic id shape, **context required** | must contain a digit | national id, identity card | 0.45 / +0.40 |
| SDE_81 | Tax ID | `NN-NNNNNNN` EIN; `9NN-NN-NNNN` ITIN | EIN campus prefixes; ITIN group ranges | ein, tax id, itin | 0.60–0.70 / +0.25–0.30 |
| SDE_10 | Geo coordinates | signed decimal pair, ≥3 decimals | lat ±90, lon ±180 | gps, coordinates | 0.80 / +0.20 |
| SDE_40 | Date of birth | numeric + textual dates, **context required** | — | dob, born, birth date | 0.50 / +0.40 |
| SDE_09 | Password / PIN | value after `password:` / `pin is` (self-contextual) | — | — | 0.90 |
| SDE_04 | Security Q&A | value after `security question/answer:`; classic prompts | — | — | 0.80–0.85 |
| SDE_84 | GUID | RFC-4122 shape | — | — | 0.90 |
| SDE_84 | Merchant/token/PAR | generic id, **context required** | must contain a digit | merchant id, token, par | 0.45 / +0.40 |
| SDE_23 | Online identifier | 16–128 id chars, **context required** | must contain a digit | cookie, session id, device id | 0.40 / +0.45 |
| SDE_23 | MAC address | six `:`/`-` octet pairs, or three `.` quads | 12 hex digits; not all-zero / broadcast; dotted form needs a hex letter | mac, hardware address, bssid | 0.85 / +0.10 |
| SDE_48 | Employee ID | ≤2 letters + 5–9 digits, **context required** | — | employee id, badge number | 0.45 / +0.40 |
| SDE_62 | MR number | 9–18 digits, **context required** | — | membership rewards | 0.45 / +0.45 |
| SDE_68 | Partner/FF number | ≤2 letters + 6–12 digits, **context required** | — | frequent flyer, loyalty | 0.45 / +0.40 |
| SDE_55 | Person name (labelled) | capitalised value after an explicit name label (self-contextual) | first token must be Capital+lowercase | — | 0.80 |
| SDE_83 | Travel record locator | 6 mixed alphanumerics, **context required** | must hold a letter *and* a digit | record locator, booking reference, pnr | 0.45 / +0.45 |
| SDE_64 | Mother's maiden name | capitalised word after the phrase + a connector (self-contextual) | — | — | 0.85 |
| SDE_80 | Street address | number + street-suffix grammar; City, ST ZIP; ZIP+4 | — | address, ship to, zip | 0.55–0.75 / +0.20 |
| SDE_56 | Insurance policy | hyphenated token or letter-prefix + digits, **context required** | must hold a letter *and* a digit | policy number, insurance policy, insurer | 0.45 / +0.40 |

## ML recognizers (GLiNER)

| SDE | Model label | Threshold |
|-----|-------------|-----------|
| SDE_55 | person name | 0.30 |
| SDE_80 | street address | 0.30 |
| SDE_49 | organization name | **0.45** (calibrated: internal team mentions score ~0.37) |
| SDE_25 | health information | 0.30 |
| SDE_13 | biometric identifier | 0.30 |
| SDE_66 | occupation | **0.40** (calibrated: "Customer" scores ~0.32) |
| SDE_64 | mother's maiden name | 0.30 |
| SDE_46 | emergency contact | 0.30 |
| SDE_77 | social media profile | 0.30 |
| SDE_85 | username | 0.30 |
| SDE_83 | travel record locator | 0.30 |

Threshold guidance from the model card: 0.2 = high recall, 0.3 = production
default, 0.6 = high precision. The UINT8-quantized model shifts scores
slightly vs fp32; the calibrated defaults above were tuned on the labeled
corpora in `tests/fixtures/`. Override any of them via
`RedactorConfig.per_label_thresholds`.

### Why the IBAN is two recognizers

An IBAN carries a real checksum, so the strong arm is built the way Luhn and
ABA are built: the pattern casts a wide net — including the printed
four-character grouped form — and ISO 7064 MOD-97-10 plus the registry's
per-country length decides. That arm needs no context word at all, which is
what makes it strong.

It is not sufficient on its own, and the reason is worth stating rather than
discovering. **Every IBAN in the reference call transcript is a `US..` value**,
and the United States issues no IBANs; all five fail MOD-97 (residues 94, 6,
50, 70, 3). A checksum-only recognizer would have redacted none of them while
scoring perfectly on synthetic corpora. So a second, deliberately weak arm
matches the same compact shape, is *context-required* on `iban` and its
spellings, and carries a value guard beyond the shape — the leading pair must
be a real ISO 3166-1 code, which rejects roughly two of three random
two-letter prefixes. The shape arm rejects anything the checksum arm accepts,
so a candidate has exactly one owner and a valid IBAN can never report at the
weak arm's score.

**The span is the whole token, and that is the point.** `BankAccountRecognizer`
already matched the digit tail of `US33CHEM00000012345678` and left `US33CHEM`
— the country and the bank — in the clear. Both findings are SDE_02 and
therefore the same P1 risk, so the risk hierarchy does not separate them;
overlap resolution's span-length tie-break does, and the losing finding is
fully covered and disappears. That is asserted end to end in
`tests/adversarial/test_iban.py`, not as a claim about the pattern.

The grouped pattern is confined to the checksum arm. Without MOD-97 to reject
the wrong spans it collects, a candidate allowed to cross grouping spaces is
the wide net with nothing underneath it.

### The MAC address, and the recognizer it does not compete with

Six colon-separated octet pairs is a strong enough shape to need no context
word, but it shares an alphabet with two things, and both are handled by the
shape rather than by a guard added afterwards.

**A time has three groups, not six.** `00:05:9A` and `10:30:45` are exactly
what a timestamped call transcript is full of — every line of the reference
transcript opens with one — so requiring six groups is what separates them.
A range check on the values could not: `00:05:9A:3C:7B:00` is a real address in
that same transcript.

**An IPv6 address has eight groups of one to four hex digits**, and six groups
without `::` is not a valid one, so `Ipv6Recognizer` already declines a MAC at
its `ipaddress` validator. That was verified before this recognizer was added
rather than assumed, and it is asserted in both directions: a MAC is never
labelled SDE_57 and an IPv6 address is never labelled SDE_23. The consequence
is that **EUI-64 (eight-group) MACs are deliberately out of scope** — they are
indistinguishable from an IPv6 address by shape, and the IP recognizer already
redacts them.

The Cisco dotted form is the weak one and gets a value guard: `1234.5678.9012`
is a three-by-four hex group and also a firmware version, which is the
`version 10.2.31.4` mistake in a new alphabet. That form therefore requires a
hex letter, and an all-digit Cisco-notation MAC is the accepted, tested cost.

`3C:22:FB:8A:11:04` moved out of the negatives corpus into the coverage corpus
when this landed. It was a correct negative only because nothing detected MAC
addresses; the string was always a real one.

### The `DL-` prefix, and the hyphen that is a precision rule

The state-shape driver's licence arm is context-required because `D2882096` is
a part number as much as a licence. `DL-83920194-OR` is not ambiguous, so the
prefixed arm scores above threshold on its own — which matters, because in
`He read out DL-83920194-OR` there is no context word to find. Before this arm
the model claimed those tokens and labelled them `USERNAME`.

**`DL` must be followed by a hyphen.** An earlier draft allowed `DL83920194`
and the coverage corpus rejected it immediately: `DL` is Delta's IATA code, so
two letters glued to six-to-twelve digits is a frequent-flyer number, and three
SDE_68 gold values were taken as licences. The separator is what makes the
prefix a prefix. `DL83920194` and `DL 83920194` fall back to the
context-required arm, which is the right gate for an ambiguous shape.

Two patterns, not one with an optional suffix, for the reason the OCR edge
tolerance section gives: `finditer` resumes past a match its validator refused,
so a single pattern would match `DL-83920194-ZZ`, fail the USPS check, and
delete the licence inside it. The shorter pattern runs independently, and where
the suffix is real the longer span wins overlap resolution on length.

### Bounded quantifiers are a DoS control, not a style rule

`SEP_RUN` is bounded "to prevent catastrophic backtracking", and the context-term
separator runs are bounded because "the bound is what keeps the alternation
linear-time". The same rule was missing from the city-state-zip pattern, whose
`[A-Za-z.\-]+` was unbounded.

That is quadratic on a run of letters and hyphens. A hyphen is a non-word
character, so `\b` matches before *every* letter: `A-A-A-…` yields one start
position per pair, and at each one the `+` consumes the rest of the run and
gives it back a character at a time looking for a comma that never arrives.

| input | before | after |
|---|---:|---:|
| `"A-" * 2007` | 0.078 s | 0.0015 s |
| `"A-" * 4007` | 0.290 s | 0.0025 s |
| `"A-" * 8007` | 1.146 s | 0.0050 s |
| `"A-" * 16007` | 5.369 s | 0.0105 s |

Four-times-per-doubling became two. A 400 KB document of that shape took over
ten minutes and now takes milliseconds. Bounding both letter runs to 30
characters — past `Winchester-on-the-Severn`, the longest real place-name token
— leaves every corpus byte-identical, asserted as a differential over all ten.

The existing ReDoS tests could not have found it. They use digit runs and
single-token letter runs, and `"A" * 200_000` has exactly one `\b` at its start,
which is why it is fast while `A-A-A-…` is not. It surfaced only when the
insurance and prefixed-licence recognizers wanted a hyphen-separated
adversarial input.

## Normalization defenses (applied before all recognizers)

- Unicode NFKC per char (fullwidth digits, ligatures)
- Cyrillic/Greek homoglyph mapping (е→e, о→o, …)
- Zero-width / bidi control stripping
- Curly quotes, dash variants, middle-dot → ASCII
- Email obfuscation view: `(at)`/`[at]`/` at ` → `@`, `(dot)`/` dot ` → `.`

## OCR letter↔digit tolerance (transcript / scanned text)

Messy real-world text (OCR, call transcripts) substitutes digits with
letter lookalikes and breaks numbers with odd separators (`!`, `..`, tabs).
Handled per-entity by `recognizers/charset.py`, in two tiers, then gated by
the entity's validator so precision holds. The aggressive-tier recognizers
are listed below; every other digit-bearing recognizer uses the conservative
tier.

**Conservative map — always on** (visually near-identical to digits):
`O`→0, `o`→0, `l`→1, `I`→1.

**Aggressive map — gated only** (`recognizers/charset.py` `AGGRESSIVE_MAP`):
`B`→8, `S`→5, `G`→6, `Z`→2, `q`→9. Enabled ONLY where a checksum
(Luhn/ABA/EIN) or required context word can reject the false positives it
invites (`AmexPanRecognizer`, `OtherPanRecognizer`, `TrackDataRecognizer`,
`RoutingNumberRecognizer`, `SsnRecognizer` separated arms, `EinRecognizer`,
`ItinRecognizer`, `NanpPhoneRecognizer` separated arm). Vowels and most
consonants are excluded so an English word cannot form a digit-shaped run
(`GLASSES`, `BOSSES`, `SUCCESS` all break on an excluded letter). A
construction-time invariant in `PatternRecognizer` raises if `ocr_aggressive`
is set without a gate.

**Separators**: `SEP_RUN` (0–3) / `SEP_REQ` (1–3), bounded to prevent
catastrophic backtracking, tolerated between digit groups. So
`456!12..7890`, `4S6!12..7B90`, and `3 7 8 2\t822463\t10005` all resolve.

**No-glue rule**: the first and last character of a numeric candidate stay
strict `[0-9]`, so a stray lookalike from an adjacent word cannot glue on,
and greedy separator runs backtrack to a real digit boundary.

### Edge tolerance, and why it is a second pattern

The no-glue rule cost recall on scanned documents: a number whose first or
last digit was itself read as a letter could not match at all. Measured on
`corpus_ocr_hard.jsonl` (OCR corruption with the entity edges deliberately
*not* protected) that was recall 0.778 — SDE_02 at 0.400, SDE_01 at 0.667,
SDE_03 at 0.760, and every single miss an edge character.

The three **checksum-gated** recognizers — `AmexPanRecognizer` and
`OtherPanRecognizer` (Luhn + IIN + exact length) and `RoutingNumberRecognizer`
(ABA prefix + weighted mod-10) — now also run an *edge-tolerant* candidate
pattern. The other digit-bearing recognizers do not; see the gap list below.

Three rules make the widening safe, and each one is a measured failure:

- **A leading letter must begin a token** (`(?<![A-Za-z0-9])`) **and be joined
  to the number** (`(?=[digit class])`). The first defeats `card no 4111…`,
  where the `o` of "no" would otherwise become the leading digit. The second
  defeats a standalone lookalike word — `O 021000021` is not a routing number
  with an OCR'd leading zero.
- **A trailing letter must be adjacent to the previous digit**
  (`(?<=[digit class])`) **and end a token** (`(?![A-Za-z0-9])`). Adjacency is
  the important half: it is what stops a greedy separator run crossing `". "`
  and taking the `l` of "logged" or the `S` of "See".
- **The tolerant pattern runs alongside the unchanged strict one**, and
  requires at least one edge to be a letter so it re-finds none of its matches.

That last rule is the one the first attempt at this missed. A regex that
matches and *then* fails its validator is not free: `finditer` resumes past it,
so an inflated candidate **deletes** the valid number inside it. Relaxing the
last character to the plain digit class therefore showed up as false
*negatives* — structured F1 1.000 → 0.998, OCR recall 0.986 → 0.871 — not as
the precision drop one would expect. Keeping the strict pattern as pattern one
makes the widening provably additive, and a differential test over all ten
corpora plus the adversarial set asserts that subset relation in CI.

Measured after: `corpus_ocr_hard.jsonl` recall **0.778 → 1.000** (70 → 90 tp,
0 fp), every SDE at 1.000, with the four frozen locks, the coverage corpus
(612 tp / 0 fp) and the negatives corpus (0 findings) byte-identical.

**Leading-letter classes are narrowed by the validator, not by the pattern.**
A leading letter has to stand for a digit the IIN or ABA prefix rules accept,
so the PAN head class is `S G Z` (5, 6, 2) and the routing head class is
`O o I l Z G B` (0, 1, 2, 6, 8). This costs nothing — the validator rejects the
rest regardless — and it is why the aggressive `q` never appears at a head.

**What edge tolerance still does not cover**, deliberately:

- **An Amex PAN whose leading `3` was misread.** Amex IINs are 34 and 37, Visa
  is 4, and *no* OCR letter stands for 3 or 4, so the leading digit of an Amex
  or Visa card is unrecoverable by this route. Pinned as a test, not left to be
  discovered.
- **Recognizers with no checksum.** SSN (allocation rules), NANP phone,
  EIN/ITIN (prefix ranges), bank account (length only), driver's licence,
  passport, green card and the generic identifier shapes keep strict `[0-9]`
  edges. Their gates reject far less of what a wider net collects, and none of
  them lost a single entity to the edge rule on `corpus_ocr_hard.jsonl`
  (SDE_11, SDE_81 and SDE_82 all measure 1.000 there). Widening them would be
  paying precision risk for recall nothing has yet asked for.
- **A letter glued to a number with no separator at all**, e.g.
  `SO4111111111111111`. The tolerant pattern takes the whole run, fails Luhn on
  17 digits, and the strict pattern cannot start inside a lookalike run either.
  Unchanged from before this feature; still a gap.

**Cost**: a second regex pass over each document for those three recognizers,
measured at 1.08–1.15x on the pattern path (`tests/benchmarks/pattern_latency.py`,
interleaved old/new). The tolerant pattern yields nothing on undamaged text, so
no candidate is checksum-validated twice.

Redaction always splices the **original** text — separators/lookalikes are
matched, never deleted (offsets stay exact); canonicalization to digits
happens only inside the validator.

## What OCR tolerance can and cannot recover

Two failure modes, and only one of them is reachable.

**Lookalike letters are solved.** A `0` read as `O`, a `1` as `l`, a `5` as `S`
— these leave a trace, because a letter inside a digit run is visibly damage.
After edge tolerance landed, `corpus_ocr_hard` moved from recall 0.778 to
**1.000**, and raising the corruption rate does not bring it back down: a burst
model that corrupts every eligible character still measures 0.978. That corpus
is now a regression lock rather than a gradient.

**Digit-to-digit confusion is not recoverable, by construction.** A `3` read as
an `8`, a `5` as a `6`: `5589736149465062` is a perfectly well formed card
number that simply is not the one on the page. Nothing in the text says it was
damaged.

The checksum is what lets these recognizers cast a wide net safely — and the
same checksum is what rejects a number whose digits changed. `corpus_ocr_digit`
measures where that boundary sits, and the result follows the validator exactly:

| SDE | recall | what validates it |
|---|---:|---|
| SDE_03 other PAN | 0.444 | Luhn |
| SDE_01 Amex | 0.500 | Luhn |
| SDE_02 routing | 0.714 | ABA weighted checksum |
| SDE_82 phone | 0.933 | area/exchange range rules |
| SDE_11 SSN | 1.000 | allocation rules, no digit checksum |
| SDE_81 tax id | 1.000 | prefix rules, no digit checksum |

Driving that corpus to 1.000 would mean removing the validators, trading a
recall gap for a precision collapse. It is floored at 0.65 recall / 0.95
precision so it can move, and so that a *rise* without a corresponding
validator change gets looked at rather than celebrated.

## Identity propagates; detection does not

Detection is per-occurrence. Identity is not. A model that reads
`Cardmember Marcus Whitfield called` has learned something about the *string*,
not about that sentence — and in a 2400-word transcript that name appears
nineteen more times in phrasings it scores lower.

Measured before this pass, on documents of that shape: **248 of 280 occurrences
covered (0.886), but only 71 of 80 distinct values gone (0.887)**. Per-occurrence
recall of 0.886 sounds survivable. "Nine of ten people's names are still in the
file" is the same measurement stated honestly, and a document with one surviving
occurrence is not redacted.

So every finding's text is searched for again across the document, and the
occurrences no detector claimed are claimed by identity. The values come from
what the detectors found in *this* text, so a name the library has never seen
propagates exactly as well as a common one.

| corpus | before | after |
|---|---:|---:|
| multiwindow, occurrences | 0.886 | **1.000** |
| multiwindow, whole values | 0.887 | **1.000** |
| multiwindow overlap-F1 | 0.816 | **0.877** |

Precision did not pay for it — it rose slightly (0.773 to 0.794), and every
other corpus is byte-identical, including zero findings on the negatives.

Three guards, because the failure mode is redacting the document instead of the
data in it:

- **Word boundaries.** `Vance` must not match inside `Vancouver`.
- **A distinctive value.** `08/28` is a card expiry shared by millions of cards
  and is exactly as much a fraction; `341` is a CVV and a house number. A value
  qualifies on a run of letters or a long run of digits — read off the value,
  not from a list of strings that are too common.
- **Identity-bearing SDEs only**, decided by the catalog's own categories.
  `PIA` is Personally Identifiable *Attribute* — a birthday, an occupation, an
  employer — and many people share one, so a repeat is not the same fact about
  the same person. Everything else names a single entity. A new element inherits
  the right answer from its classification rather than from an enumeration
  somebody has to remember to update.

Propagated findings carry `DetectionSource.PROPAGATED` and the score of the
finding they came from, so the audit trail distinguishes "recognized here" from
"matched by identity". They lose every tie in resolution: a detector that fired
on *this* occurrence knows more about it than one that fired elsewhere.

## The prompt label is the query, not a caption

GLiNER is zero-shot: it scores spans against the *label strings* you put in the
prompt. Those strings are therefore part of the algorithm, and this model is
sharply sensitive to them. Measured on the same three sentences:

| sentence | `"person name"` | `"name"` |
|---|---|---|
| `it's Eleanor Vance.` | `'Eleanor'` = 0.109 | `'Eleanor Vance.'` = **0.552** |
| `This is Marcus Aurelius Brody.` | `'Marcus'` = 0.167 | `'Marcus Aurelius Brody.'` = **0.474** |
| `AGENT_4912 (Sarah Jenkins)` | `'(Sarah'` = 0.225 | `'(Sarah Jenkins)'` = **0.341** |

Two failures at once under `"person name"`: a score 3–5x lower, *and* the wrong
span — it takes the first token and stops. Across the corpora:

| | `"person name"` | `"name"` |
|---|---:|---:|
| ML regression lock, F1 | 0.974 | **1.000** |
| `ml_coverage` SDE_55 recall | 0.833 | **1.000** |
| multiwindow precision | 0.794 | **0.848** |
| multiwindow whole values removed | **1.000** | 0.950 |

The last row is the cost and it is real: four values in ten long synthetic
documents survive that did not before. It is accepted because everything else
moved the other way, including a real call transcript going from four leaked
person names to none.

**More labels is not more coverage.** Mapping *both* wordings to `SDE_55` was
worse than either alone — the ML lock fell to 0.889 and its recall to 0.667 —
because a zero-shot model divides probability across the labels it is given
rather than taking the best of them. Adding a synonym subtracts from the
original.

None of this is visible by reading the labels; it only shows up when measured.
Re-measure before rewording one for readability.
