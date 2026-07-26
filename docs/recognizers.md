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

### Why three recognizers require a digit

SDE_07, SDE_23 and SDE_84 match any long alphanumeric run and require a context
word nearby. In prose that combination turns on itself: the context word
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
| SDE_05 | Driver's license | common state shapes, **context required** | — | driver's license, dl# | 0.40–0.50 / +0.40 |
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
| SDE_48 | Employee ID | ≤2 letters + 5–9 digits, **context required** | — | employee id, badge number | 0.45 / +0.40 |
| SDE_62 | MR number | 9–18 digits, **context required** | — | membership rewards | 0.45 / +0.45 |
| SDE_68 | Partner/FF number | ≤2 letters + 6–12 digits, **context required** | — | frequent flyer, loyalty | 0.45 / +0.40 |
| SDE_55 | Person name (labelled) | capitalised value after an explicit name label (self-contextual) | first token must be Capital+lowercase | — | 0.80 |
| SDE_83 | Travel record locator | 6 mixed alphanumerics, **context required** | must hold a letter *and* a digit | record locator, booking reference, pnr | 0.45 / +0.45 |
| SDE_64 | Mother's maiden name | capitalised word after the phrase + a connector (self-contextual) | — | — | 0.85 |
| SDE_80 | Street address | number + street-suffix grammar; City, ST ZIP; ZIP+4 | — | address, ship to, zip | 0.55–0.75 / +0.20 |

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
and greedy separator runs backtrack to a real digit boundary. Cost: a number
whose first or last digit is *itself* OCR'd as a letter is a documented
recall gap.

Redaction always splices the **original** text — separators/lookalikes are
matched, never deleted (offsets stay exact); canonicalization to digits
happens only inside the validator.
