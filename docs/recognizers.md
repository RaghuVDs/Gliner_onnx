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

### A hesitation is not distance

A caller who stalls before reading a number has not changed the subject, but
the character count says otherwise:

```
My Social Security is 000-12-3401.                                -> <SSN>
And my Social Security is... hang on, let me grab my wallet...
okay, it's 000-12-3401.                                           -> leaked
```

Both are the same sentence with the same label. The second failed because
`SsnShapeRecognizer` — the half of the SSN pair with **no checksum**, which
fires only when context is present — reads its label through a 48-character
window, and the stall is 52 characters long.

So a context word up to `BRIDGE_REACH` (32) characters *beyond* a recognizer's
own window still counts, on one condition: **everything between it and the
candidate has to be filler**. A connector (`is`, `was`, `:`), then at most
eight atoms, each a pause mark or one closed-set discourse filler, optionally
closed by a restating copula (`it's`, `that's`). The atoms are the ones
`recognizers/hesitation.py` already defines for the spoken-credential grammar.

The whole-gap requirement is the design, not a detail. Two weaker rules were
built and measured against 820,800 generated `context phrase × connector × gap
× ordinary number` documents and 1,408 gold values that a spoken stall really
does push out of reach. New findings are counted only where a *real sentence*
stands between the context word and the number — the rest of the cross-product
is a label introducing a number, which is what these recognizers are for:

| rule | gold recovered | new findings across a real sentence |
|---|---|---|
| widen the window to 56 | 1,056 | 853 |
| widen the window to 64 | 1,225 | 7,926 |
| widen the window to 72 | 1,317 | 25,038 |
| widen the window to 80 | 1,362 | 44,983 |
| discount the filler run *adjacent* to the value | 1,309 | 4,938 |
| **require the whole gap to be filler** | **864** | **0** |

Widening is the obvious fix and it is the wrong one: every `context_required`
recognizer then fires on more distant, weaker evidence, and those arms are the
ones with no validator behind them. 72 is the smallest window that reaches the
transcript above, and at 72 the corpora themselves move — a phone number's span
splits in two and 22 labeled documents change answer. The bridge changes none.

The discount rule is the naive reading of "filler should not count", and it is
subtly wrong: it credits the filler run *adjacent* to the value without ever
looking at what came before it, so `Iban. The engineer replaced the compressor,
and — um — 985412300` gets the credit. Requiring the whole gap to be filler is
what refuses that, and it is why the bridge recovers less than the alternatives
and is still the one that ships.

Two departures from the credential filler set, each measured rather than
argued:

- **`okay` / `ok` / `alright` count here.** `credentials.py` excludes ordinary
  sentence adverbs because its bridge reaches a *value*: whatever follows is
  reported as the secret. Nothing here reports anything — the context word must
  already be in the catalog and the candidate must already match a shape — so
  the adverb can only shorten a distance, never invent a finding.
- **`let me grab my wallet` counts; `let me check the invoice total` does
  not.** The object is a closed set of things a caller physically holds. The
  general `let me <any four words>` was built, recovers **not one value more**,
  doubles the new findings, and is rejected: the number after `the invoice
  total` belongs to the invoice, and no regex tells that from a caller fetching
  the thing the number is written on.

The two additions only pay together — 438 gold values recovered with the
credential set alone, 441 with the adverbs, 438 with the retrieval clause, 864
with both — because the transcript is `hang on, let me grab my wallet... okay,
it's` and one atom outside the set breaks the whole gap.

Refused by construction: a bare full stop (not a pause mark), a blank line (the
bridge crosses one newline, never two), and the *forward* direction, which is
unchanged so that a record separator still isolates a CSV row from the row
below it. The backward channel is positive-only — a suppressing context word
gets no extra reach, because a longer negative reach removes findings.

### Context confidence falls off with distance

`has_context` returned a bool, so a context word one character from a candidate
and one 45 characters away bought exactly the same boost, and at 46 the same
word bought nothing. `context_tier` grades the same reach into **near /
medium / far**, each with its own multiplier on the recognizer's existing
`context_boost`:

| tier | gap to the nearest edge of the candidate | boost |
|---|---|---|
| near | 0–12 characters, **or a bridged stall at any reach** | 1.00 × |
| medium | 13–28 | 0.75 × |
| far | 29 to the end of the recognizer's own window | 0.50 × |
| none | outside the window | — |

Both numbers are per recognizer (`context_tier_edges`, `context_tier_scale`)
and both defaults are read off the corpora. The gap is measured to the nearest
**edge** of the candidate, never between centres: a long value is not a distant
label.

**The tiers subdivide the window; they never widen it.** Every multiplier is
≤ 1.0 and non-increasing, checked at construction, so no candidate can score
higher than it did under the flat boost and no candidate can be found that was
not found before. That is what bounds the blast radius of a change that touches
every context-scored candidate in the project.

#### Why the discount is mild, and why a steeper one changes sign

Of the 1,533 context-promoted gold findings in the eight pattern corpora, 1,438
(93.8%) have their context word within 12 characters and 1,284 within four —
the mode is a gap of **one**, which is `label: value`. Against them stand four
context-promoted findings that are not gold, and three of those four have their
context word 5–7 characters away, as close as any real label. **Distance cannot
remove them, and the brief's premise that "distant coincidental words get full
credit" does not survive that count.** What distance can do is settle which of
two recognizers owns a contested span.

The score's only consumer is a threshold, which is itself a step function, so a
discount changes an *outcome* only when it straddles an arm's critical scale
`(threshold − base) ÷ boost`. Those cluster at 0.111–0.286, with a large group
of arms — anything whose base score already clears 0.50 — that no discount can
reach at all. Measured on 22,320 generated documents in which a context word
belongs to a *different* subject from the number after it, that is exactly what
happens: a far multiplier of 0.25 removes **none** of the 524 over-redactions,
and only a multiplier of **zero** removes any:

| far multiplier | over-redactions removed | corpus gold lost |
|---|---:|---:|
| 0.75 | 0 | 0 |
| 0.50 (**shipped**) | 0 | 0 |
| 0.25 | 0 | 0 |
| 0.00 | 263 of 524 | 35 |

A far multiplier of zero is not a grade, it is a window shortened from 48 to
28, and the corpora refuse it: `corpus_coverage` SDE_81 1.000 → 0.957 and
`corpus_tabular` 487 → 480 true positives.

**`(1, 0.6, 0.25)` looks neutral and is not.** It records no net movement on the
corpora — and that is a wash hiding two opposite flips. It recovers an SSN in
`corpus_tabular` doc 41 that a JSON key `"Account Number"` 32 characters away
was claiming as SDE_02, and it *loses* a second SSN in doc 13 whose own label
was far while a rival's was near. A per-SDE tally cancels the two exactly.
`(1, 0.75, 0.5)` wins the first without losing the second, because a discounted
near word must still outrank a discounted far one.

#### What it buys, stated exactly

One document in 668. `corpus_tabular.jsonl` doc 41:

```
{"recordId": 88213, "Account Number": "393471646735", "ss_num": "272-75-3343"}
```

`BankAccountRecognizer` is context-required on `account number`; the key sits 32
characters from the SSN, and at a flat boost it scored 0.85 against
`SsnRecognizer`'s 0.75 for the identical span, so an SSN was filed as a bank
account. **The digits were redacted either way** — what was wrong was the
element, which is what decides the risk tier in the audit trail. Graded, the
distant key is worth 0.65 and the SSN keeps its own span.

Everything else grading does is to the recorded confidence. At the shipped
scale and the default threshold **no arm can lose a finding**: the weakest
pair, the bare-nine-digit SSN and bare-ten-digit phone arms, sit at
`0.35 + 0.5 × 0.30 = 0.50` exactly. That is a ceiling, not slack, and
`test_no_arm_loses_a_finding_to_the_far_tier` names the arm that breaks it.

Per-SDE, over all twelve corpora and both matching modes, only SDE_02 and
SDE_11 move at all (`corpus_tabular`: SDE_02 P 0.940 → 0.959, SDE_11 R 0.983 →
0.992); every other SDE is byte-identical, both paths.

#### Three things distance must not degrade

- **A hesitation is not distance.** A gap that is entirely spoken filler grades
  **near** whatever its character count, and that is answered for a stall
  *inside* the window as well as for one the bridge had to reach out for. The
  distinction is invisible to the speaker and must be invisible here:
  `Social Security is... hold on... it's` is a 29-character gap the ordinary
  window already covers and `... let me grab my wallet... okay, it's` is 52
  characters that only the bridge covers. Grading the first by its length while
  calling the second near would make the boost depend on how long the caller
  hesitated, which is the measure the bridge exists to refuse.
- **Ambient context has no distance.** A column name labels its whole column, so
  row 1 and row 500 are the same evidence and both are near. Inventing a
  distance for it would redact the top of a file and leave the bottom in the
  clear — the failure ambient context was built to fix. When both channels fire,
  the ambient one wins rather than whichever was consulted first.
- **Negative context stays binary.** A graded suppressor suppresses *less*, and
  a finding that should have been suppressed is the failure that matters. The
  negative channel keeps `has_context`, which also keeps the cheaper
  short-circuiting search; `test_reach_is_identical_to_has_context` pins the two
  spellings to one reach so they cannot drift.

#### Asymmetry: decided by measurement, not flattened

The window is `(48, 24)` — a label before a value is stronger evidence than a
word after it. The tier edges are **absolute characters shared by both
directions**, so the asymmetry stays where it already lives: at a medium edge of
28 the backward direction has a far band and a 24-character forward window has
none at all. Expressing the edges as a fraction of each direction's own window
would have flattened exactly that.

The stronger alternative — demote a forward hit by one further tier — was built
and measured over all eight pattern corpora in both modes: **not one cell
moves**. It is inert because the only forward hits it could demote are the few
in 13–24 and none of them is contested.

#### The far tier is not extended past the window, and here is what that cost

Reaching further back is a recall gain and a precision risk, so it was measured
rather than argued. It is refused twice over:

| reach added | tp | fp | what broke |
|---|---:|---:|---|
| +0 (**shipped**) | 3486 | 5 | — |
| +4 | 3492 | 6 | tabular SDE_02 precision 0.940 → 0.897 |
| +8 | 3494 | 16 | **`corpus_negatives.jsonl` 0 → 1 finding** (SDE_81) |
| +16 | 3518 | 17 | above, and unreachable — see below |

The negatives corpus must measure zero on the pattern path, and eight
characters of extra reach puts a finding on a document whose correct output is
unchanged text. Grading does not make it safe: `graded + reach 8` breaks the
same gate. That is the answer to "if far-tier reach cannot be made safe, ship
near/medium only" — near and medium are shipped, and the far *band* stays
inside the existing window.

It would also be capped at **eight characters** regardless. `CONTEXT_CARRY` is
96 and must cover the widest backward window (56) plus `BRIDGE_REACH` (32) = 88,
or a value's score would depend on where a batch boundary fell;
`test_carry_covers_every_backward_context_window` pins it. Anything past +8
needs that constant raised, which is a change to `adapters/driver.py`.

#### Requiring a minimum tier, and what it costs

`context_required` arms have no checksum behind them, so demanding a *nearer*
word before they may fire looks protective. `context_min_tier` exists per
recognizer and defaults to `FAR`, which is exactly today's reach, because the
alternative was measured:

| minimum tier | tp | fp | what moved |
|---|---:|---:|---|
| far (**shipped**) | 3486 | 5 | — |
| medium | 3466 | 5 | coverage SDE_40 and SDE_81 both 1.000 → 0.957; tabular SDE_02 47 → 40 tp |
| near | 3408 | 5 | checksum-fail SDE_03 recall 1.000 → 0.333 |

Eighteen gold findings to remove two false positives, and it takes
`corpus_coverage` off its 1.000 lock on two SDEs. Refused.

#### Out of scope, and worth a follow-up

Two adjacent ideas were deliberately not built. **Accumulating evidence from
several distinct context words** is the one with a measured motive: the three
documents grading corrects are all one recognizer's label outbidding another's
on the same span, and a count of distinct labels would separate them on
evidence rather than on arithmetic. **Weighting negative context** is the other,
and it should stay out until someone can show a suppression that is wrong
*because* it was far — the direction of that failure is a leak.

`(4, 28)` was also measured and not taken: it removes two more mislabels
(P 0.9986 → 0.9991) and is never worse at any threshold tried, but the two
documents it wins are values redacted either way, and it rescales 154 findings
whose boosts were calibrated flat.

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
| SDE_36 | CVV | 3–4 digits, **context required** | none possible — see "What validates what" | cvv, cvc, security code | 0.50 / +0.40 |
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
| SDE_40 | Date of birth | numeric + textual dates, **context required** | real calendar day, not in the future, age ≤ 130 | dob, born, birth date | 0.50 / +0.40 |
| SDE_09 | Password / PIN | value after `password:` / `pin is`, quotes stripped (self-contextual) | — | — | 0.90 |
| SDE_04 | Security Q&A | value after `security question/answer:`; classic prompts | — | — | 0.80–0.85 |
| SDE_84 | GUID | RFC-4122 shape | — | — | 0.90 |
| SDE_84 | Merchant/token/PAR | generic id, **context required** | must contain a digit | merchant id, token, par | 0.45 / +0.40 |
| SDE_23 | Online identifier | 16–128 id chars, **context required** | must contain a digit | cookie, session id, device id | 0.40 / +0.45 |
| SDE_23 | MAC address | six `:`/`-` octet pairs, or three `.` quads | 12 hex digits; not all-zero / broadcast; dotted form needs a hex letter | mac, hardware address, bssid | 0.85 / +0.10 |
| SDE_48 | Employee ID | ≤2 letters + 5–9 digits, **context required** | — | employee id, badge number | 0.45 / +0.40 |
| SDE_62 | MR number | 9–18 digits, **context required** | — | membership rewards | 0.45 / +0.45 |
| SDE_68 | Partner/FF number | ≤2 letters + 6–12 digits, **context required** | — | frequent flyer, loyalty | 0.45 / +0.40 |
| SDE_55 | Person name (labelled) | capitalised value after an explicit name label, written or spoken (self-contextual) | first token must be Capital+lowercase | — | 0.80 |
| SDE_83 | Travel record locator | 6 mixed alphanumerics, **context required** | must hold a letter *and* a digit | record locator, booking reference, pnr | 0.45 / +0.45 |
| SDE_64 | Mother's maiden name | capitalised word after the phrase + a connector (self-contextual) | — | — | 0.85 |
| SDE_80 | Street address | number + street-suffix grammar; City, ST ZIP; ZIP+4 | — | address, ship to, zip | 0.55–0.75 / +0.20 |
| SDE_56 | Insurance policy | hyphenated token or letter-prefix + digits, **context required** | must hold a letter *and* a digit | policy number, insurance policy, insurer | 0.45 / +0.40 |

### Which conversational name frames are safe, and which are not

Speech does not write `Name: X`; it says `my name is X`, `this is X`,
`speaking with X`, `X here`. The field-label recognizer took SDE_55 from 0.833
to 0.944, so the same approach looks like it should transfer. It does not
transfer evenly, and the difference is measurable.

Each candidate frame below is the *same* `_NAME` value grammar behind a
different lead-in, so the table measures the frame and nothing else. Scored on
12 sentences containing a person, 41 sentences of ordinary call-centre and
enterprise English, and all 668 documents of the negatives and coverage
corpora:

| frame | people found | prose FPs | corpus FPs | what it captures instead |
|---|---:|---:|---:|---|
| `my/her/his … name is X` | 6/12 | **0** | **0** | — |
| `this is X` | 1/12 | 7 | 0 | `Salesforce`, `American Express`, `Chase Bank`, `Monday's` |
| `speaking with X` | 1/12 | 4 | 0 | `Compliance`, `Legal`, `Underwriting`, `Collections` |
| `X here` | 1/12 | 3 | 0 | `Marketing`, `Compliance`, `Legal` |
| `SPEAKER:` at line start | 1/12 | 7 | **3** | `Balance`, `Address`, `Notes`, `Status`, `Residence` |

Only the first is shipped. The other four fail on the standard the field-label
recognizer was built to meet, and they fail *structurally*: after `this is` the
value is an unrestricted capitalised phrase, and `Salesforce`, `American
Express` and `Chase Bank` are Capital-then-lowercase exactly like `Sarah
Jenkins`. There is no rule over characters that separates them — the evidence
is semantic, which is what the model is for. The last row is the worst of the
four: every field label in every form is Capital-then-lowercase, so it takes
`Balance`, `Address` and `Notes` and breaks the negatives gate outright.

Those four frames are **already covered by the model**, measured on the
sentences in the brief: `Am I speaking with Marcus Brody?` → 0.698,
`This is Marcus Aurelius Brody.` → 0.578, `My name is Aisha Patel.` → 0.898,
`AGENT_4912 (Sarah Jenkins)` → 0.667, against a 0.30 threshold. Adding a
pattern that redacts `Salesforce` to reach names the model already scores at
twice the threshold is a bad trade.

**The shipped arm requires the word `name`**, which the field-label arms do not.
A role noun followed by a copula is a sentence about status, not about a person:
`the beneficiary is Trust`, `the applicant is Pending`, `the contact is
Unknown`, `the employee is Active`. Dropping the requirement produced a finding
on all eight such sentences. `Beneficiary:` heading a column is still a person
field, so the punctuation arms are unchanged.

The owner is a possessive pronoun or one of the same role words; `the` is not
accepted, because `the name of the file is Report` is ordinary and nothing after
`the` bounds how far the label can reach. Qualifiers between owner and `name`
are an explicit bounded set (`full`, `legal`, `given`, `first`, `last`,
`preferred`, `complete`), which is what stops `my file name is Report.xlsx`.

### A password is not shaped like a word

`password` is a word people write sentences about, and the connector between the
keyword and the value is a verb, so the SDE_09 grammar reached straight into
ordinary English. Measured on twelve realistic password sentences, six produced
a finding and every one of them was a word from the sentence:

| text | reported as the password |
|---|---|
| `The password was changed yesterday.` | `changed` |
| `Your password is expired, please call back.` | `expired` |
| `The passcode was reset by the branch team.` | `reset` |
| `password is not set` | `not` |
| `Password: unknown` | `unknown` |
| `The password is set to expire in 30 days.` | `set` |

An **unquoted** password value may therefore not be a bare run of lowercase
letters. Every SDE_09 gold value in the corpora carries a digit, a capital or a
separator — `Copper#Kettle9`, `Tr0ub4dor&3`, `correct-horse-battery`,
`Zephyr-Quill-42` — and none of the six false positives carries any, so the rule
is read off the value and needs no list of English words. Inside quotes the
guard is skipped: `password: "sunflower"` is a literal because the writer marked
where it starts and ends.

The lookahead is written `(?-i:[a-z])`. The pattern is IGNORECASE, so a plain
`[a-z]` would match `Copper`'s leading capital and reject **every** real
password — a silent non-detection of the whole recognizer rather than a visible
error. That is the same trap the maiden-name pattern fell into when `[A-Z]`
captured the word `empty`, and `test_the_guard_does_not_reach_a_real_password`
is what catches it from the other side.

Two costs, both pinned as tests rather than left to be discovered:

- `password: sunflower` is no longer found. It is indistinguishable by shape
  from `password: expired`. Quoting it recovers it.
- `password: TBD` is still found. `TBD` and `N/A` are shaped exactly like a
  short all-caps password, and no structural rule separates them — the name
  recognizer can reject them only because a name is Capital-then-lowercase.

### Credential values as speech writes them

`password: X` is the form a config file uses. A transcript writes the quotes,
and puts a phrase where the config file puts a colon:

```
The temporary password is: "P@ssw0rd_May2026!"
Your PIN is set to 4920.
```

The old connector was `(?:is|was|[:=])` — one alternative, exactly one token
wide. So `password is:` matched **nothing at all**: `is` consumed the verb and
the value grammar then started on the colon, which is not two non-space
characters. The connector is now verb, punctuation, or verb-then-punctuation,
never neither, over a bounded set of explicit phrases:

| arm | example |
|---|---|
| `is` / `was` | `password is X` |
| aux + `set to` | `PIN is set to 4920`, `passcode has been reset to X` |
| bare `set to` | `password reset to X` |
| aux + `changed`/`updated`/`rotated` + `to` | `passphrase was changed to X` |
| aux + `now` | `pin number is now 442282` |
| any of the above + `:` or `=` | `password is: "X"` |

**Explicit phrases, not a gap.** A bounded run of any words — the shape the
security-question label uses — would let `password` reach a value three clauses
away, and it is the value guard above, not the connector, that has to hold the
line once the connector is a verb. Every new arm is therefore paired with a
sentence that ends in an ordinary word (`is set to expire in 30 days`,
`was reset to the default`), and those eight sentences are in the negatives
corpus, which grew 86 → 100 documents across this work and stays at 0 findings.

The punctuation tail is a bounded whitespace run rather than `\s*`: two adjacent
unbounded whitespace runs is the shape that backtracks quadratically, and the
ReDoS ceiling is seven added cases, each 50 000 characters of the connector's
own vocabulary repeated.

The quotes belong to the sentence, not to the secret, so SDE_09 matches them as
a **conditional pair** — `(?(q)…)` requires a closing quote only when an opening
one was taken. Masking then produces `password is: "<PASSWORD>"`, which still
shows the reader that a quoted literal stood there.

The conditional is what makes the widening safe in the direction that matters. An
optional closing quote would let a malformed pair drop the value entirely; with
the conditional, an unterminated quote falls back to the bare grammar and keeps
exactly the span it produced before. Over-redacting one punctuation character is
cosmetic; losing a password because its quoting was malformed is a credential in
the clear, so the fallback is the only acceptable failure direction and it is
pinned by `test_an_unpaired_quote_never_loses_the_value`.

## What validates what, and what cannot be validated

Seventeen of the forty-five shipped recognizers have no `validate()` override —
17 of the 29 pattern-covered elements have one somewhere — and that count says
almost nothing on its own. `1984-13-45`, `1780-01-01`, `A-1` and `A12` are all
rejected today with no validator involved, because the constraint lives in the
pattern instead. Both placements are legitimate. What is not legitimate is a
recognizer where nobody decided — where the answer to "what stops this from
matching anything?" is that nobody looked.

`tests/unit/test_validation_coverage.py` is the gate for that. A recognizer
cannot reach `build_recognizers` without an entry declaring which of four things
it is, and the test checks the claim against the code: a class declared
`validator` must really override `validate()`, a class declared otherwise must
really not, and every entry must carry a reason at least a sentence long. The
detectable SDEs no pattern recognizer claims are declared model-only against the
registry, so a newly detectable element cannot slip through either.

| SDE | element | what constrains a candidate | placement |
|-----|---------|-----------------------------|-----------|
| SDE_01 | Amex PAN | Luhn + IIN 34/37 + 15 digits; shape arm calls the same `amex_pan_shape` and requires Luhn to *fail*; the "ending in NNNN" partial has no checksum to run, so the disclosure wording is the gate | validator + pattern |
| SDE_02 | Bank account, routing, IBAN | ABA prefix + mod-10 weighted sum; `aba_prefix_valid` on the shape arm; IBAN registry country, registry length and ISO 7064 MOD-97-10; 6–17 digits after separator strip | validator |
| SDE_03 | Other-network PAN | as SDE_01, over the Visa/MC/Discover/JCB BIN ranges | validator + pattern |
| SDE_04 | Security Q&A | **nothing checkable.** A challenge answer is free text — a street, a pet, a school. The prompt wording is the whole evidence | unvalidatable |
| SDE_05 | Driver's licence | the `DL-` form's state suffix must be a USPS code; the generic form is a per-state shape with mandatory context. There is no national format and no checksum | validator + pattern |
| SDE_06 | Green card | 3 letters + 10 digits, or A + 8–9 digits, with mandatory context. USCIS numbers carry no check digit | pattern |
| SDE_07 | National ID | must contain a digit, with mandatory context | validator |
| SDE_08 | Passport | 9 digits or letter + 8, with mandatory context. A US passport number carries no check digit | pattern |
| SDE_09 | Password / PIN | **nothing checkable.** A secret has no structure by design. The pattern refuses a bare lowercase word and requires a bridged value to be quoted — evidence about the sentence, not about the value | unvalidatable |
| SDE_10 | Geo coordinates | lat ±90, lon ±180, ≥3 decimal places | validator |
| SDE_11 | SSN | SSA allocation rules plus the published-fake list; `ssn_shape` on the weak arm; the partial is four digits behind an explicit "ending in" | validator + pattern |
| SDE_12 | Track data | Luhn over the PAN captured inside the rigid track framing | validator |
| SDE_13 | Biometric information | model only — prose, gated by the score threshold | model |
| SDE_23 | Online identifier, MAC | must contain a digit; 12 hex digits that are neither all-zero nor broadcast | validator |
| SDE_25 | Protected health information | model only — prose | model |
| SDE_35 | Card expiry | month 1–12, year inside 2000–2099 | validator |
| SDE_36 | Card security code | **nothing checkable, and nothing is possible.** 3–4 digits, no checksum, no structure: every 3–4 digit string is a valid CVV. The one cross-field rule available was measured and rejected — see below. Mandatory `cvv`/`cvc`/`cid`/`security code` context is the whole gate | unvalidatable |
| SDE_40 | Date of birth | a real calendar day, not in the future, inside a human lifespan — see below | validator |
| SDE_45 | Email | RFC-lite `local@domain` grammar with a dotted domain. Deliberately **no TLD list**: a list goes stale, and for a redactor over-rejecting an address is worse than passing an odd one | pattern |
| SDE_46 | Emergency contact | model only — prose | model |
| SDE_48 | Employee ID | ≤2 letters + 5–9 digits, with mandatory context | pattern |
| SDE_49 | Employer name | model only — a proper noun | model |
| SDE_55 | Person name | **nothing checkable.** A name carries no checksum, and Capital-then-lowercase is satisfied by `Salesforce` and `Chase Bank` exactly as by `Sarah Jenkins`. The explicit name label is the evidence | unvalidatable |
| SDE_56 | Insurance policy | must hold a letter *and* a digit | validator |
| SDE_57 | IP address | octet range 0–255 with no leading-zero shorthand; `ipaddress` parses the v6 form | validator |
| SDE_62 | Membership Rewards number | 9–18 digits, with mandatory context | pattern |
| SDE_64 | Mother's maiden name | **nothing checkable** — a maiden name is a person name; see SDE_55 | unvalidatable |
| SDE_66 | Occupation | model only — a common noun phrase | model |
| SDE_68 | Partner / frequent-flyer number | ≤2 letters + 6–12 digits, with mandatory context | pattern |
| SDE_77 | Social media profile | model only | model |
| SDE_80 | Street address | **nothing checkable.** An address is only verifiable against a postal database, which is not a dependency this library has. The street-suffix grammar is the shape | unvalidatable |
| SDE_81 | Tax ID | EIN campus prefixes; ITIN group ranges; `itin_shape` on the weak arm | validator |
| SDE_82 | NANP phone | area and exchange rules, N11 areas excluded | validator |
| SDE_83 | Travel record locator | must hold a letter *and* a digit | validator |
| SDE_84 | GUID, merchant / token / PAR | RFC-4122 8-4-4-4-12 hex layout; the generic identifier arm must contain a digit | validator + pattern |
| SDE_85 | Username | model only | model |

### A date of birth has to be a day somebody could have been born on

`Date of birth is 2099-01-01.` was reported as SDE_40 at 0.90, and the
recognizer had no validator at all. The pattern cannot supply one: its month and
day are independent alternations, so it rejects `1984-13-45` and accepts
`1900-02-29` and `02/30/1985`, which are equally not days. The calendar check is
therefore not new policy — it finishes the rejection the pattern's own field
bounds start — and `date()` is where leap years and 30-day months already live
correctly.

Three bounds, and only one of them is a judgement call:

- **A real calendar day.** `1900-02-29` out (divisible by 100), `2000-02-29` in
  (divisible by 400), `02/30/1985` out.
- **Not in the future.** A person born tomorrow has not been born, so this is a
  fact rather than a heuristic, which is why it rejects rather than reduces the
  score. It is the DOB counterpart of `expiry_plausible`.
- **Inside a human lifespan**, and this one is deliberately chosen *not* to
  bite. The patterns already floor the year at `(?:19|20)\d{2}`, so an age cap
  has nine years of range to act in against today's clock and rejects nothing
  inside it: the oldest people alive are 114–117 and the oldest ever verified
  reached 122. 130 first refuses a pattern-reachable year in **2031**. A tighter
  cap would buy no measurable precision — a 19xx date beside "born" is a birth
  date — and would spend recall on the people least able to afford it. It is
  written down anyway, because a lifespan rule does not belong in a regex's year
  prefix, and it is tested with an injected clock rather than left inert.

The bare numeric form is accepted on **either** day/month reading. `04/11/1985`
is 11 April to most of the world and 4 November in the United States, and the
token does not say which; the pattern accepts 1–31 in both positions for exactly
that reason. Guessing a locale would reject a real date roughly half the time in
whichever half of the world guessed wrong. The cost is stated and bounded: both
readings share the four-digit year, so a future *year* is rejected under both,
and the slack is confined to the current calendar year — at most eleven months.
`test_the_future_slack_the_ambiguity_buys_is_bounded_to_the_current_year` pins
it.

**The accepted cost is that a rejected date stays in the clear.** If `2099` is a
typo for `1999`, the month and day survive. Two things bound that, and neither
is an argument that it does not happen. The value that survives is not the
person's date of birth — it is a date that is wrong — and SDE_40 is the
catalog's lowest tier (P3, PIA, not identity-bearing), so it does not carry the
"fifteen of sixteen correct digits is not anonymous" argument that keeps the PAN
and IBAN shape arms alive. An element that did carry it would get a shape arm,
not a looser validator.

### The CVV length is not checked against the card beside it

    Amex 3782-822463-10005 with CVV 341.    -> 341  is reported
    Visa 4111-1111-1111-1111 with CVV 3412. -> 3412 is reported

An Amex CID is four digits and every other network's CVV is three, so both of
those are internally inconsistent. Enforcing the rule was implemented as a
measurement and **rejected**. Four findings, in the order they mattered.

**It is reachable.** `re.Match.string` is the whole view, so a `validate()` can
read the text around its own candidate. "A validator sees one match and no other
findings" is only half true, and access is not the reason to decline.

**There is no precision to buy.** Over the nine pattern corpora (1393
documents), SDE_36 scores 23 true positives and **0 false positives** —
precision 1.000. A rejection rule can only remove findings, so on the measured
data every rejection it makes destroys a true positive:

| variant | rejects | of which TP | of which FP | SDE_36 recall |
|---|---:|---:|---:|---:|
| shipped (no cross-check) | 0 | 0 | 0 | 1.000 |
| brand from a detected PAN within 64 chars | 2 | 2 | 0 | 0.913 |
| brand from a brand *word* within 64 chars | 4 | 4 | 0 | 0.826 |

Two of those losses are `cvv 349` and `cvv 731` beside an Amex PAN in
`corpus_coverage.jsonl`, and two more are `cid 643` / `cid 515` beside the word
`Amex`. Three shipped assertions break with the rule as well
(`test_the_expiry_survives_the_cvv_beside_it`, the pattern-only engine round
trip, and the coverage corpus rows). The generator does pick a CVV length
independently of the brand, so the *specific* four are synthetic — but the
zero-false-positive term is not, and it is the term that decides: there is no
upside for the rule to trade against.

**The rule is wrong even where it is free.** A candidate only becomes SDE_36
because the document called it a security code — context is mandatory and the
list is `cvv`, `cvc`, `cid`, `security code`, `card verification`. A brand
disagreement has three explanations: the code was transcribed wrong, the code
belongs to a different card than the PAN beside it, or the data is synthetic. In
the first two the value is a live security code, and refusing it publishes a CVV
under a heading that says CVV. That is "An instrument that fails its checksum
leaks whole" with the word *checksum* replaced, and this project already paid
for that lesson once.

**It cannot be kept honest at this layer.** A validator sees text, not findings,
so it cannot know whether the digits beside it were actually accepted as a PAN —
Luhn may have failed, `is_amount_list` may have refused the run, or the shape arm
may have claimed it at a different score. Re-deriving the brand inside the CVV
validator means a second copy of the IIN table that can drift from
`validators.amex_pan_shape`, which is the exact failure the shape/checksum split
in that module was written to make impossible.

Where it belongs, if anywhere: a post-resolution pass, where every finding is
visible, expressed as a **consistency signal on the audit record** and never as
a rejection — "this document's CVV and PAN disagree" is a data-quality fact
worth recording and not a reason to leave the CVV in the clear. SDE_36 already
scores 0.90 with context, so such a pass has no score work to do either, which
is why none is proposed. `tests/adversarial/test_cvv_brand_crossfield.py` locks
the refusal so the next reader, who will have the same idea, finds the numbers
before spending the recall.

## ML recognizers (GLiNER)

| SDE | Model label | Threshold |
|-----|-------------|-----------|
| SDE_55 | name | 0.30 |
| SDE_80 | street address | 0.30 |
| SDE_49 | organization name | **0.45** (calibrated: internal team mentions score ~0.37) |
| SDE_25 | health information | 0.30 |
| SDE_13 | biometric identifier | 0.30 |
| SDE_66 | job title | **0.40** (calibrated: "Customer" scores ~0.32) |
| SDE_64 | mother's maiden name | 0.30 |
| SDE_46 | emergency contact | 0.30 |
| SDE_77 | social media handle | 0.30 |
| SDE_85 | login name | 0.30 |
| SDE_83 | travel record locator | 0.30 |

Every one of these strings has been measured against alternatives; see
"Sweeping the labels" below for what was tried and rejected.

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

### An instrument that fails its checksum leaks whole

The IBAN pair was the first place this shape was needed. It was not the only
one, and the four elements that also needed it were the four largest leaks in
the library.

A real 30 KB call-centre document lost roughly **forty values across twenty
records**. PAN, SSN, ITIN and ABA routing were each gated on a validator alone,
so a value that fails its rule was emitted *nowhere at all* rather than at a
lower confidence:

    SSN is 000-12-3403.                    ssn_valid  False   area 000
    My tax ID ITIN is 900-12-3404          itin_valid False   group 12
    Visa 4000-1234-5678-9010               luhn       False
    AMEX PAN 3787-000000-00010             luhn       False
    Discover 6500-0000-0000-0009           luhn       False
    MasterCard 5300-0000-0000-0016         luhn       False
    routing number 021000022               aba        False

**Failing a checksum is not evidence that a value is not sensitive.** It is
evidence that the value was transcribed, scanned or typed imperfectly, and
fifteen of sixteen correct digits is not anonymous. So each of the four now
carries a second arm built exactly like `IbanShapeRecognizer`:

| element | strong arm gate | shape arm's value guard | context |
|---|---|---|---|
| SDE_01 Amex PAN | Luhn + IIN 34/37 + len 15 | `amex_pan_shape` | narrow card list |
| SDE_03 other PAN | Luhn + BIN + length | `other_network_pan_shape` | narrow card list |
| SDE_11 SSN | SSA allocation rules | `ssn_shape` (area < 900, not a published fake) | `ssn`, `social security` |
| SDE_81 ITIN | group table 70-88/90-92/94-99 | `itin_shape` (leading 9) | `itin`, `tax id` |
| SDE_02 routing | ABA weighted sum | `aba_prefix_valid` (38 of 100 prefixes) | `routing`, `aba`, `rtn` |

Three properties carry every one of them, and none is decorative.

**The value guard is the strong arm's own test, reached through the same
function.** `is_amex_pan` is now literally `amex_pan_shape(d) and luhn(d)`, and
the shape arm calls `amex_pan_shape`. A hand-copied IIN table in a weak arm
would drift from the real one on the first BIN-range update, and the drift
would be invisible — the weak arm would quietly start claiming a class of value
nobody chose. `test_a_strong_validator_is_exactly_its_shape_half_and_its_
checksum` pins the relationship.

**The shape arm rejects anything the checksum arm accepts.** One candidate, one
owner, one score — otherwise a valid PAN could be reported twice and the audit
trail would carry two different confidences for one disclosure. Scores cap
below the strong arm in every pair (PAN 0.85 vs 0.90+, the other three 0.75 vs
0.90+).

**Context is mandatory and the list is narrower than the strong arm's.** This
is the whole precision budget. The checksum arms can afford a broad list
because context is only a boost there; the shape arms have nothing else, so
`payment`, `account number` and bare `credit`/`debit` come off the card list
and `bank`, `wire`, `ach` and `swift` come off the routing list. All four of
those are `BankAccountRecognizer`'s territory under the same SDE id, and a weak
arm firing on another recognizer's label is how one number ends up reported as
two different things.

**What it measured.** `corpus_ocr_digit` is the corpus built to sit on this
boundary, and it moved from recall 0.722 to **0.933** with precision *rising*
(0.985 to 0.988 — the same single false positive over nineteen more true ones).
Routing 0.714 -> 1.000, Amex 0.500 -> 0.900, other PAN 0.444 -> 0.852. No
finding was lost on any of the ten corpora, and `corpus_negatives.jsonl` stayed
at zero findings on both paths.

The six that remain are unreachable for a stated reason: digit-to-digit
confusion in the *first two* characters turns `34...` into `84...`, and no
shape arm can recognise a BIN that is no longer there.

**Two false positives were measured and designed out, not argued away.** Built
with the checksum arm's separator tolerance, the routing shape arm reported
`2.12.156.146` — an IPv4 address, which strips to 212156146 — and `31-8966233`
— an EIN — as SDE_02. The first is `BankAccountRecognizer`'s documented
`10.50.2.11` failure appearing in a second element; the second is a whole other
SDE's value under the wrong label. Both go away by requiring **nine unbroken
digits**: a routing number is printed as a single MICR field, and every routing
miss in `corpus_ocr_digit` is contiguous, so the restriction costs nothing.
More generally the shape arms take strict edges and the standard view only —
edge tolerance and the dictation view exist to recover damage a checksum can
then re-confirm, and there is no checksum here to re-confirm it.

### The corpora believed the defect, and two of them had to be corrected

This change could not be measured without first fixing what was measuring it.

`corpus_negatives.jsonl` did not merely happen to contain near-miss
instruments; `gen_fixtures.py` **manufactures** them. `bad_luhn_16` takes a
valid Visa and corrupts its last digit — which is the report's "a transcribed
PAN with one wrong digit", exactly — `bad_aba` does the same to a routing
number, and `bad_ssn` builds an area of `000` or a group of `00`. Each is then
written beside its own field label ("The card number the member read back,
`{v}`, failed validation twice") and asserted to be text whose correct output
is unchanged.

Sixty such documents move to `corpus_checksum_fail.jsonl` as gold, and fourteen
in the frozen structured corpus are relabelled where they sit. **The generated
text is byte-identical in both cases and no random draw moved**, so the other
eight corpora regenerate unchanged and the frozen locks still lock the same
documents. This is the move already made for `3C:22:FB:8A:11:04` when MAC
detection landed: it was a correct negative only because nothing detected the
element, and the string was always a real one.

Two families deliberately stay negative, and both are costs rather than
oversights:

- **`Reference <near-miss Visa> logged for audit`** — sixteen digits under a
  word that names no payment instrument. The card shape arm is context-gated
  not to claim it, so this document pins the precision half of that trade: if
  the card context list ever widens to reach `reference`, it turns red.
- **`ssn 9xx-NN-NNNN was rejected as invalid`** — `ssn_shape` holds area 9xx
  back for the ITIN pair, and the ITIN pair needs ITIN wording, which that
  sentence does not have. Neither arm claims it. A real, deliberate gap,
  recorded where a test will notice if it changes.

Thirteen new hard negatives were added in exchange, all of them ordinary
invoice, SKU, batch, quantity and version numbers sitting *inside* a card, SSN
or routing context window — the only place a context-gated shape arm can do
harm, and therefore the only place a negative is worth writing.

### Separators between digit groups, and the one that could not be made safe

`SEP_RUN` is `[ \t.\-_/\\!]{0,3}`, and three of the four renderings reported
against it reached the recognizers as unrelated numbers:

    3782 -- 822463 -- 10005     four characters; the bound was three
    3782 | 822463 | 10005       the pipe is not in the class
    3782~822463~10005           nor is the tilde
    3782... 822463... 10005     already worked, via the dictation view

The last one is worth stating because it was verified before anything changed:
it goes through the dictation view's rejoining rule, so the separator work is
not credited with it.

`SEP_RUN_WIDE` is `[ \t.\-_/\\!|~]{0,4}` and is **confined to the checksum-gated
arms**, as a third `PatternDef` after the two that shipped — so the widening is
additive by the same argument edge tolerance uses, and `_pan_patterns()[0]` is
still character-for-character the pattern that shipped before. No context-only
shape arm receives it, because a wider class buys recall by letting a candidate
reach further, which is the same thing as letting it reach into the *next*
number. Luhn is what rejects a wrong join; where there is no checksum, a wrong
join is a false positive with nothing behind it.

**The comma was implemented, measured and refused.** `3782, 822463, 10005` was
reported with the other three and is not fixed. In the data that contains
commas most, the comma is not a group separator at all — it is the field
delimiter — so joining across it merges adjacent columns, and the merged
candidate then wins the overlap contest on span length and **deletes** the
correct finding. On `corpus_tabular.jsonl`, exact mode:

| | tp | fp | fn | P | R |
|---|---:|---:|---:|---:|---:|
| comma admitted | 479 | 11 | 212 | 0.978 | 0.693 |
| comma refused | 487 | 3 | 204 | 0.994 | 0.705 |

    4063222519459677,584     a PAN glued to the next CSV column: 19 digits, a
                             valid Visa length, valid Luhn, and it swallowed
                             the correct 16-digit finding
    533-7126,267-97-4646     a phone tail glued across the delimiter to an SSN,
                             and reported as SDE_03
    -40-3012                 what was left of that SSN

The checksum is not sufficient here, and the number says why: **4327 of 200 000
sampled random sixteen-digit runs satisfy a real BIN, a real length and Luhn
together** — about one in forty-six — and a column boundary offers far more
than forty-six candidates per file. Every other widening left all ten corpora
unchanged; this one did not, so it is not shipped, and
`test_separator_widening.py` asserts its absence so that re-admitting it turns
a test red rather than turning up in a differential.

Measuring that also exposed a **pre-existing** false positive, now fixed:
`Card batch 4 850.00 / 1 234.56 / 9 012.34 / 5 678.90` collapses to nineteen
digits beginning with 4 and passes Luhn, and the *shipped* `SEP_RUN` already
matched it, because space, dot and slash were always in the class.
`is_amount_list` refuses a run containing a two-digit decimal group — a card is
printed in groups of four, five or six, never two — and it costs no recall on
any of the ten corpora.

### `555` is not why those two numbers leaked

Reported as: "`555-019-2831` and `555-018-3721` leak; the recognizer rejects
area code 555, which is correct for real NANP data but means every
fictional/test number leaks."

`NanpPhoneRecognizer` has no rule about area code 555. `555-867-5309` and
`555-555-5555` are both redacted today. What rejects those two numbers is the
**exchange**: a NANP central-office code must begin 2-9, `019` and `018` begin
with `0`, and `validate` refuses on `digits[3] < "2"`. The controlled
experiment settles it — `415-019-2831` and `212-018-3721` leak identically, so
the area code is not the variable. `212-555-0123`, which is the form NANP
actually reserves for fiction (exchange 555, line `01XX`), is redacted.

**The rejection stays.** Relaxing the exchange rule would weaken an existing
validator, and it is the rule doing the most work: it is the only thing keeping
`call log ref 300-019-2831` and `part 415-012-3456` out of SDE_82.

The residual is real. A phone number with an impossible exchange is still
somebody's phone number as it was typed, exactly as an SSN with an impossible
area is, and the two-arm treatment above would fix it. It was not applied
because `NNN-NNN-NNNN` beside the word `call` is a far weaker shape than any of
the four that were: no checksum, no issuer table, no allocation table to serve
as a value guard. A shape arm with nothing behind it is precisely the thing
that starts firing on ordinary numbers.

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
- Dictation view: spelled-out letter runs (`e-l-e-a-n-o-r` → `eleanor`) and
  interrupted digit groups (`3782... 822463... 10005`)

## The dictation view

Call transcripts and dictated records spell things out, and a value spelled
letter by letter matches no grammar written for typed text. `normalize/
dictation.py` derives a view through `NormalizedText.derive`, the same
mechanism the de-obfuscation view uses, so findings keep original-text offsets
and a collapsed run redacts in full.

**The views chain.** De-obfuscation is derived from the dictation view rather
than from the standard one, because the two constructs arrive in the same
breath and each leaves the other's input unreadable:

```
e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m   (original)
eleanor dot vance at example dot com               (dictation view)
eleanor.vance@example.com                          (de-obfuscated view)
```

Neither view reaches that address alone. `SDE_45` reads all three, because a
spelled-out-but-not-obfuscated address (`e l e a n o r@example.com`) builds no
de-obfuscated view at all.

### What collapses, and what deliberately does not

A run of **three or more** single letters joined by one `-` or `.`. Three is the
threshold because two single letters is every hyphenated word in the language:

| collapses | left alone | why |
|---|---|---|
| `e-l-e-a-n-o-r` | `e-mail`, `X-Ray`, `T-Mobile` | second token is a word |
| `V-A-N-C-E` | `Coca-Cola`, `Mendez-Ortiz` | both tokens are words |
| `e.l.e.a.n.o.r` | `A-1`, `F-16`, `3-D`, `U-2` | not two letters |
| `a-b-c` | `DL-83920194-OR` | two-letter tokens, digits between |
| `a-b-c-d-e-f-g-h` | `a-b`, `A-B` | a run of two is not a run |
| | `1-2-3`, `a-1-b` | a digit breaks the run |
| | `E L E A N O R` | space is not a separator here |

Two rules beyond the three-letter minimum, and each is a measured over-collapse
rather than a precaution:

- **The third letter must itself be lone.** Counting any letter made the `d` of
  `and` the third member of a run, so `and a T-Mobile` collapsed to
  `and aT-Mobile` — two ordinary words and a brand, rewritten because one
  article stood between them.
- **An apostrophe glues.** Without that, the `s` of a possessive reads as a lone
  letter and `That's E-L-E-A-N-O-R` collapsed to `That'sELEANOR`, swallowing the
  word in front of the run. `O'Rourke` is the same shape from the other side.

Deliberately **not** handled:

- **A two-character separator**, e.g. `E. L. E. A. N. O. R.` The lookarounds
  that decide whether a separator sits inside a run must be fixed-width. Pinned
  as a known gap, not left to be discovered.
- **A space separator**, e.g. `E L E A N O R`. It is how people spell aloud and
  an earlier version allowed it, but a space-separated run cannot be told apart
  from prose with short words — `I a m fine` collapsed to `Iam fine`. Two tests
  document the gap. `readback` reaches the same construct from the other side,
  because rebuilding a *confirmed* value needs no guess about where a word ends.
- **Detecting a name from the collapsed run.** No recognizer reads this view for
  `SDE_55`: the pattern arm needs an explicit field label, and the ML path
  deliberately runs on the standard view only, because feeding a rewritten view
  to GLiNER re-cuts the document into different windows and a span's score
  depends on the window it was cut into (`docs/performance.md`). That change has
  been rejected three times and is still rejected.

  `That's E-L-E-A-N-O-R... Vance` is nevertheless covered now, and without a
  second model pass, because it does not need one: the model already found
  `Eleanor Vance` two clauses earlier, and `propagate.restated` claims the
  spelling of a value that is *already* a finding. Detection is unchanged; see
  "The same value, restated" below.

### Interrupted digit groups, and why not in `SEP_RUN`

`3782... 822463... 10005` is a card number a speaker paused inside. `SEP_RUN`
already tolerates `.` but caps a run at three characters, and `"... "` is four.

**Widening the separator class is what caused an earlier leak**, and it is worth
being precise about the shape of it, because it is not the failure one expects.
A greedy run crossed `". logged"`, built an over-long candidate, and failed
Luhn — and a regex that matches and then fails its validator is not free:
`finditer` resumes past it, so the inflated candidate *deleted* the valid PAN
inside it. The symptom was false **negatives**, not false positives. Recall got
worse.

A view cannot do that, and the reason is structural rather than careful: the
standard view is scanned as well, so every span found before is still found at
the same score, and `PatternRecognizer` de-duplicates the overlap by original
span. A rewritten view can only ever *add* candidates. It is the same argument
as the two-pattern edge tolerance above, and a test asserts the subset relation
over all ten corpora. `card 4111111111111111. Logged 1111 at 14:32` is pinned
directly.

The rule collapses a run to a single space — inside `SEP_RUN`, so the existing
candidate grammar crosses it unchanged — under three conditions, each of which
is a false positive that would otherwise be invited:

| condition | rejects |
|---|---|
| four or more characters | `3782...822463` — already handled by `SEP_RUN` |
| a dot in the run | `1234    5678` — column alignment, not a pause |
| three digits either side | `14:32... 5551234` a clock, `1.2.3... 456` a version |

Newlines are excluded deliberately: a line break between two numbers says they
are different numbers, which is the opposite of a pause. The `…` character needs
no rule of its own — NFKC has already expanded it to `...` in the standard view.

**Only the checksum-gated recognizers read this view**: `SDE_01`/`SDE_03` (Luhn
+ IIN + exact length) and `SDE_02` routing (ABA weighted mod-10). That is the
same condition as aggressive OCR letters and edge tolerance, and for the same
reason — a rewritten view widens the net, and only a checksum closes it tightly
enough to pay for it. SSN, phone, EIN/ITIN and the bank-account shapes keep the
standard view alone; their gates reject far less of what a wider net collects,
and nothing has yet asked for the recall.

Every rule only ever **removes or shortens a separator**; none invents a
character. That bounds the damage a wrong rewrite can do — gluing two values
together produces a candidate the validators reject, but no rewrite can
manufacture the digits or the `@` that an entity is made of.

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

**Digit-to-digit confusion is not recoverable by the checksum.** A `3` read as
an `8`, a `5` as a `6`: `5589736149465062` is a perfectly well formed card
number that simply is not the one on the page. Nothing in the text says it was
damaged.

The checksum is what lets these recognizers cast a wide net safely — and the
same checksum is what rejects a number whose digits changed. `corpus_ocr_digit`
measures where that boundary sits, and the result followed the validator
exactly:

| SDE | recall | after the shape arms | what validates it |
|---|---:|---:|---|
| SDE_03 other PAN | 0.444 | **0.852** | Luhn |
| SDE_01 Amex | 0.500 | **0.900** | Luhn |
| SDE_02 routing | 0.714 | **1.000** | ABA weighted checksum |
| SDE_82 phone | 0.933 | 0.933 | area/exchange range rules |
| SDE_11 SSN | 1.000 | 1.000 | allocation rules, no digit checksum |
| SDE_81 tax id | 1.000 | 1.000 | prefix rules, no digit checksum |

Driving that corpus to 1.000 by removing the validators would still trade a
recall gap for a precision collapse, and that is still not what happened. The
second column is what a *context-gated second arm* recovers — see "An
instrument that fails its checksum leaks whole" — with no validator weakened,
no threshold lowered, and precision rising from 0.985 to 0.988 alongside it.

The floor moved 0.65 -> 0.90 recall to lock the gain, and precision stays at
0.95, so a *rise* without a corresponding documented change still gets looked
at rather than celebrated. The residual six of ninety are unreachable for a
stated reason: digit confusion in the first two characters turns `34...` into
`84...`, and no shape arm can recognise a BIN that is no longer there.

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

### The same value, restated

An occurrence does not have to be a copy. On a call transcript the value is
masked and then *said again*, and three passes run in order over what the
detectors found:

| pass | claims | reads |
|---|---|---|
| `propagate` | `Marcus Whitfield` again, verbatim | the original text |
| `propagate.restated` | `E-L-E-A-N-O-R`, `H-I-G-H-S-M-I-T-H` | the dictation view |
| `readback` | `Capital T, r, zero, ... pound sign`; `triple zero, twelve, thirty-four` | the original text |

All three are gated the same way and it is the gate that makes them safe rather
than any threshold: **the value must already have been found in this document.**
None of them identifies anything, so none adds false-positive surface. That is
also why they are *propagation* and not three more recognizers — names, maiden
names and passwords have no validator, and the dictation view is read by
validator-gated recognizers only.

`restated` is looser than `propagate` in two ways, both paid for by that gate:
case is ignored (people spell in capitals), and one word of a value counts, not
only the whole of it (a spelled run is one word by construction). Neither
reaches plain text — a candidate is kept only where the view is not a
character-for-character copy of the original.

`readback` cannot use a view at all: `zero` and `pound sign` are characters that
appear nowhere in the source, and no rule in the dictation view may invent a
character. It aligns spoken tokens against a confirmed value over the original
text, and claims nothing unless the whole value is reconstructed, in order, with
at least one character actually *spoken* — a letter, a digit word, a number
word, a multiplier or a symbol name, never a run of digits sitting there as
digits. Without that last rule it claims `98,7201938210`, three cells of a CSV
whose digits concatenate into an account number.

A token is read as a character, as a group of digits (`twelve`, `thirty-four`,
`eight hundred`), or as a repeat of the character after it (`triple zero`,
`double dollar sign`). Two readings are *not* evidence anybody spoke: a run of
digits read as itself, and a month name read as its own letters — nobody spells
`May` out, for the same reason nobody reads `2026` as four digits. That is what
lets `May` appear inside `Pa$$w0rd_May2026!` while `May 2026` in prose still
cannot claim the credential `May2026`.

Two bounds are worth naming because they are where the refusals live. Only a
reading producing exactly **one** character may be multiplied, so `double
twelve` is not `1212` and this never becomes arithmetic; and a month name is the
only multi-letter word read as itself, enumerated at 24 entries rather than
generalized. The general form — any word read as its own letters — was measured:
it claims `Highsmith-1` from `the high smith dash one` and `Summer2026!` from
`Summer 2026, exclamation mark`, while leaving every corpus number identical.
Both are pinned as decoys.

The one relaxation of "the whole value or nothing" is that an **interior
grouping separator** — a hyphen or a space — need not be said aloud, because
nobody reads the hyphens of an SSN out. It is interior-only, so a readback still
starts and ends exactly where the value does, and `-4471902` is not claimed by a
bare `four four seven one nine zero two`. A dot, a slash and a colon are
excluded: they mean something inside an email, an IP and a MAC address rather
than formatting a group.

Measured: 740 documents pairing a real finding with a spelled-out acronym
(`F-B-I`, `N-A-S-A`, `S-C-U-B-A`, `U-N-E-S-C-O` and 33 more) produce **zero**
propagated false positives. `corpus_coverage.jsonl` now carries six dictated
readbacks with *both* the printed and the spoken span as gold — 12 tp, 0 fp,
0 fn — so a regression in this pass costs recall on a gated corpus instead of
being invisible. The other ten corpora remain byte-identical on `(tp, fp, fn)`,
because no document in them contains a spelled run. The rest of the evidence for
these passes lives in `tests/adversarial/`.

**The cost, stated rather than discovered.** A sentence that names every digit
of a confirmed value in order is claimed — `There were twelve, thirty-four,
fifty-six of them` for `123456`. Nothing in the text distinguishes it from
somebody reading the number out. This is not new with the number vocabulary: the
same sentence in single digit words was claimed before it, and the widening is
from `one, two, three...` to also `twelve, thirty-four...`. What bounds it is
unchanged — a recognizer must already have confirmed the value in this document,
`is_distinctive` demands six digits before any of it is looked for, and the whole
value must be reconstructed. Pinned in `tests/adversarial/test_readback.py`.

**What is deliberately not done.** A confirmed `Eleanor Vance` does not
propagate its words into plain text, so the bare `Vance` later on the same line
survives. Measured over purpose-built sets: 8 more bare surnames recovered, and
30 ordinary words over-redacted across 22 documents — `Mild` and `Persistent` as
health information, `scan` inside `scan the signed form`, and `Mark the file
Green` as two person names. Nothing structural separates `Brody` (5 characters)
from `Logistics` (9), and `Green`, `Miller`, `Baker`, `Cook` and `Winter` are
all surnames *and* ordinary words, so position does not help either. The cost is
pinned in `tests/unit/test_propagate.py`.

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

## Sweeping the labels

`scripts/label_sweep.py` swaps one label at a time, holds the other ten at their
shipped wording, and scores `corpus_ml`, `corpus_ml_coverage`,
`corpus_multiwindow` and `corpus_negatives` with the model on:

```bash
python scripts/label_sweep.py --all              # screen, small corpora
python scripts/label_sweep.py --sde SDE_66 --full   # confirm, + multiwindow
```

Run 2026-07-26 over all eleven labels, ~50 candidate wordings. **Three changed:**

| SDE | was | now | why |
|---|---|---|---|
| SDE_66 | `occupation` | `job title` | multiwindow false positives **42 -> 2**; negatives contribution 5 -> 0 |
| SDE_85 | `username` | `login name` | `ml_coverage` precision **0.600 -> 1.000** (6 fp -> 0); negatives 23 -> 17 |
| SDE_77 | `social media profile` | `social media handle` | `ml_coverage` F1 **0.700 -> 0.941**, precision 0.636 -> 1.000 |

Applied together (the combination is worth more than the parts, because these
labels were competing for the same spans):

| | before | after |
|---|---:|---:|
| ML regression lock, F1 | 1.000 | 1.000 |
| `ml_coverage` F1 | 0.840 | **0.858** |
| multiwindow F1 | 0.880 | **0.980** |
| multiwindow precision | 0.848 | **0.986** |
| multiwindow SDE_55 recall | 0.900 | **0.993** |
| multiwindow SDE_66 false positives | 42 | **0** |
| negatives corpus, ML findings | 23 | **8** |

The multiwindow SDE_55 row is the one that matters operationally: 14 person
names that survived redaction in long documents no longer do. `"occupation"`
was claiming spans that `"name"` would otherwise have won, so fixing an
apparently unrelated label recovered person names.

### What was rejected, and why it looked good first

The rejections are the more useful half of the sweep:

- **`profession` for SDE_66** scored *better* than `job title` on `ml_coverage`
  (F1 0.857 vs 0.818) and produced **73** false positives on multiwindow
  against 2. Screening on one corpus would have shipped it.
- **`account username` for SDE_85** likewise: best `ml_coverage` F1 of any
  candidate (0.947) and the worst multiwindow result (overall F1 0.805, 28
  false positives). The two best-looking candidates in the whole sweep were
  both traps.
- **`biometric` for SDE_13** fixes the one missing true positive (recall 0.889
  -> 1.000) but takes the negatives corpus from 23 findings to 33 and drops its
  weakest true positive to 0.332, against a 0.30 threshold — margin spent for a
  single span.
- **`emergency contact name` for SDE_46** is the only wording that scores this
  SDE at all (recall 0.000 -> 0.222); it costs 15 extra multiwindow false
  positives. SDE_46's values are *already redacted* as SDE_55 — this is label
  confusion, not a leak (see `tests/benchmarks/test_ml_coverage.py`), so the
  trade buys audit-tier accuracy for two spans at real precision cost. Left
  alone deliberately.
- **Deleting SDE_83's label** was measured, because it earns nothing: its nine
  true positives all come from its pattern recognizer and its label invents 12
  findings on the negatives corpus. Removing it made overall precision **worse**
  on both ML corpora (multiwindow F1 0.880 -> 0.834). The freed probability mass
  went to the remaining labels, which over-fired. Same for SDE_64.

That last result is the mirror of the synonym finding, and worth stating plainly:
**adding a label subtracts from the others, and removing one adds to them.** The
label set is a zero-sum allocation, so neither growing nor shrinking it is
automatically safe — only measurement settles it.

### Safety margin

The sweep reports the weakest true positive per wording, because a label can
hold its F1 while sliding toward the threshold. One shipped label is close:
**SDE_25 `health information` has a true positive at 0.329 against a 0.30
threshold.** `diagnosis` (0.675) and `medical condition` (0.611) both roughly
double that margin, but each costs multiwindow precision and negatives-corpus
findings, so neither was adopted. It is a known thin spot rather than a fixed
one; re-check it whenever the model is requantized.
### Partial name spans, and why they are not extended

A partial span is a real hazard rather than a cosmetic one. Identity propagation
searches the document for every finding's *text*, so a finding of `Sarah` where
the page says `Sarah Jenkins` does not mislabel one span — it redacts every
`Sarah` in the document. `Sarah Jenkins` recurring is evidence about a person;
`Sarah` recurring is a common first name.

The obvious repair is to extend a partial into the capitalised word that follows
it, before propagation runs. It is **not** done, for two measured reasons.

**The premise no longer holds.** Partial spans were a property of the
`"person name"` label, which returned `'Eleanor'` for `Eleanor Vance` and
`'(Sarah'` for `(Sarah Jenkins)`. Under `"name"`, across `corpus_ml`,
`corpus_ml_coverage` and `corpus_multiwindow`:

| | ML SDE_55 spans | partial | exact | rule would fire |
|---|---:|---:|---:|---:|
| `"name"` (shipped) | 137 | **0** | 124 | **0** |
| `"person name"` (reverted, counterfactual) | 154 | 1 | 143 | 1 |

Reverting the label reproduces partials — one, `'Elena'` for `Elena Duarte`,
which the rule does complete. One case is not an evidence base, and the shipped
label has none at all.

**Where the construction actually occurs, the rule is wrong every time.** A
complete name followed by a capitalised word does not appear anywhere in the
three corpora, so they score the rule 0/0 and make it look free. On sixteen
call-centre sentences that *do* contain it, the model returned the complete name
sixteen times out of sixteen, and the rule would have absorbed `Monday`,
`American`, `Tuesday`, `Fraud`, `Compliance`, `Level`, `Regarding`, `January`,
`Branch`, `Springfield`, `Visa`, `Tier`, `Wednesday`, `Legal`, `Boston` and
`Phoenix` — a day, a city, a department and a card network, none of them part of
anybody's name. **1 help against 16 harms**, and the help is unreachable under
the shipped label.

The deeper objection is that the rule overrides the model with a regex. GLiNER's
decoder scores *every* (start, width) span up to `max_width` and greedily takes
the highest-scoring non-overlapping ones, so a returned `Sarah` means
`Sarah Jenkins` was already scored and ranked lower. A character rule that
reverses that comparison is not adding information.

The one defensible route, if partials ever return, is to re-score the extended
span rather than assert it — `GlinerOnnxModel._score_span` already does exactly
that for near-misses, and `docs/performance.md` records that a single narrow
re-score inflates every score and needs two window widths to be trusted. That is
`rescore`-shaped work, off by default, not a span rewrite.

`tests/integration/test_name_span_completeness.py` pins all of it, so a future
attempt fails against the sixteen sentences instead of measuring 0/0 against
corpora that cannot see the cost.
