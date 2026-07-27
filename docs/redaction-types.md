# Redaction types

Eight ways to render a finding. Choosing between them is a question about what
you need to survive redaction, because every one of them destroys something.

| mode | reversible | equal inputs give equal output | output is readable as data | needs a secret | needs an extra |
|---|---|---|---|---|---|
| `placeholder` | no | yes | no | no | no |
| `fixed` | no | yes | no | no | no |
| `fill` | no | yes | no | no | no |
| `partial` | no | yes | partially | no | no |
| `hash` | no | yes | no | salt | no |
| `encrypt` | **yes** | yes | no | key | `crypto` |
| `surrogate` | no | yes | **yes** | key | no |
| `callable` | up to you | up to you | up to you | up to you | up to you |

Every mode is a pure function of the `Finding`, which is why repeated
occurrences of one value render identically for free — propagation emits each
repeat as its own `Finding` carrying the same `matched_text`, and nothing
correlates them.

---

## What each mode gives up

### `placeholder` — gives up the value and the length

`SSN 123-45-6789` becomes `SSN <SSN>`. The default. Nothing survives except the
fact that an SSN was there, which is usually the point.

### `fixed` — gives up the value, the length, and the element type

`SSN ****`. A single literal for everything, so a reader cannot tell an SSN
from an email. Text gets shorter, which shifts every column after it.

### `fill` — gives up the value, keeps the width

`SSN ***********`. Format-preserving, not privacy-maximising: an 11-character
fill is recognisably an SSN and a 16-character fill a card number. `fill_max`
caps it so a pathological span cannot emit megabytes.

### `partial` — keeps part of the secret, on purpose

`SSN ***-**-6789`. The only mode that deliberately retains value, so it is the
only one that cannot promise the output does not contain the secret. What it
promises instead is a **bound**: the retention window must leave something to
mask, and if it does not, the render refuses.

```python
MaskPolicy(mode=MaskMode.PARTIAL, keep_last=4, keep_first=0, keep_separators=True)
```

`keep_separators=True` counts positions over alphanumerics only and passes
punctuation through, so `123-45-6789` → `***-**-6789` and a column does not
shift. With it off, positions are counted over every character and everything
not kept is filled: `*******6789`.

**`keep_last=4` is not a whole-document policy.** Measured over all twelve
corpora, it refuses 60 of 2340 pattern-path findings — every one three to five
characters long:

| SDE | element | refused |
|---|---|---|
| SDE_36 | card security code | 23 |
| SDE_35 | card expiration date | 12 |
| SDE_01 | Amex account number (partial forms) | 9 |
| SDE_11 | SSN (partial forms) | 6 |
| SDE_03 | payment card number (partial forms) | 6 |
| SDE_09 | PIN / passcode | 4 |

Last-4 is the PCI convention for a *full* card number and is the entirety of a
four-digit security code. The recipe that works:

```python
MaskPolicy(
    mode=MaskMode.PARTIAL,
    per_sde={s: MaskPolicy(mode=MaskMode.FILL)
             for s in ("SDE_01", "SDE_03", "SDE_09", "SDE_11", "SDE_35", "SDE_36")},
)
```

The refusal is deliberate: rendering a four-character mask of a four-character
PIN is a leak with a green run, and silently widening the mask instead would
hide a misconfiguration that the operator needs to know about.

### `hash` — gives up reversibility, keeps joinability

`SSN sha256:9f2a…c41b`. The same scheme the findings report uses
(`crypto.digest`), so a report digest and a mask digest of the same value are
the same string and can be joined.

- **The salt is required and never generated.** A random salt makes output
  non-reproducible and changes the config fingerprint in every process. Pass
  `salt_env="AMEX_PII_SALT"` (preferred) or `salt=b"..."`.
- **A digest is only as strong as its salt is secret.** An SSN has 10^9
  possible values and a card number fewer once the IIN is known; anyone with
  the salt can enumerate. A three-digit security code is trivially recoverable.
  Treat the salt as the secret it is.
- **`hash_length` costs collision resistance.** At *n* hex characters the
  digest carries 4*n* bits and collides around 2^(2n) distinct values. Eight
  characters is 32 bits and collides at roughly 77 000 values; four characters
  collides inside 1000. Pinned in
  `test_truncating_the_digest_costs_collision_resistance`.

### `encrypt` — gives up nothing, which is the point and the cost

`SSN enc:kR9dMvQx7TnAa2Lp`. Deterministic AES-SIV (RFC 5297), base64url, no
padding. Reversible with `crypto.decrypt(key, token)`.

- **The secret has not gone away; it has moved into the key.** A redacted
  extract plus the key is the original.
- **Deterministic on purpose**, so equal inputs give equal tokens and a
  downstream join survives. That also means the token is a stable pseudonym:
  frequency analysis over a corpus survives redaction.
- **The token length reveals the plaintext's byte length exactly.** AES-SIV
  adds a fixed 16-byte tag and nothing pads it. Immaterial for a fixed-width
  element, a real leak for a name or an address.
- Authenticated: a token altered by one character refuses to decrypt rather
  than decoding to something plausible.
- Wrong key raises rather than returning garbage.

Any key length is accepted; it is derived to a 64-byte SIV key with a
personalised BLAKE2b, so the same secret used as a report salt does not become
the cipher key.

### `surrogate` — gives up distinctness, keeps readability

`SSN 666-14-2837`, `PERSON_NAME Alicia Moreno`. A deterministic pick from a
per-SDE pool: `HMAC(key, sde_id || value) mod len(pool)`. The same value always
gets the same fake, so a case note still reads as a narrative and a reviewer can
tell two mentions apart from two people.

- **Fakes are deliberately invalid.** SSNs use area 666 (`ssn_valid` false),
  cards carry real IINs with a wrong check digit (`luhn` false), tax ids use EIN
  campus prefix 07 (`ein_valid` false), expiries use month 13
  (`expiry_plausible` false), emails use `example.com` (RFC 2606), IPv4 comes
  from the RFC 5737 documentation ranges, phones from the NANP `555-0100`–
  `555-0199` fictional block. Every one of those is asserted against the
  library's own validator in `tests/unit/test_redaction_types.py`.
- **The pool is small, and that is a disclosure.** 200 distinct names map onto
  16 fakes. A surrogate does not promise two different fakes came from two
  different people — only that the same fake came from the same input. Use
  `hash` or `encrypt` when distinctness matters.
- **Six SDEs have no pool on purpose** and fall back to the placeholder:
  `SDE_04` (security Q&A), `SDE_09` (password/PIN), `SDE_12` (track data),
  `SDE_13` (biometric), `SDE_25` (health information), `SDE_36` (card security
  code). A plausible fake password is something a reader might try and a
  plausible fake diagnosis is something a reader might believe.
  `surrogates.NO_POOL` records the decision, and a test fails if a new
  detectable SDE gets neither a pool nor an entry there.
- **`SDE_36` is the case that shows where the design runs out.** A CVV has no
  checksum and no allocation rule, so there is no way to make a fake one
  invalid — every three-digit string is somebody's live code, and a pool of
  them is a pool of working credentials. "Deliberately invalid" is what makes a
  surrogate safe; where an element cannot have that property, it gets a label.
- **Re-redacting a surrogate refuses.** Feeding this module's own output back in
  maps a value to itself for 31 of 181 pool entries (17%), and the guard cannot
  tell "this was already a fake" from "the pool collided with a real value", so
  it refuses. The error message names the cause.

---

## The wrinkle: some surrogates are re-detected

A file redacted twice comes back with *some* of its surrogates flagged, and
which ones is not arbitrary. Measured per pool, on the pattern path, with the
context word each recognizer needs
(`test_which_surrogate_pools_survive_a_second_redaction_pass`):

**Re-detected — every entry, every time:**

| pool | caught by | why |
|---|---|---|
| SDE_11 SSN | `SsnShapeRecognizer` | `ssn_shape` accepts area 666; only 9xx is excluded, as the ITIN range |
| SDE_01, SDE_03 cards | the PAN shape arms | real IIN and the right length; Luhn is the checksum half, and only that half rejects |
| SDE_82 phone | `NanpPhoneRecognizer` | `555-01XX` is a valid NANP exchange; the reserved block is not excluded |
| SDE_45 email | the email recognizer | `example.com` is a well-formed domain |
| SDE_57 IPv4 | the IP recognizer | documentation ranges are valid addresses |
| SDE_80 street address | the address recognizer | a fictional street is still a well-formed address |

**Invisible to both arms — no entry, ever:**

| pool | why |
|---|---|
| SDE_81 tax id | EIN campus prefix `07` is what `ein_valid` checks; there is no separate shape arm to catch it |
| SDE_35 card expiry | month 13 fails `expiry_plausible`, which is the whole validator |
| SDE_08 passport, SDE_05 driver's licence | a `ZZ` series is not issued, and the shape arm's value guard is the series |

The split is the design showing through. Where a fake is invalid only in its
*checksum*, the context-gated shape arm catches it — that arm exists precisely
so an instrument failing its own checksum still gets redacted; see
`docs/recognizers.md`, "An instrument that fails its checksum leaks whole".
Where a fake is invalid in the *value guard the shape arm itself uses*, both
arms reject it and it passes through as ordinary text.

SDE_55 person names are absent from both tables because SDE_55 has no pattern
detector at all. That is not evidence a fake name survives a second pass; only
the model arm could answer it, and it is not asked here.

Not fixed, and deliberately not: excluding these values from detection would
mean the recognizers stop catching a *real* SSN that happens to be mistyped
into area 666, and would put a hard-coded list of the library's own fake values
into the detection path. Two consequences to plan for:

1. **Do not re-redact an already-redacted file** expecting zero findings. The
   count is not a health check on a second pass — and because the split above
   is uneven, it is not even a *consistent* over-count.
2. **A surrogate is not a marker.** If you need "this cell was redacted" to be
   machine-detectable, use `hash` or `encrypt` — their prefixes say so
   unambiguously — or keep the findings report.

---

## Where the secret lives

| mode | after redaction, the original is recoverable from |
|---|---|
| `placeholder`, `fixed`, `fill` | nothing |
| `partial` | the retained characters plus whatever narrows the rest |
| `hash` | the salt, by enumeration, for any low-cardinality element |
| `encrypt` | the key, exactly |
| `surrogate` | the key plus the pool, by enumeration — the pool is public |

Two rules follow, and both are enforced rather than advised:

- **Secret material never reaches `repr`.** `RedactorConfig` is interpolated
  into error messages and printed in tracebacks, so `MaskPolicy.__repr__` is
  overridden to print `salt=<set>` / `key=<set>`. Asserted on a formatted
  traceback, not on the object. Environment-variable *names* stay visible: they
  are not secrets and they are the first thing to check when a spawned worker
  cannot find one.
- **Prefer the environment form.** `salt_env` / `key_env` hold a variable name,
  resolved in the process that renders, so the secret never enters the pickled
  `RedactorConfig` that reaches a spawned pool worker.
  `test_a_policy_carrying_raw_secret_bytes_pickles_them` demonstrates that raw
  bytes really do travel in that payload. Setting both forms is refused rather
  than resolved by precedence: with both set one is dead and nothing in the
  output says which.

The salt and key *do* still reach the config fingerprint
(`cache.config_fingerprint` walks dataclass fields, not `repr`), so two salts
are two cache entries and a cached finding cannot survive a key change.

---

## The echo guard, and where it does not apply

`tests/unit/test_masking.py` opens by asking whether a policy can be configured,
by accident or on purpose, so that the "redacted" output still contains the
secret. Until these modes landed the guard covered `callable` alone. It now
covers every mode — with two deliberate exceptions, and the reason is measured.

**Full containment** (`matched_text in output` is refused) applies to
`placeholder`, `fixed`, `fill`, `partial`, `surrogate` and `callable`. Every one
of those can carry caller-supplied text: a template, a literal, a pool entry, a
return value.

**`hash` and `encrypt` are guarded structurally instead** — the output must
carry its prefix and its body must be drawn only from hex or base64url. The
reason containment was rejected there:

- Over 50 salts × 2340 corpus findings (117 000 renders), a finding appears
  inside its own SHA-256 **11 times**, 0.0094%. Inside its own ciphertext,
  never.
- Eleven in fifty salts means roughly **one salt in five would abort a
  full-corpus run**. The offender is `615`, a three-digit security code, sitting
  somewhere in 64 characters of hex.
- Nothing is disclosed by that. No reader can say which three of sixty-four hex
  characters were the CVV, and a three-digit value is brute-forceable from any
  digest whose salt is known regardless.
- Synthetically the coincidence rate is 100% at one digit, 26% at two, 1.4% at
  three, 0.12% at four and 0% from six characters up.

A structural guard cannot false-positive and still fails loudly if the transform
ever stops transforming. The measurement is a regression lock in
`tests/adversarial/test_mask_echo.py`.

### What the guard costs

It now runs on the default path, so its cost is everyone's cost. Over the 2340
corpus findings, per render:

| mode | before | after |
|---|---|---|
| `placeholder` | 0.19 µs | 0.26 µs |
| `fill` | 0.21 µs | 0.29 µs |

0.07 µs against a 38.9 µs scan — 0.2% of one scan. The other modes, for
reference: `partial` 1.37 µs, `hash` 1.36 µs (1.57 µs resolving the salt from
the environment on every render), `surrogate` 1.94 µs, `encrypt` 3.13 µs.

The shape matters more than the average, and it is pinned rather than budgeted:
`test_the_guard_cannot_be_made_quadratic` asserts the render scales linearly in
the span width, and `matched_text in out` short-circuits on length, so a
megabyte span rendered as `<SSN>` scans nothing.

---

## Clipped spans

`driver.split()` rewrites `matched_text` when a finding is clipped at a unit
boundary (`driver.py:283-290`) — the claim is kept rather than dropped, because
over-redacting one cell is recoverable where a leak is not. The consequence for
these modes is that a clipped occurrence is a **different string** and therefore
hashes, encrypts and surrogates differently from the whole value.

So a hashed or encrypted column cannot be joined against a hashed or encrypted
*cell* of the same value if one of them was clipped. Demonstrated in
`test_a_span_clipped_at_a_unit_boundary_hashes_differently`.

---

## Dataframes

Every rendered mask is a `str`, including a surrogate that looks numeric. A
surrogate written into an `int64` column still triggers the `retype` write-back
in `adapters/dataframe.py`, exactly as a `<SSN>` placeholder does, and
`frame_typed_writeback="refuse"` still refuses. Nothing about these modes
changes that path.

---

## The dependency

`encrypt` is the only mode that needs anything beyond the three core
dependencies:

```
pip install 'amex-pii-redactor[crypto]'
```

`cryptography>=42` — 42 is the floor because `AESSIV` landed there. It is
imported inside `crypto._cipher()` and nowhere else, so `import
amex_pii_redactor` still costs `onnxruntime`, `tokenizers` and `numpy`, and
`partial`, `hash` and `surrogate` all work on a bare install. Asking for
`mask="encrypt"` without it raises `MissingExtraError` naming that exact
command. Enforced by `tests/unit/test_runtime_dependencies.py`, which blocks
`cryptography` at the import system so the promise is tested on machines that
have it.
