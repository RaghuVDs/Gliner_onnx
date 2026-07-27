# File formats

**`redact_any(source)` is the recommended way in.** It takes a filesystem path,
raw `bytes`, a file-like object, a pandas `DataFrame` or plain text, works out
which one it was handed, and routes it to the machinery below. Every input
comes back as the same `FileRedactionResult` carrying the same
`FindingsReport`.

```python
from amex_pii_redactor import Redactor, redact_any

print(redact_any("customers.csv").report.summary())
print(redact_any("call John, SSN 123-45-6789", mask="fill").redacted_text)

with Redactor(RedactorConfig(cores=8)) as r:     # your own, reused
    print(redact_any(frame, redactor=r).redacted_frame)
    print(redact_any(r, frame).redacted_frame)   # the pre-0.3 order, still fine
```

The specific entry points are still there and are what `redact_any` calls:
`Redactor.redact_file(path, output_path=..., format=None, options=...)` for a
file, `Redactor.redact_dataframe(frame)` for a frame, `Redactor.redact()` for
text. One traversal produces the redacted output *and* the report, so the two
cannot disagree.

### The signature

```
redact_any(source, *, redactor=None, kind="auto", filename=None,
           output_path=None, options=DEFAULT_OPTIONS, media_type=None,
           mask=None, **mask_parameters)
```

`redact_any(redactor, source)` is accepted too. The two spellings are told
apart by **type** — a `Redactor` is not one of the five things this function
redacts, and none of those five is a `Redactor` — so a duplicate raises
`TypeError` naming both rather than one argument quietly winning.

**`redactor` is optional.** Omitted, `route.default_redactor()` returns a
process-wide cached `Redactor` on default config, built once under a lock and
rebuilt after a `fork` (an ONNX session inherited across `fork` is the deadlock
`parallel.py` spawns to avoid). It is never closed on its own: nothing here can
know when the caller has finished with a session and a thread pool, so
`route.close_default_redactor()` is the release, and a process that never calls
it releases at exit like any other module-level object. Pass your own
`Redactor` to control cores, to reuse a loaded model, or to run two configs at
once.

### Choosing how findings are rendered

`mask` picks the style **for this call** and beats the redactor's
`config.mask`. It accepts a mode name, a `"module:qualname"` callable, or a
whole `MaskPolicy`; mode-specific keywords are folded into the policy.

```python
redact_any(source, mask="fill", fill_char="#", fill_max=32)
redact_any(source, mask="fixed", literal="[gone]")
redact_any(source, mask="placeholder", per_sde={"SDE_11": "fill"})
redact_any(source, mask="mypkg.masks:render")
redact_any(source, mask=MaskPolicy(...))
r.redact(text, mask="fill")                     # the same seam, text API
redact_any(source, options=RedactOptions(mask=policy))   # the seam itself
```

Omitting `mask` renders through `config.mask_policy` exactly as before, on
every input type and both code paths — that is asserted per corpus in
`tests/integration/test_mask_default_differential.py` and is the whole reason
the parameter could be added safely.

Two refusals, and both exist for the same failure. A mask parameter that is
accepted and then ignored produces a run that completes, reports success, and
renders the document the way somebody else chose:

* **a keyword that is not a `MaskPolicy` field** — `fillchar=`, `keeplast=` —
  is a `ConfigError` naming it. The accepted set is read off the dataclass, so
  a field added with a new mode is accepted without an edit here;
* **a keyword the chosen mode does not read** — `mask="fill", literal="X"` —
  is a `ConfigError` naming both the parameter and what the mode does read.

The second check is a declaration (`route.MODE_PARAMETERS`) and therefore an
open world: a mode this table does not list takes its keywords unchecked
rather than being refused, because refusing would make a newly added mode
unusable from the front door until someone edited `route.py`, and the keyword
reaches the policy either way. The first check is derived and applies to every
mode there will ever be. A mode itself is resolved with `MaskMode(value)` and
never named in `route.py`'s control flow.

`per_sde` accepts mode names as well as policies (`{"SDE_11": "fill"}`) and its
SDE ids are checked against the registry — an override on an id no finding can
carry never fires and nothing else would say so.

`redact_batch` has **no** per-call mask: pooled workers render with the config
policy they were initialized with. Put the policy in `RedactorConfig(mask=...)`
for a batch run.

## Dispatch table

| format | extensions | fidelity | streaming | extra |
|---|---|---|---|---|
| `text` | `.txt` `.text` `.log` `.md` | byte-exact | no | — |
| `fixedwidth` | — (sniffed from `.txt`, or `format=`) | semantic | no | — |
| `csv` | `.csv` | semantic | yes | — |
| `tsv` | `.tsv` `.tab` | semantic | yes | — |
| `json` | `.json` | semantic | no | — |
| `jsonl` | `.jsonl` `.ndjson` | semantic (unchanged lines byte-exact) | yes | — |
| `xml` | `.xml` | semantic | no | — |
| `html` | `.html` `.htm` `.xhtml` | byte-exact | no | — |
| `yaml` | `.yaml` `.yml` | semantic | yes (per document) | `yaml` |
| `xlsx` | `.xlsx` `.xlsm` | semantic | no | `xlsx` |
| `xls` | `.xls` | read-only (convert out) | no | `xls` |
| `parquet` | `.parquet` | semantic | yes (by row group) | `arrow` |
| `orc` | `.orc` | semantic | yes (by stripe) | `arrow` |
| `avro` | `.avro` | semantic | yes (by block) | `avro` |
| `dataframe` | — (never on disk) | semantic | n/a — already resident | `dataframe` |

Every format in the table is implemented. The registry keeps entries for formats
whose extra is not installed so that handing over a `.parquet` says *"install the
arrow extra"* rather than *"unknown format"*.

`dataframe` has no extensions, no magic bytes and no media type, so file
dispatch can never reach it. It is in the registry so that `format="dataframe"`
resolves, so `describe()` lists it beside the formats that *are* files, and so
a missing pandas says *"install the dataframe extra"* in the same voice every
other format uses.

### Binary formats

`xlsx` and the other container formats are **binary**: the spec says so, and
three things follow from that flag.

- The output goes to a **bytes sink**, with the same temp-file-then-`os.replace`
  guarantee. Half a zip is not a spreadsheet missing some rows; it is a file no
  reader will open.
- **No encoding is probed.** A workbook has no document encoding to detect — the
  text inside it is decoded by the format's own reader, to its own rules — so
  probing one answers "undecodable" to a question nobody asked. The result
  reports `encoding="binary"` rather than a plausible-looking `"utf-8"`.
- **No newline policy is applied.** Translating line endings across a zip would
  rewrite `0x0d` bytes inside compressed data.

The redacted document comes back as `result.redacted_bytes`;
`result.redacted_text` is `None`. They are separate attributes so that a caller
reaching for the text of a binary format gets nothing rather than a decoded
approximation that looks like it worked.

**Compressed containers get an expansion cap** before their reader is allowed
near them (`limits.max_archive_expansion`, default 200). It is read from the
archive *directory*, so a 42 KB zip that declares 4.5 PB is refused without a
byte being decompressed. The cap is much looser than the entity-expansion cap of
10 because it guards a different thing: OOXML is XML in a zip and deflates
20-50x as a matter of course, while a bomb is three orders of magnitude past
this. The absolute `max_bytes` bound applies to the expanded total as well,
because a modest ratio is still a bomb if the file is large enough.

A declared format can therefore fail in **two** ways, and they are different
errors on purpose:

- `MissingExtraError` — the adapter exists, its dependency does not. The
  message carries the exact `pip install` that fixes it.
- `AdapterUnavailableError` — the registry declares the format and this build
  ships no adapter for it. No install helps; the message says so.

Both are `FormatError`. The second one exists because the first one does not
cover every case: `yaml` declares the `yaml` extra, PyYAML is commonly already
installed, so the extras gate passed and dispatch imported an adapter module
that had never been written — the operator got
`ModuleNotFoundError: amex_pii_redactor.adapters.yaml`, a private path with no
suggested action. `AdapterSpec.load()` closes that for every present and future
spec, and a test walks the whole registry asserting each entry either loads a
class or raises one of the two.

**Fidelity is a promise, and each adapter's tests check the one it makes.**

- **byte-exact** — every character the engine did not claim is written back
  unchanged, line endings included, unless a newline policy says otherwise.
- **semantic** — the same records, fields and values come back, but quoting,
  whitespace and key order belong to the writer.

### Source types, and how `redact_any` tells them apart

Format dispatch answers *"what is inside this?"*. Before that there is a
smaller question — *"what did the caller hand me?"* — and it has exactly one
hard case.

| given | routed as | ambiguous? |
|---|---|---|
| `Path` | file | no |
| `bytes` / `bytearray` / `memoryview` | in-memory document | no |
| an object with `.read()` | stream, materialized | no |
| an object with `columns`/`shape`/`index` | dataframe | no |
| `str` | **file or text** | **yes** |

`redact_any("customer_data.csv")` and `redact_any("Call Sarah on
555-0100")` are the same type, and the two wrong answers are not the same
size. A filename read as text scans twenty-one characters, reports zero
findings and returns cleanly — while the file it names ships unredacted, and
nothing downstream can tell that apart from a file that was genuinely clean.
Text read as a filename raises. So the rule is asymmetric:

1. **`kind=` wins outright** — `kind="text"` and `kind="path"` settle it in
   either direction.
2. **A string naming an existing file is that file.** Checked *first*, before
   any judgement about the string's shape. Asking about shape first reads as
   the same rule and is not: it routes `"cvv"` as text with a file called
   `cvv` sitting in the working directory. When a prose-shaped string does
   name a real file it is still read as the file — that is the reading that
   cannot leak — and an `AmbiguousInputWarning` says so.
3. **A string shaped like a filename that names nothing is refused**
   (`AmbiguousInputError`). `"report.csv"` almost certainly meant a file, and
   the reason it is missing is almost certainly a bug in the caller's path
   handling — which redacting the string would hide behind a clean report.
4. **Everything else is text.**

"Shaped like a filename" is deliberately narrow, because rule 3 is a refusal
and a refusal that fires on prose is a broken front door: a single line, no
surrounding whitespace, under 1024 characters, and *either* an extension some
adapter claims *or* a directory separator with no whitespace anywhere. So
`"the ratio was 1.5"` is text (`.5` is not a format), and `"See
/var/data/x.csv for details"` is text (whitespace, and its last component is
`details`).

**Empty inputs are refused at this door**, not reported at the end: a
zero-byte file, an empty frame, empty bytes and a stream already at EOF each
produce a *flawless* zero-finding run, which is what a clean document also
produces. `RedactOptions(allow_empty_input=True)` accepts them. `redact_file`
keeps its older, laxer behaviour on a zero-byte file — the stricter bar
belongs to the door that had to guess, and changing the other one would move
an existing behaviour for no gain.

A **directory** is refused too. Which files, how deep, and what to do about
symlinks are policies, and a guessed traversal silently skips files nobody
would notice were skipped.

A **stream is materialized**. A file-like object need not be seekable, need
not be a file and cannot size itself in advance, so none of the streaming
adapters' bounded reads are available over one. A caller who needs the
streaming guarantee has a path, and `redact_file` is where the guarantee
lives. `stream.name` supplies the extension hint when there is one, and it is
checked against the content exactly as a real file's is.

**A bare `str` is prose, and is not content-sniffed.** With no `filename` and
no explicit `format=`, the `text` adapter is forced. The sniff fires on a
leading `{` or `[`, and the strings that start that way are at least as often
a log line as they are JSON:

```
[2024-01-01 10:00:00] INFO ssn 123-45-6789
```

which sniffs as JSON, fails to parse, and raises `MalformedDocumentError` on
input that was never malformed. `bytes` keep the sniff, because bytes came
from a file or a socket and their format really is unknown; a `str` came from
a variable. A caller who does have a JSON string says so in one keyword —
`filename="x.json"` or `format="json"` — and gets the key paths as field
context, which is worth having and worth asking for.

### Order of dispatch

Explicit `format=` -> extension -> magic bytes -> textual sniff -> entry points.

**If the extension and the magic bytes disagree, that is an error.** An `.xlsx`
renamed to `.csv` parses perfectly well as CSV: every zip byte becomes a "row",
no row looks like PII, the run finishes green with zero findings, and an
unredacted spreadsheet ships. Nothing downstream can detect that, so
`FormatMismatchError` is raised and `trust_extension=True` is the only way past
it.

For the same reason a **non-empty file that produces zero findings warns**
(`ZeroFindingsWarning`). Usually it means the file was clean. Occasionally it
means the parse produced nothing, and nothing else in the run would say so.

CSV is never sniffed from content: "has commas" is true of most prose, and
guessing CSV silently changes which parts of a document get scanned.

Third-party adapters register an `AdapterSpec` under the
`amex_pii_redactor.adapters` entry-point group.

## Encoding

Order: explicit `encoding=` -> byte-order mark -> strict UTF-8 ->
`charset-normalizer` (the `charset` extra) -> **fail**.

What is deliberately absent is a fallback to latin-1 or to `errors="replace"`.
Both always "succeed" — latin-1 maps all 256 bytes and `replace` swallows the
rest — and both produce mojibake. Mojibake breaks every regex, so the run
completes, reports nothing, and leaves the file unredacted. There is no signal
anywhere that this happened. A `DecodeError` naming the file and the encodings
tried is the only outcome that cannot be mistaken for a clean run.

`encoding=` is the caller's decision and wins outright, `errors=` included: a
caller who asks for `errors="replace"` has accepted the consequence.

A byte-order mark is treated as a declaration rather than a hint. If a file
starts with a UTF-32 BOM and its body is not UTF-32, it is damaged, and no
other guess is credible.

Detection reads only the first 64 KB. That choice is provisional by
construction: a bad byte at row 900,000 still raises. Output is written to a
temporary file and `os.replace`d into position, so a failure that late discards
the whole partial output rather than leaving a half-redacted file behind.

## Line endings

Input needs no special handling: `\r` is not one of the separators any
recognizer tolerates between digit groups, so a line ending can never be
absorbed into a match.

Output is a policy — `preserve` (default), `lf`, `crlf`, `cr` — applied as
bytes are written, so a streaming adapter never materializes its output.
`preserve` is the only policy compatible with a byte-exact fidelity claim.

## How a file becomes engine input

An adapter yields batches of `TextUnit`s and receives their outcomes back
before reading more input, so a 1M-row file never has more than one batch
resident. Each batch is concatenated into **one** string and scanned in a
single `analyze` call.

That is not only about speed. Measured on 20,000 cells with a
`routing_number` column (`scripts/bench_pack.py 4000 5`):

```
per-cell redact()   0.594 s   (29.7 us/cell)   findings:    0
packed batch        0.201 s   (10.0 us/cell)   findings: 4000
```

Per-cell scanning does not just cost 3x more, it finds **nothing**: a lone cell
has no column header anywhere near it, so every context-required recognizer
stays silent. Packing is what lets `AmbientContext` attach the header to all
4,000 values at once — see "Ambient context" in `docs/recognizers.md`.

Three rules keep the concatenation from changing an answer:

- A finding the engine reports across a unit boundary is **clipped to each
  unit, never dropped** — the same rule overlap resolution follows. Trimming
  can only over-redact; dropping can only leak.
- Records are separated by a run longer than the widest **forward** context
  window, so a row is never labelled by the row below it.
- Backward context may reach into the preceding record — exactly as it would if
  the same bytes were scanned as plain text — so each batch is prefixed with 64
  characters of the previous one. `batch_chars` is therefore a pure memory
  knob, and a test asserts byte-identical output across batch sizes.

## The findings report

`result.report` records, per unit: its address (`row 42, column ssn`), the SDEs
found, spans, scores and sources; plus per-SDE and per-column totals and the
`CoreBudget.describe()` header.

**Matched values are salted SHA-256 digests by default, not plaintext.** A
report listing every SSN in the input is a higher-severity asset than the file
that was just redacted: it is small, quotable, and nothing about it looks
sensitive. The digest still supports counting distinct values, correlating one
value across columns, and comparing two runs.

The salt is generated fresh per report and is **not** recorded. An SSN has only
10^9 possible values, so a published salt makes the digest a formality. Pass
`ReportOptions(salt=...)` only when digests must be comparable across runs, and
treat that salt as a secret.

Plaintext requires `ReportOptions(include_plaintext_values=True)` — the
parameter is named for what it does so nobody enables it by accident — and the
report then sets `contains_plaintext` so a consumer can gate on it.

Per-unit records are capped (`max_units`, default 100,000) so that a 1M-row
file with a finding in every row cannot turn a bounded-memory run into an
unbounded one. Totals stay complete when records are truncated.

## Per-format notes

### `text`

The whole document is one unit. Unlike a CSV cell, a sentence gets its meaning
from the sentences around it, and splitting prose into chunks would cut context
and ML windows at arbitrary points. Prose is also the one format where every
finding has a real document offset, so `result.findings` carries them and
`document_findings` is true.

### `fixedwidth`

A fixed-width table wears `.txt` like any other text file, so no extension and
no magic byte can find it. Dispatch sniffs the head of a `text` document and
hands over only when the alignment is unambiguous; `format="fixedwidth"` is how
a caller says *"I know, do it anyway"*, and `format="text"` forces prose.

**The sniff is the feature, and refusing is half of it.** A fixed-width table
and a block of aligned prose are the same bytes. Guessing wrong does not merely
fail to help: it attributes one column's name to another column's values, which
is how a `qty` column gets redacted as a routing number and a routing number
under `qty` gets left alone. Re-cutting a document also changes which borderline
entities the model finds, in both directions — see "Why this keeps happening" in
`docs/performance.md`. So every one of these must hold, or the document stays
prose:

1. At least four non-empty lines. Two aligned sentences are a coincidence.
2. No blank line inside the body. Prose has paragraphs; a table does not.
3. A gutter of **two or more** columns that is a space in *every* data line.
   Not "most": a boundary that holds for 95% of rows splits a value in the
   other 5%, and half a routing number matches nothing at all.
4. At least two fields.
5. Every field non-blank in at least 90% of rows.
6. Every field named by the header, and **every token of every name contains a
   letter**. A header names a column; a token with no letter is data. This is
   what keeps `INFO  2024-01-01 started` — which otherwise satisfies all of the
   above — from being read as a table.

Gutters are computed from the **data lines only**. `primary_account_numberBALANCE`
is a real header from the corpus and has no gap in it at all, so including the
header would reject the very files this adapter exists for. For the same reason
a field's name is the header text from that field's start to the *next field's*
start, not the header sliced at the data's field boundary: a data field is only
as wide as its widest value, and slicing there gives `primary_account_` and
loses the word the recognizer needs.

Output pads a redacted field to the **next field's start** rather than to its
own width, so the following column does not move: `<BANK_ACCOUNT_NUMBER>` is 21
characters and will not fit a nine-column account field, but it fits the 22
columns before the balance begins. A mask too long even for that widens the
row. Fields nothing was found in are copied character for character, and each
line's own ending and trailing whitespace are put back as they arrived.

### `csv` / `tsv`

Streaming, one group per row, one unit per non-empty cell. The header row
supplies each column's `fieldctx`, which is what makes row 500,000 redact the
same as row 1.

The header row is **scanned like any other row**. Header detection is a guess
(`csv.Sniffer`, overridable with `csv_has_header`), and the safe direction of a
wrong guess is "redact a header" rather than "write row 1 through untouched".

The dialect is sniffed from the first 8 KB and used for reading *and* writing,
so a semicolon-delimited file leaves semicolon-delimited. The line terminator
comes from the file rather than from `csv`'s `\r\n` default — a semantic claim
does not extend to rewriting every line of an LF file. `csv_delimiter`
overrides the sniff; TSV never sniffs, because the delimiter is in the name.

Quoting is normalized: a field that arrived needlessly quoted comes back bare.
Byte-exactness would mean re-implementing the parser to track raw spans, and a
CSV's meaning is its records, not its quoting.

### `json` / `jsonl`

**Keys are never scanned.** A key names the data, it is not the data — turning
`{"ssn": "..."}` into `{"<SSN>": "..."}` would destroy the schema and keep the
secret. Keys do something better: the key path becomes the value's `fieldctx`,
so `customer.billing.routingNumber` is recognisable in an export where nothing
near the value says what it is. Array indices are dropped from the context blob
and collapse to `[]` in the report, so 10,000 records report as one column.

Numbers, booleans and nulls are left alone. Retyping a number into a string
would change the document's schema, and a JSON number cannot hold a leading
zero, so an ABA stored as one is already lossy. Exports quote what matters.

JSON is materialized: `json` has no streaming parser, and a half-parsed
document cannot be re-serialized. Indent width is inferred from the input, so a
pretty file stays pretty. Nesting is capped (`limits.max_depth`), and a
document too deep for the C scanner becomes a `MalformedDocumentError` rather
than a bare `RecursionError`.

JSON Lines *is* streamed, one line per record. A line with no findings is
written back **byte for byte**, so a handful of redactions does not become a
whole-file diff, and each line keeps its own ending.

### `yaml`

Shares the JSON adapter's walk, key paths and write-back: **keys are never
scanned**, the key path is the value's `fieldctx`. Multi-document streams are
streamed one document at a time (`safe_load_all` is lazy), so a 10,000-document
stream holds one document and one batch. A single document is materialized —
no YAML parser can do better.

**Loading is `SafeLoader` only, never `yaml.load`.** The adapter subclasses
`yaml.SafeLoader` to *add* constructors and never to remove one, so
`!!python/object/apply` is refused exactly as `safe_load` refuses it. A test
asserts the subclass relationship structurally, so a later edit cannot widen it
by accident.

**Number-like scalars are kept as the characters the author typed.** This is
the one place the YAML adapter deliberately diverges from the JSON one, and the
reason is YAML 1.1 implicit typing:

```yaml
routing_number: 021000021     # safe_load -> 4456465, an octal int
```

Two things go wrong at once. The value stops being text, so no recognizer sees
it and the ABA ships from a run that reported zero findings. And re-serializing
writes `4456465` back into the file — a redaction run that also corrupts data.
Leading-zero digit runs are precisely how routing numbers, account numbers and
zero-padded identifiers get written. So `!!int`, `!!float` and `!!timestamp`
scalars are constructed as their **source text plus their tag**: they are
scanned as strings, and an untouched one is emitted verbatim in its original
plain style, so it re-reads as the same int, float or date. `0x1f`, `1_000_000`,
`1:30`, `00042` and `1985-03-14` all round-trip character for character; a
`dob:` is now findable where a `datetime.date` was not. In JSON a number really
is a number and there is no source text to preserve, which is why that adapter
still leaves numbers alone.

Three fidelity costs, stated rather than discovered:

- **Comments do not survive.** PyYAML's emitter has none.
- **Merge keys are expanded.** `<<: *defaults` is flattened by the parser before
  the adapter sees anything, so the merged keys come back written out.
- **Aliases survive only where the redacted document still shares the object.**
  Two sites of one anchored scalar sit under different key paths and can get
  different answers from ambient context; a redacted site therefore gets its own
  value and the anchor expands. Re-aliasing would force one site's answer onto
  the other, and that goes wrong in the direction that leaves a value in the
  clear.

Two constructs are **refused** rather than walked past. `!!set`, `!!omap` and
`!!pairs` hold their values in a Python `set` or in tuples, which the write-back
cannot address — skipping them would report a clean run over values nothing
scanned. And a **duplicate key** is a `MalformedDocumentError`: PyYAML keeps the
last one and drops the rest in silence, so redacting such a file would delete
data as well as secrets. A `<<` merge that an explicit key overrides is not a
duplicate and is not refused.

### `xlsx` / `xlsm`

One unit per non-empty **string** cell, one group per row. The header row names
its column and **the sheet name is context too** — a tab called `Routing
Numbers` says what its column holds when the header only says `value`.

**Formula cells are skipped.** `cell.value` on a formula cell hands back the
formula *source* as an ordinary `str`, so the naive loop splices a mask into
`=CONCATENATE(...)` and produces a workbook Excel refuses to open. They are
skipped by openpyxl's `data_type`, not by "starts with `=`": a user can type
`=not a formula` into a text cell and that is data.

**Non-string cells are left exactly as found.** A cell holding the integer 1000
is not a cell holding `"1000"`, and retyping one into the other changes what
every formula, pivot and downstream import sees. That does mean an account
number stored as a *number* is not scanned — it is not in the clear as text
either, and the alternative corrupts the workbook.

Fidelity is semantic: same sheets in the same order, same dimensions, same
non-string values, same number formats, merged ranges and column widths.
openpyxl is what reproduces the workbook, so what it does not carry over —
charts, images, pivot caches — is not carried over here. The workbook is
**materialized**, and that is a deliberate trade: openpyxl's `read_only`
workbook cannot be written back at all, and its `write_only` workbook cannot
carry a cell's number format, so a date column would return as five-digit
serial numbers. `limits.max_bytes` and the archive-expansion cap are what bound
memory instead.

`.xlsm` is loaded with `keep_vba=True`, so a macro workbook is not silently
demoted to one without macros.

### `xls` — read-only

**xlrd 2.x cannot write.** It dropped writing years ago, so there is no round
trip to make here: anything this adapter emits is a *different* file format
from the one it read. That is in the API rather than papered over, because both
of the quiet answers are worse than an error — writing an `.xls`-named file
that is not an `.xls` breaks a pipeline downstream, and writing an empty one
leaves a leak nobody notices.

| call | result |
|---|---|
| `redact_file("book.xls")` | analyze + report; `redacted_text` and `redacted_bytes` both `None` |
| `redact_file("book.xls", output_path=..., options=RedactOptions(convert_to="xlsx"))` | the same scan, written as a workbook |
| `convert_to="csv"` | the same, as one table |
| `output_path=` with no `convert_to` | `ReadOnlyFormatError`, naming both conversions |

`convert_to="csv"` **refuses a multi-sheet workbook** rather than stacking the
sheets into one file: three tables in one CSV is not the same document and
nothing downstream would say so. Cell handling matches the `xlsx` adapter —
text cells only, header row and sheet name as `fieldctx`. BIFF stores every
scalar as a double, so the conversion restores the types on the way out: a
boolean arrives as `1` and an integer as `1000.0`, and copying those through
would turn a TRUE column into ones and a count column into decimals.

A binary input converted to a text output writes **UTF-8** — there is no input
encoding to carry over, because `"binary"` is not a codec.

### `parquet` / `orc`

One implementation (`adapters/arrow.py`), two thin adapters, because the two
formats present the same problems.

**Only string-bearing columns are touched at all.** A column of timestamps or
decimals is passed through as the Arrow array it arrived as — no conversion, no
copy, no chance of a rounding difference appearing in a file that was supposed
to have been redacted and nothing else. A column whose type *contains* a string
anywhere — inside a struct, a list, a map, a dictionary encoding — is converted
to Python objects, walked, and rebuilt **at its original type**. Membership is
decided structurally rather than from a list of type names, because a list of
type names goes stale.

**The schema path is the `fieldctx`.** `customer.billing.routing_number` is what
makes nine digits recognisable in a 40M-row export where nothing near the value
says what it is — the columnar equivalent of a CSV header, and the reason these
adapters exist rather than scanning the file as bytes.

**A binary column is scanned when it holds UTF-8**, because a `binary` column is
very often text somebody declined to declare. One that does not decode is left
alone: it is not text, and re-encoding a guess would corrupt it.

**The compression codec is carried over.** A file written with zstd comes back
zstd; snappy-by-default would change a file's size and read cost in a run that
was only supposed to redact it.

Streaming is by the unit each format actually offers:

- **Parquet: the row group.** It is the smallest thing the format lets anyone
  read — asking `iter_batches` for 100 rows still decodes the whole group — so
  the honest claim is "one group resident, not one file". One input row group
  becomes one output row group. Within a group the scan is sub-batched from
  `batch_units`, which bounds the part this library controls: the materialized
  Python values. A file deliberately written as one 200k-row group is decoded
  as one 200k-row group, and a test says so rather than leaving it to be found.
- **ORC: the stripe**, via `read_stripe`.

**Expansion caps.** Parquet declares compressed and uncompressed size per row
group in its footer, so the same `check_archive` the xlsx adapter runs against a
zip directory runs here against the footer — nothing decoded to find out. An ORC
footer declares only the compressed content length, so there the decoded size is
accumulated per stripe and checked against `max_bytes`: one stripe later than
Parquet, and one stripe is bounded by whatever wrote the file.

A file with no rows still has a schema. An `ORCWriter` that is never written to
closes into a stub too short to reopen, so an empty table is written explicitly
— losing the schema would turn "empty" into "corrupt".

### `avro`

Records arrive as dicts whose keys *are* the schema's field names, so the key
path is the `fieldctx` for the same reason it is in JSON — and here the names
are declared rather than incidental. Streaming is by block, Avro's own unit:
`block_reader` decompresses one block and `fastavro.write.Writer` appends
records incrementally, so a 1M-record file holds one block. Each block declares
its compressed size and yields its decompressed buffer, so the expansion ratio
is checked against `max_archive_expansion` as the file is read.

**The schema is walked alongside the data**, not inferred from it, because two
Avro types both arrive as Python `bytes`:

- `bytes` is variable length; a mask can replace it, and one holding UTF-8 is
  scanned like any string.
- `fixed` is a declared width. A 5-character mask in a `fixed(16)` makes the
  file unwritable, so those fields are **skipped** — stated here rather than
  discovered at `writer()`.

Union branches are resolved to the one that actually holds the value, and
**named type references are resolved against the definitions collected up
front**. Avro spells a record out once and says `"type": "Address"` afterwards;
without that map the second and every later use would be walked with no schema,
and a schema-blind walk cannot tell `bytes` from `fixed`, so it would skip both
and the field would silently stop being scanned. A test covers exactly that
second use.

Codec and user metadata are carried over; `avro.codec` and `avro.schema` are
not, because the writer owns them.

### `dataframe`

A pandas `DataFrame` in, a redacted `DataFrame` out, plus the same
`FindingsReport` every file adapter produces. `result.redacted_frame` carries
it; `redacted_text` and `redacted_bytes` are both `None`, because a frame has
no `str` form worth returning and a truncated `repr` that reads as a complete
document is the failure this library is arranged to avoid.

One unit per non-missing cell, one group per row, and **the column name is the
`fieldctx`** — the same lever a CSV header pulls, and worth more than every
other choice in the adapter put together.

**Every column is scanned by its rendered value.** `read_csv` turns a column of
nine-digit strings into `int64` without being asked, so the commonest way an
account number reaches a dataframe is as a number. Scanning `object` columns
only would miss that silently and systematically. Measured on 100,000 rows, the
scan costs the same either way — **37.9 us/cell for an `int64` column against
41.1 us/cell for the identical values as strings** — so the gap the columnar
formats still have was never a performance trade. Against the `csv` adapter
over identical data (100,000 x 3, 300,000 units) the frame path is **7.06 s
against 6.89 s**, a 2% difference.

Booleans render as `""` and produce no unit: `TRUE` carries nothing and
scanning it only invites a false positive under a column called `name`.
Missing values produce no unit and come back untouched — `NaN` and `""` are
different values, and a run that swapped one for the other would be corrupting
data in the name of cleaning it.

**The index is scanned unless it is a `RangeIndex`.** `df.set_index("ssn")`
moves a column of data into the index, and skipping it would leak exactly the
values a caller took the trouble to key on. A `RangeIndex` is `0..n-1` and
pandas generated it, so scanning it can only cost a second pass over every row.
`frame_scan_index` forces either answer. A redacted index is an `object` index
and may hold **duplicates** where two rows held the same secret — a real cost
of redacting a key, and the alternative is leaving the key in the clear.

**Fidelity is semantic and specific**: same shape, same column order, same
labels, same index, same values. A column nothing was found in is handed back
as the *same array* — not a copy, not a conversion — so its dtype survives by
construction rather than by care, and a test asserts the two share memory. The
input frame is never modified.

Duplicate column names are addressed **by position**, never by name: `df[name]`
on a duplicated label returns a DataFrame, and writing an answer through it
would redact one of the two and leak the other in exactly half the frames with
that shape. The report disambiguates them as `ssn[0]` and `ssn[1]`, because
two columns are two columns to an auditor.

Other dataframe libraries are **refused by name** rather than supported on
spec. polars and pyarrow expose a compatible-looking protocol and would very
likely work; that is not the same as having been measured, and a conversion is
exactly where a column's type — and therefore whether it is scanned at all —
changes. `UnsupportedInputError` names what it got and names `.to_pandas()`.

#### A dtype is not a hiding place, and the write-back is a decision

A mask is not an `int64`. A finding in a typed column therefore forces the same
three-way choice `parquet`/`orc`/`avro` left open, and
`RedactOptions.frame_typed_writeback` exposes all three:

| policy | what it writes | dtype |
|---|---|---|
| **`retype`** (default) | the mask | column becomes `object`; untouched values keep their Python type |
| `null` | the column's missing value | preserved only where the dtype *has* one |
| `refuse` | nothing — raises `TypedColumnError` | unchanged |

`retype` is the default because it is the only one that preserves both the
fact of the redaction and the value's SDE, and because the price is paid only
in the column that had a finding — an untouched column keeps its dtype exactly.
It is the same trade the `xlsx` adapter makes.

`null` looks like the schema-preserving option and, in pandas, is not.
Measured: **nulling one cell of a numpy-backed `int64` column upcasts the whole
column to `float64`**, because `NaN` is a float. The option that exists to
avoid a retype performs one anyway, to a dtype that has silently rounded every
integer past 2^53 on the way. It preserves the dtype for a nullable extension
dtype (`Int64`) and for `datetime64`, which is where it earns its place.

`refuse` is correct when a schema is a contract with something downstream, and
it is the only policy that guarantees no dtype anywhere changes. It is not the
default because the common case — one account-number column in an otherwise
clean frame — would then fail rather than redact.

Whichever is chosen, **a finding in a typed column is never silently dropped.**
Two of the policies remove the value and the third raises. There is no "skip"
policy, because leaving the value in the frame while the report says it was
found is wrong in both directions at once.

Scanning every column is safe for the same reason it is safe in `xlsx`: the
column name gates the weak recognizers. An account-number-shaped value under
`ACCOUNT-NUMBER` is redacted in every row; the identical digits under `qty`
are left alone and stay `int64`.

**Memory.** A frame is already resident, so "streaming" is not a claim this
adapter can make about its input. The claim it does make is that the *scan*
adds a bounded amount on top of the frame, and it is measured: the
`tracemalloc` peak of a 3-column scan is **16.52 MB at 20,000 rows and 16.53 MB
at 100,000 rows** — a ratio of 1.0006. Rows are read in chunks sized from
`batch_units` divided by the frame's width, so a 400-column frame does not hold
400x the Python values a two-column one does.

### `xml`

Text nodes (including the tails of mixed content) and attribute values are
scanned; **tag names never are**. The ancestor chain is the value's `fieldctx`,
so `<customer><bank><routingNumber>` is what makes the digits inside
recognisable. Namespace URIs are stripped from the chain — a URI is not a field
name, and leaving one in would hand the matcher a URL to re-scan per candidate.
`xml_scan_attributes=False` turns attributes off.

**Any DOCTYPE in the prolog is refused.** `xml.etree.ElementTree` expands
internal entities inside the C parser, and it is not close: four nested levels
turn 400 bytes into 30,000 characters, nine turn it into three billion. The
expansion happens before a single byte reaches this library, so no size cap
helps. External entities are already refused by ElementTree, so internal
declarations are the whole exposure, and they can only live inside a DOCTYPE,
which can only appear in the prolog — refusing that closes the construct
completely. It over-refuses a document with harmless entity declarations, and
it says so when it does. A literal `<!DOCTYPE` inside a text node is *not*
affected, because only the prolog is scanned.

Masks are escaped by `ElementTree`'s own serializer, so a `<SSN>` mask is
written as `&lt;SSN&gt;` and the output still parses.

Fidelity is semantic: ElementTree does not preserve the XML declaration,
comments, or whitespace outside the root.

### `html`

**Byte-exact**, because nothing is re-serialized. `html.parser` is a tolerant
parser over irrecoverably sloppy markup, so re-emitting a parsed tree would
"fix" unclosed tags, reorder attributes and renormalize entity spellings across
the whole file — three redactions become a full-file diff. Instead each unit
records its exact span in the source and the output is the original text with
those spans replaced. `result.findings` therefore carries real document
offsets.

**Masks are escaped**, per unit, for where they land. A raw `<SSN>` in a text
node is a tag, and everything up to the next `>` disappears into it. In an
attribute a raw mask can close the quote. Only the mask is escaped — escaping
the whole output would rewrite characters the adapter promised to keep.

`<script>` and `<style>` are skipped by default (`html_skip_tags`): their
content is code, a minified bundle is nothing but false positives, and a mask
spliced into a JavaScript string literal breaks the page.

Comments **are** scanned. A developer note holding a real SSN ships to every
browser, and being invisible on the page is exactly why nobody looks.

Field names come from `<label>`, `<th>`, `name=`, `aria-label=`, `placeholder=`
and `id=`. A `<label>` names the **next form control only** and is then
forgotten: left standing it would label every remaining input on the page with
the first label on it. A `<th>` names its own column for every `<td>` beneath
it.


### HTML entity references

A text run is scanned as a browser would render it, so `123&#45;45&#45;6789` is
an SSN. Before that, each entity split the run and every fragment was scanned
alone, so the number matched nothing and shipped in the clear.

The price is narrow and stated rather than discovered: a run that carries
entities **and gets redacted** comes back normalized, because it was scanned
decoded and its untouched characters are re-escaped whole rather than restored
byte for byte. `&amp;` round-trips exactly (escaping is its inverse); `&#65;`
and `&nbsp;` return as the characters they denote, which renders identically.
A run with no findings is never rewritten, so clean documents stay byte-exact.


## What "did it work?" means for structured input

Span-exact F1 cannot answer that here. Adapters that re-serialize (csv, json)
have no stable document coordinates, so there are no spans to compare against
gold. The operational question is stricter anyway: for every known value, is it
still in the output?

Measured on the 64-document tabular corpus (691 gold values), 2026-07-25:

| path | gold values removed | |
|---|---:|---|
| scanned as plain text | 488 / 691 | 0.706 |
| **through its adapter** | **691 / 691** | **1.000** |

Per SDE, the difference is entirely the one that depends on a column header:
bank/routing numbers go from **0.185 to 1.000**. SSNs, cards, emails and phones
are 1.000 either way — they carry enough shape to stand alone, which is exactly
why the header-dependent case is the one worth measuring.

**Nothing in the corpus leaks any more.** csv and json never did; the last
survivors were the 28 account numbers in fixed-width text, which the `fixedwidth`
sniff now reaches. Ten of the twelve fixed-width documents qualify — the other
two are single-space delimited rather than aligned, so they correctly stay prose,
and the emails in them are found by shape alone. The strict `xfail` in
`tests/benchmarks/test_tabular_coverage.py` that pinned the gap is now a plain
assertion, and a second one asserts the whole corpus rather than a floor under
it.

## Optional extras

```
pip install 'amex-pii-redactor[formats]'   # everything below
pip install 'amex-pii-redactor[yaml]'      # PyYAML
pip install 'amex-pii-redactor[xlsx]'      # openpyxl
pip install 'amex-pii-redactor[xls]'       # xlrd
pip install 'amex-pii-redactor[arrow]'     # pyarrow: parquet, orc
pip install 'amex-pii-redactor[avro]'      # fastavro
pip install 'amex-pii-redactor[dataframe]' # pandas
pip install 'amex-pii-redactor[charset]'   # charset-normalizer
```

The runtime dependency set stays exactly `onnxruntime`, `tokenizers`, `numpy`.
Every optional module is imported inside the function that uses it, and
`tests/unit/test_runtime_dependencies.py` parses every source file to prove
none of them is imported at module scope.

## Cell types are not a hiding place

Nine digits typed into a spreadsheet become a **number**, not text. An SSN or
account number exported to Excel therefore arrives as a numeric cell far more
often than as a string one, and an adapter that scans only strings misses the
common case — silently, and systematically.

So every cell is scanned by its displayed value: numbers, dates and text alike.
Formulas are excluded (splicing a mask into `=CONCATENATE(...)` produces a file
Excel refuses to open) and so are error cells and booleans.

Rewriting is where the cost is. A redacted number becomes a string, which
changes what a formula reading it sees — and that price is paid **only where
there is a finding**. A cell with nothing in it keeps its type, its value and
its number format exactly, which is what the fidelity tests assert.

Precision comes from the same place it does for text: the column header. An
SSN-shaped value under `ssn` is redacted; the identical digits under `qty` are
left alone and stay numeric.

The `dataframe` adapter does the same thing for the same reason, and makes the
write-back policy explicit and configurable — see its section above.

> **Known gap — the columnar formats.** parquet, orc and avro still scan string
> columns only. The same nine digits in an `int64` column under an `ssn` header
> are **not** detected. Closing it collides with schema preservation: a mask is
> not an `int64`, so a finding in a numeric column means either changing the
> column's type or nulling the value, and both are choices a caller should make
> rather than discover. Pinned by a strict `xfail` in
> `tests/integration/test_columnar_numeric_gap.py`.
>
> The `dataframe` adapter now answers the identical question, so the decision
> has a written precedent — but the answer does not transfer, and the gap is
> left open deliberately rather than by omission. pandas has an `object` dtype:
> retyping an `int64` column confines the loss to the column's declared type
> and leaves every untouched value as the `int` it was. Arrow has no `object`.
> There, retyping means `int64 -> string`, and every untouched value becomes
> the *text* of a number for every consumer downstream — a Spark job, an
> external table, a reader in another language. That is a schema change
> published to readers this library will never see.
>
> The measurement does not transfer either. `null` was rejected for pandas
> because it upcasts a numpy `int64` to `float64`; Arrow has a real null for
> every type, so `null` there costs exactly what its name says and is probably
> the right answer — a *different* answer, from the same reasoning, because the
> substrate is different. Closing it is separate work with its own write-up.
