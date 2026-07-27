"""CI gates: F1 floors on the labeled corpora.

Two generations of gate live here.

The **frozen four** below are unchanged and must stay unchanged. They are not
accuracy measurements — they cover 11 of 35 SDEs on documents no longer than
242 characters — but as regression locks they are exact and cheap, and moving
them would throw away the only continuity the project has.

The **v2 gates** measure. Each floor is the value actually observed on the date
in its docstring, minus a margin, produced by::

    python tests/benchmarks/f1_harness.py --ml --cores 8

They are floors, not targets: several sit well below 1.000 because the detectors
genuinely score that. Raising a floor is a deliberate act that follows a
detector improvement; it is never the way to make a red build green.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

from .f1_harness import aggregate, load, score_docs, uncovered_sdes


@pytest.fixture(scope="module")
def pattern_redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.fixture(scope="module")
def ml_redactor():
    """cores=8, not the default 2. Windows run concurrently, one per
    session.run, so the multi-window corpus scores in a fifth of the time; the
    findings are identical either way (test_ml_windows pins that)."""
    with Redactor(RedactorConfig(cores=8)) as r:
        yield r


@pytest.fixture(scope="module")
def ml_coverage_tallies(ml_redactor):
    """Scored once and shared: the gates below assert different properties of
    the same run, and paying for inference twice buys nothing."""
    return score_docs(ml_redactor, load("corpus_ml_coverage.jsonl"), "overlap")


@pytest.fixture(scope="module")
def multiwindow_tallies(ml_redactor):
    return score_docs(ml_redactor, load("corpus_multiwindow.jsonl"), "overlap")


def test_structured_f1_floor(pattern_redactor):
    tallies = score_docs(pattern_redactor, load("corpus_structured.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.f1 >= 0.99, f"structured exact F1 {total.f1:.3f} < 0.99"
    assert total.precision >= 0.99


def test_messy_f1_floor(pattern_redactor):
    tallies = score_docs(pattern_redactor, load("corpus_messy.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.f1 >= 0.97, f"messy exact F1 {total.f1:.3f} < 0.97"


def test_ocr_recall_floor(pattern_redactor):
    """OCR-corrupted identifiers must be recovered.

    Precision against OCR-shaped noise is guarded by the structured gate: the
    OCR hard negatives live in the structured corpus, so any OCR false
    positive drops structured precision below 0.99. (Precision is not asserted
    on this corpus because its 'FP' would be span-boundary noise on true
    positives, not real over-detection.)
    """
    tallies = score_docs(pattern_redactor, load("corpus_ocr.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.recall >= 0.90, f"OCR recall {total.recall:.3f} < 0.90"


@pytest.mark.model
def test_ml_f1_floor():
    """Measured 0.974 for most of v0.2, and **1.000** since the prompt label
    for person names changed from `"person name"` to `"name"`.

    That is a one-word change to a *query*, not a caption: GLiNER scores spans
    against the label strings it is given, and `"person name"` scored the same
    names 3-5x lower while mis-bounding the span. The floor is raised to 0.95
    rather than left at 0.70, because a gate that tolerates a 0.27 fall cannot
    notice someone rewording a label for readability -- which is exactly the
    kind of edit that looks harmless in review.
    """
    with Redactor(RedactorConfig()) as r:
        tallies = score_docs(r, load("corpus_ml.jsonl"), "overlap")
        total = aggregate(tallies)
        assert total.f1 >= 0.95, f"ML overlap F1 {total.f1:.3f} < 0.95"
        assert total.precision >= 0.95, f"ML precision {total.precision:.3f} < 0.95"


# ===================================================== v2 measurement gates


def test_every_detectable_sde_has_gold_data():
    """Coverage cannot silently rot back to 11 of 35.

    Before 2026-07-25, 24 detectable SDEs had no gold entity anywhere, so a
    change that broke any of them still scored 1.000 on every gate above. This
    is the cheapest test in the file and the one that made the rest possible.
    """
    missing = uncovered_sdes()
    assert missing == [], (
        f"{len(missing)} detectable SDEs have no gold entity in any corpus: "
        f"{' '.join(missing)}"
    )


def test_coverage_corpus_floor(pattern_redactor):
    """All 26 pattern-detectable SDEs, in prose.

    Measured 2026-07-25 when this corpus was built: P 0.882, R 0.979, F1 0.928
    (599 tp / 80 fp / 13 fn on 612 gold). The five defects it exposed were then
    fixed -- generic identifier shapes matching ordinary English, four
    credential span bugs, and a CVV reaching inside an expiry date -- and it now
    measures **693 tp, 0 fp, 0 fn** (612 before the IBAN, MAC, insurance and
    prefixed-licence gold landed).

    The floor is set just under that rather than at the old margin, because a
    floor left at 0.90 would let every one of those defects come back
    unnoticed. Note that 1.000 here is a regression lock on synthesized prose,
    not a claim about production accuracy: the corpus was written to cover the
    catalog, and it cannot contain the phrasings nobody thought of.
    """
    tallies = score_docs(pattern_redactor, load("corpus_coverage.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.recall >= 0.99, f"coverage recall {total.recall:.3f} < 0.99"
    assert total.precision >= 0.99, f"coverage precision {total.precision:.3f} < 0.99"
    assert total.f1 >= 0.99, f"coverage exact F1 {total.f1:.3f} < 0.99"


def test_no_pattern_sde_loses_half_its_recall(pattern_redactor):
    """Per-SDE floor: a total can absorb one SDE dropping to zero.

    Measured 2026-07-25: the weakest pattern SDE is SDE_04 at recall 0.714;
    every other one is at or above 0.962.
    """
    tallies = score_docs(pattern_redactor, load("corpus_coverage.jsonl"), "overlap")
    weak = {sde: round(t.recall, 3) for sde, t in tallies.items()
            if t.gold and t.recall < 0.60}
    assert weak == {}, f"pattern SDEs below 0.60 recall: {weak}"


def test_tabular_recall_floor(pattern_redactor):
    """CSV / JSON / fixed-width field spellings.

    Measured 2026-07-25: exact P 0.994, R 0.703, F1 0.824 (486 tp / 3 fp /
    205 fn on 691 gold). The recall hole is one SDE: SDE_02 scores 0.185
    because a column header only reaches the rows within its character window,
    so row 1 is redacted and rows 2..n are not. That is finding C4, quantified.
    """
    tallies = score_docs(pattern_redactor, load("corpus_tabular.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.recall >= 0.65, f"tabular recall {total.recall:.3f} < 0.65"
    assert total.precision >= 0.95, f"tabular precision {total.precision:.3f} < 0.95"


def test_negatives_produce_almost_no_findings(pattern_redactor):
    """Documents whose correct output is unchanged text.

    Measured 2026-07-25 when this corpus was built: 2 findings across 86
    documents, both SDE_84 on ordinary words ('mid-afternoon', 'unusually')
    promoted by the merchant-id context term 'mid'. Requiring a digit in the
    generic identifier shapes removed both, so the floor is now zero: on
    documents chosen to contain nothing sensitive, any finding at all is
    over-redaction of clean text and should have to be argued for.

    91 documents as of 2026-07-26, and the change of composition matters more
    than the count. Sixty documents left, because they were not negatives: the
    generator manufactured a near-miss PAN, routing number or SSN and wrote it
    beside its own field label, which is a disclosure and is now gold in
    `corpus_checksum_fail.jsonl`. Thirteen new ones arrived aimed squarely at
    what replaced them — ordinary invoice, SKU, batch and version numbers
    sitting *inside* a card, SSN or routing context window, joined by every
    separator the checksum arms now tolerate. That is the only place a
    context-gated shape arm or a widened separator run can do harm, so it is
    the only place a negative was worth writing.
    """
    docs = load("corpus_negatives.jsonl")
    total = aggregate(score_docs(pattern_redactor, docs, "exact"))
    assert total.tp == 0 and total.fn == 0, "negatives corpus must have no gold"
    assert total.fp == 0, f"{total.fp} findings on {len(docs)} negative documents"


@pytest.mark.model
def test_negatives_with_the_model_on(ml_redactor):
    """The same corpus with the model on -- previously ungated entirely.

    The gate above runs pattern-only, so for as long as it has existed the
    findings the *model* invents on documents whose correct output is unchanged
    text were never counted. They numbered **23**.

    Measured 2026-07-26 after the prompt-label sweep: **8**. The whole drop is
    label wording. `"username"` alone accounted for six -- it scored driver's
    licences and ordinary given names as logins -- and `"occupation"` for five.
    Rewording them to `"login name"` and `"job title"` removed those without
    costing recall anywhere (see docs/recognizers.md).

    Floored at 12 rather than 8: unlike the pattern path, these are model scores
    near a threshold, and pinning a model tally to its exact value makes the
    gate fire on quantization noise instead of on a regression. Twelve still
    catches any wording that reopens the hole, since the smallest one measured
    cost 10 on its own.
    """
    docs = load("corpus_negatives.jsonl")
    total = aggregate(score_docs(ml_redactor, docs, "exact"))
    assert total.tp == 0 and total.fn == 0, "negatives corpus must have no gold"
    assert total.fp <= 12, (
        f"{total.fp} ML findings on {len(docs)} documents that contain nothing "
        "sensitive (was 23 before the label sweep, 8 after)"
    )


def test_checksum_fail_floor(pattern_redactor):
    """Instruments that fail their own structural rule.

    This corpus did not exist; **sixty of its documents were negatives**. The
    generator manufactures them — it takes a valid Visa and corrupts the last
    digit, builds an SSN with an impossible area — and then writes each one
    beside its own field label and asserts that redacting it would be
    over-redaction. A real 30 KB call-centre document lost roughly forty values
    to exactly that belief, so they are gold now and the belief is a
    measurement instead of an assumption. Same move as `3C:22:FB:8A:11:04` when
    MAC detection landed.

    Measured 2026-07-26 when the four shape arms landed: **exact P 1.000,
    R 1.000, F1 1.000** (62 tp / 0 fp / 0 fn), every SDE at 1.000. Floored at
    0.99 on both, not 0.65, because unlike `corpus_ocr_digit` nothing here is
    unrecoverable by construction — every value is intact, only its check digit
    disagrees, so a miss is a detector defect rather than a boundary.

    The two families that are *not* here are the point of the split, and they
    stayed in `corpus_negatives.jsonl`: a near-miss PAN under the neutral word
    `Reference`, which the card shape arm is context-gated not to claim, and a
    `9xx` SSN, which is ITIN-shaped under SSN wording and which neither arm
    owns. Both are costs of the design and both are pinned where a corpus that
    must measure zero findings will notice if they change.
    """
    tallies = score_docs(pattern_redactor, load("corpus_checksum_fail.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.recall >= 0.99, f"checksum-fail recall {total.recall:.3f} < 0.99"
    assert total.precision >= 0.99, f"checksum-fail precision {total.precision:.3f} < 0.99"
    weak = {sde: round(t.recall, 3) for sde, t in tallies.items() if t.recall < 0.99}
    assert weak == {}, f"checksum-fail SDEs below 0.99 recall: {weak}"


def test_ocr_digit_confusion_floor(pattern_redactor):
    """OCR damage a checksum cannot see through.

    `corpus_ocr_hard` reads 1.000 now, so it is a regression lock rather than a
    gradient — something still has to show where the detectors actually break.
    This corpus misreads digits as *other digits* (3<->8, 5<->6, 1<->7), which
    is the one OCR failure mode that leaves no trace: `5589...` is a perfectly
    well formed number that simply is not the one on the page.

    It is unrecoverable **by the checksum**, and that was long read as
    unrecoverable at all. Driving this corpus to 1.000 by deleting the
    validator would still be a precision collapse, and that is still true.

    Measured 2026-07-25 at an 8% per-digit rate: P 0.985, R 0.722 (65 tp / 1 fp
    / 25 fn on 90 gold). The split followed the validator exactly:

        SDE_03 other PAN   0.444    Luhn
        SDE_01 Amex        0.500    Luhn
        SDE_02 routing     0.714    ABA weighted checksum
        SDE_82 phone       0.933    range rules only
        SDE_11 SSN         1.000    allocation rules, no digit checksum
        SDE_81 tax id      1.000    prefix rules, no digit checksum

    Re-measured 2026-07-26 after the four context-gated shape arms landed:
    **P 0.988, R 0.933** (84 tp / 1 fp / 6 fn). This is the rise the docstring
    above used to warn about, so here is the validator change that earns it:
    no validator was weakened and no threshold moved. A second, weaker arm was
    added beside each checksum, requiring a narrow context word the checksum
    arms do not need, and carrying the strong arm's own IIN / prefix / area
    guard as a value test. Precision rose alongside recall (0.985 -> 0.988,
    the same single false positive over more true ones), and the negatives
    corpus stayed at zero on both paths.

        SDE_03 other PAN   0.444 -> 0.852   BIN and length survive; the digit
        SDE_01 Amex        0.500 -> 0.900   confusion sometimes destroys them
        SDE_02 routing     0.714 -> 1.000   Fed prefix survives
        SDE_82 phone       0.933 -> 0.933   untouched, no shape arm
        SDE_11 SSN         1.000 -> 1.000   already at the ceiling
        SDE_81 tax id      1.000 -> 1.000   already at the ceiling

    The residual is the honest part: `3` read as `8` in the *first two digits*
    turns `34...` into `84...`, and no shape arm can know a BIN that is no
    longer there. Six of ninety, and they are unreachable for the same reason
    the other twenty-five were.

    A drop here means the recognizers got narrower; a rise without a
    corresponding change to a documented gate means one got looser and
    precision should be checked before celebrating.
    """
    tallies = score_docs(pattern_redactor, load("corpus_ocr_digit.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.precision >= 0.95, f"digit-OCR precision {total.precision:.3f} < 0.95"
    assert total.recall >= 0.90, f"digit-OCR recall {total.recall:.3f} < 0.90"
    # The SDEs with no digit-level checksum must not degrade at all.
    for sde in ("SDE_11", "SDE_81"):
        if sde in tallies:
            assert tallies[sde].recall >= 0.95, (
                f"{sde} has no digit checksum and should be unaffected: "
                f"{tallies[sde].recall:.3f}"
            )


def test_ocr_hard_recall_floor(pattern_redactor):
    """OCR corruption with the entity edges left unprotected.

    Measured 2026-07-25 when this corpus was built: exact P 1.000, R 0.778,
    F1 0.875 (70 tp / 0 fp / 20 fn on 90 gold). Every one of the 20 misses was
    a checksum-gated number whose first or last digit had been read as a
    letter, which the first-and-last-strict no-glue rule could not match:
    SDE_02 0.400, SDE_01 0.667, SDE_03 0.760.

    Re-measured 2026-07-25 after edge tolerance landed: **P 1.000, R 1.000,
    F1 1.000** (90 tp / 0 fp / 0 fn), every SDE at 1.000. The floor is raised
    to match, because the whole point of the change was that these are
    reachable; leaving it at 0.70 would let them all come back unnoticed.

    Precision is floored just as hard. This corpus is edge-corrupted on
    purpose, so it is the one most able to reward an over-eager tolerance —
    the hard negatives that would expose it (`GLASSES`, `1000S`, near-miss
    checksums) live in the structured corpus, which is locked at 1.000.
    """
    tallies = score_docs(pattern_redactor, load("corpus_ocr_hard.jsonl"), "exact")
    total = aggregate(tallies)
    assert total.recall >= 0.99, f"OCR-hard recall {total.recall:.3f} < 0.99"
    assert total.precision >= 0.99, f"OCR-hard precision {total.precision:.3f} < 0.99"
    weak = {sde: round(t.recall, 3) for sde, t in tallies.items() if t.recall < 0.99}
    assert weak == {}, f"OCR-hard SDEs below 0.99 recall: {weak}"


@pytest.mark.model
@pytest.mark.slow
def test_ml_coverage_floor(ml_coverage_tallies):
    """The ten ML-only SDEs, which nothing measured before 2026-07-25.

    Measured 2026-07-25 at cores=8: overlap P 0.754, R 0.781, F1 0.767
    (89 tp / 29 fp / 25 fn on 114 gold).
    """
    total = aggregate(ml_coverage_tallies)
    assert total.f1 >= 0.70, f"ML-coverage overlap F1 {total.f1:.3f} < 0.70"
    assert total.recall >= 0.70, f"ML-coverage recall {total.recall:.3f} < 0.70"


@pytest.mark.model
@pytest.mark.slow
def test_the_set_of_undetectable_ml_sdes_does_not_grow(ml_coverage_tallies):
    """SDE_46 (emergency contact) scores 0/9 today. That is a known gap, not a
    licence for a second one: this pins the list so the next zero is a failure
    rather than a rounding change in the total.
    """
    dead = {sde for sde, t in ml_coverage_tallies.items() if t.gold and t.tp == 0}
    assert dead <= {"SDE_46"}, f"ML SDEs with zero recall: {sorted(dead)}"


@pytest.mark.model
@pytest.mark.slow
def test_person_name_recall_floor(ml_coverage_tallies):
    """A corpus total cannot catch a per-label threshold mistake.

    Measured 2026-07-25: applying the README's old example
    ``per_label_thresholds={"SDE_55": 0.45}`` halves person-name recall,
    0.667 -> 0.333 — and the corpus *total* F1 goes **up**, 0.767 -> 0.776,
    because dropping the weak spans improves precision. Finding C1 is a leak
    that every aggregate gate rewards. Only a per-SDE floor sees it.

    Baseline at the 0.30 default: recall 0.667 (12/18).
    """
    name = ml_coverage_tallies["SDE_55"]
    assert name.gold >= 15, "corpus no longer carries enough person names"
    assert name.recall >= 0.55, f"person-name recall {name.recall:.3f} < 0.55"


@pytest.mark.model
@pytest.mark.slow
def test_multiwindow_floor(multiwindow_tallies):
    """2000+ word documents: chunking, seams and per-instance recall.

    Measured 2026-07-25 at cores=8: overlap P 0.773, R 0.864, F1 0.816
    (242 tp / 71 fp / 38 fn on 280 gold across 10 documents, ~2.4k words and
    7 windows each). 61 of the 71 false positives are SDE_66 on ordinary role
    nouns ('team lead', 'agent'). This corpus is minutes of inference; it is
    marked slow so the default suite stays fast.
    """
    total = aggregate(multiwindow_tallies)
    assert total.recall >= 0.80, f"multi-window recall {total.recall:.3f} < 0.80"
    assert total.f1 >= 0.75, f"multi-window overlap F1 {total.f1:.3f} < 0.75"


@pytest.mark.model
@pytest.mark.slow
def test_repeated_value_recall_in_long_documents(multiwindow_tallies):
    """The same person name at 15 positions per document.

    Measured 2026-07-25: SDE_55 recall 0.773 (116/150), against 0.917 on the
    short-document ML corpus. A per-document average would hide this — one
    document redacting every instance and another redacting none both average
    to 'fine'.
    """
    name = multiwindow_tallies["SDE_55"]
    assert name.gold >= 100, "corpus no longer repeats a value often enough"
    assert name.recall >= 0.72, f"repeated-name recall {name.recall:.3f} < 0.72"
