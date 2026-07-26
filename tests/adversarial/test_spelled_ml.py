"""The model reads a spelled-out run rejoined as well as hyphen by hyphen.

`E-L-E-A-N-O-R` is out of distribution and GLiNER's answer on it is junk three
ways at once: it fires on runs that spell nothing (`Y-E-S`, `T-H-A-N-K-S`), it
labels the ones that spell a name `SOCIAL_MEDIA_PROFILE`, and it stops the span
at the first token. `amex_pii_redactor.ml.spelled` rejoins the run *in the word
list handed to the model* and scores that too.

Two things are being defended here and they pull in opposite directions, so
both are measured rather than asserted:

* the rejoined form must find spelled names the raw form misses, and
* it must not become a way for a rewritten string to reach original offsets.

The second is the reason the fold is not a view. A view is read back through
`to_original`, and `payment_card._NUMERIC_VIEWS` and `propagate.restated` both
state the rule that this library's offset maps are its leak surface. Rejoining
*words* touches no offset at all -- `Word.start`/`Word.end` are carried across
untouched and the model's spans are word indices -- so the fuzz below is
checking a property the design already has rather than one it hopes for.
"""
from __future__ import annotations

import random
import re
from dataclasses import replace
from itertools import pairwise

import pytest

from amex_pii_redactor import Redactor, RedactorConfig
from amex_pii_redactor.ml.spelled import fold_spelled_runs, spelled_runs
from amex_pii_redactor.ml.splitter import split_words
from amex_pii_redactor.normalize import dictate, normalize
from amex_pii_redactor.normalize.dictation import _SPELLED_SEPARATOR


def fold(text: str):
    """``(folded words, fold indices)`` for the normalized view of ``text``."""
    norm = normalize(text)
    return fold_spelled_runs(split_words(norm.text), norm.text), norm


def folded_texts(text: str) -> list[str]:
    (words, at), _ = fold(text)
    return [words[i].text for i in at]


# ------------------------------------------------------- the run definition


def test_a_run_is_rejoined_the_way_the_dictation_view_rejoins_it():
    assert folded_texts("That's E-L-E-A-N-O-R, then V-A-N-C-E") == ["ELEANOR", "VANCE"]
    assert folded_texts("mail e-l-e-a-n-o-r now") == ["eleanor"]


def test_a_dotted_run_is_the_same_construct_even_though_it_is_many_words():
    """`H.I.G.H` is one word to the dictation view and seventeen to the
    splitter, because `_WORD_RE` joins on `-` and `_` but not on `.`. The fold
    is stated over character offsets for exactly this reason."""
    (words, at), _ = fold("was Highsmith. H.I.G.H.S.M.I.T.H.")
    assert [words[i].text for i in at] == ["HIGHSMITH"]
    assert len(split_words("H.I.G.H.S.M.I.T.H")) == 17


def test_case_is_left_exactly_as_the_document_wrote_it():
    """Title-casing scores names higher and was rejected -- see the sweep at the
    bottom of this file and the module docstring. Pinned so the tempting
    one-line change cannot land without moving that number."""
    assert folded_texts("spelled E-L-E-A-N-O-R") == ["ELEANOR"]
    assert folded_texts("spelled e-l-e-a-n-o-r") == ["eleanor"]


@pytest.mark.parametrize(
    "text",
    [
        # every near-miss `test_dictation.py` pins, inherited not re-argued
        "A-1", "X-Ray", "T-Mobile", "e-mail", "Coca-Cola", "DL-83920194-OR",
        "a-b", "A-B", "1-2-3", "a-1-b", "co-op", "S-corp", "well-known",
        "x-ray-machine", "F-16", "3-D", "U-2", "-e", "e-", "Mendez-Ortiz",
        "follow-up scheduled", "and a T-Mobile",
        # the two documented gaps in `_LETTER_SEP`, inherited as gaps
        "E L E A N O R", "N-O", "E. L. E.",
    ],
)
def test_a_near_miss_is_not_folded(text):
    (words, at), _ = fold(text)
    assert at == ()
    assert words is split_words(normalize(text).text) or [w.text for w in words] == [
        w.text for w in split_words(normalize(text).text)
    ]


def test_the_rule_is_the_dictation_view_s_own(differential_texts):
    """The fold must not drift from `_SPELLED_SEPARATOR`. Stated as: deleting
    the separators inside every run this module finds reproduces the dictation
    view's text exactly, over every corpus document and a fuzz."""
    rng = random.Random(20260726)
    alphabet = [
        "a", "B", "z", "-", ".", " ", "1", "'", "\n", "ab", "x", "_",
        "e-l-e-a-n-o-r", "Coca-Cola", "T-Mobile", "and a T", "That's ",
        "V-A-N-C-E", "e-mail", "A-1", "U S A", "mrs.", "H.I.G.H", "N-O",
    ]
    fuzzed = [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        for _ in range(20_000)
    ]
    for text in fuzzed + list(differential_texts):
        norm = normalize(text)
        rebuilt = list(norm.text)
        for start, end, joined in spelled_runs(norm.text):
            assert norm.text[start:end].replace("-", "").replace(".", "") == joined
            rebuilt[start:end] = list(joined) + [""] * (end - start - len(joined))
        assert "".join(rebuilt) == dictate(norm).text, repr(text)


def test_every_run_starts_and_ends_on_a_letter():
    """`spelled_runs` slices `text[i - 1]` and `text[i + 1]` around a match, so
    a match at position 0 or at the last character would read the wrong
    character or raise. `_SPELLED_SEPARATOR`'s lookarounds make both
    impossible; this is what says so."""
    rng = random.Random(20260727)
    for _ in range(20_000):
        text = "".join(rng.choice("abzAZ-. 1_'\n") for _ in range(rng.randint(1, 20)))
        for m in _SPELLED_SEPARATOR.finditer(text):
            assert 1 <= m.start() < len(text) - 1
            assert text[m.start() - 1].isalpha() and text[m.start() + 1].isalpha()


# -------------------------------------------------------------- word safety


def test_a_run_inside_a_wider_word_is_not_folded():
    """`mrs_V-A-N-C-E` is ONE word to the splitter -- `_WORD_RE` joins on `_` --
    and the run inside it is not. Folding it would need a split the model was
    never trained on, so it is refused. The real restatement beside it proves
    the refusal is not vacuous."""
    (words, at), _ = fold("Spelled mrs.V-A-N-C-E and the decoy mrs_V-A-N-C-E.")
    assert [words[i].text for i in at] == ["VANCE"]
    assert any(w.text == "mrs_V-A-N-C-E" for w in words)


def test_a_folded_word_keeps_the_offsets_the_splitter_gave_it():
    """The whole safety argument in one assertion: the fold rewrites `text` and
    nothing else, so a span the model returns still means the characters it
    would have meant before."""
    text = "Her maiden name was Highsmith. H-I-G-H-S-M-I-T-H."
    (words, at), norm = fold(text)
    (word,) = [words[i] for i in at]
    assert word.text == "HIGHSMITH"
    assert norm.text[word.start:word.end] == "H-I-G-H-S-M-I-T-H"


def test_no_folded_word_contains_whitespace():
    """One folded word must be one word to the model too. The replacement is
    letters only, so this holds structurally -- pinned because the splitter
    parity it protects is invisible from anywhere else."""
    rng = random.Random(20260728)
    for _ in range(20_000):
        text = "".join(
            rng.choice(["a-b-c", "E-L-E-A-N-O-R", " ", "\n", "x", "H.I.G.H", ".", "-"])
            for _ in range(rng.randint(1, 8))
        )
        (words, at), _ = fold(text)
        for i in at:
            assert not re.search(r"\s", words[i].text), repr(text)


def test_folding_keeps_the_word_list_ordered_and_disjoint():
    rng = random.Random(20260729)
    pieces = [
        "Eleanor Vance", "E-L-E-A-N-O-R", "V-A-N-C-E", "H.I.G.H.S.M.I.T.H",
        "mrs_V-A-N-C-E", "Coca-Cola", "T-Mobile", " ", "\n", ".", "-", "café",
        "That's ", "3782... 822463... 10005", "N-O", "E L E A N O R",
    ]
    for _ in range(4_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 10)))
        norm = normalize(text)
        words, at = fold_spelled_runs(split_words(norm.text), norm.text)
        for a, b in pairwise(words):
            assert a.end <= b.start, repr(text)
        for w in words:
            assert 0 <= w.start < w.end <= len(norm.text)
        for i in at:
            assert words[i].text == norm.text[words[i].start:words[i].end].replace(
                "-", ""
            ).replace(".", "")


def test_a_document_with_no_spelled_run_gets_the_list_it_already_had():
    """Identity, not an equal copy: it is what makes the second inference pass
    conditional, and what makes this module provably inert on such a document."""
    norm = normalize("Coca-Cola and a T-Mobile e-mail for Eleanor Vance.")
    words = split_words(norm.text)
    folded, at = fold_spelled_runs(words, norm.text)
    assert folded is words
    assert at == ()


def test_no_corpus_document_has_a_foldable_run(differential_texts):
    """Stronger and cheaper than any differential: the second pass never runs.

    `test_dictation.py` pins that no corpus document is rewritten by the
    dictation view at all; this pins the consequence for the ML path, so if a
    corpus ever grows a spelled run the inertness claim fails loudly rather
    than quietly widening.
    """
    for text in differential_texts:
        norm = normalize(text)
        words = split_words(norm.text)
        assert fold_spelled_runs(words, norm.text)[0] is words, text[:60]


# ------------------------------------------------------------- the cost


@pytest.mark.model
def test_the_second_pass_is_paid_for_only_by_a_document_that_has_a_run():
    """The cost, pinned. A rejoined pass is a second inference over the windows
    that contain a fold -- and over nothing else, ever."""
    from amex_pii_redactor.ml import GlinerOnnxModel

    model = GlinerOnnxModel(RedactorConfig(cores=2))
    calls = []
    inner = model._run_window

    def counting(window, words, norm):
        calls.append(window)
        return inner(window, words, norm)

    model._run_window = counting  # type: ignore[method-assign]
    try:
        model.predict(normalize("Cardmember Eleanor Vance called about her card."))
        plain = len(calls)
        calls.clear()
        model.predict(normalize("Cardmember Eleanor Vance. That's V-A-N-C-E."))
        spelled = len(calls)
    finally:
        model.close()
    assert plain == 1
    assert spelled == 2


@pytest.mark.model
def test_turning_dictation_off_turns_the_rejoined_pass_off_too():
    """One switch, and it is the one whose docstring already says the document
    was dictated."""
    text = "Caller spelled B-A-R-N-A-B-Y for the file."
    cfg = RedactorConfig(cores=2)
    with Redactor(cfg) as on, Redactor(replace(cfg, dictation=False)) as off:
        assert any(f.sde_id == "SDE_55" for f in on.analyze(text))
        assert not any(f.sde_id == "SDE_55" for f in off.analyze(text))


# ------------------------------------------------------------- what it buys

#: Surnames and full names spelled out and stated nowhere else in the document,
#: which is the case the brief says the ML arm exists for: propagation has
#: nothing to propagate from, so the model is the only thing that can find them.
SPELLED_NAMES = [
    "H-I-G-H-S-M-I-T-H", "K-O-W-A-L-C-Z-Y-K", "B-A-R-N-A-B-Y", "V-A-N-C-E",
    "W-H-I-T-F-I-E-L-D", "O-K-O-N-K-W-O", "F-I-T-Z-G-E-R-A-L-D",
    "N-A-K-A-M-U-R-A", "A-N-D-E-R-S-S-O-N", "P-A-T-E-L", "M-A-N-S-O-U-R",
    "D-E-L-A-C-R-O-I-X", "S-C-H-N-E-I-D-E-R", "R-O-S-S-I", "B-R-O-D-Y",
    "C-H-E-N", "M-U-R-P-H-Y", "G-O-N-Z-A-L-E-Z",
    "E-L-E-A-N-O-R V-A-N-C-E", "T-A-R-I-Q M-A-N-S-O-U-R",
    "S-O-P-H-I-A C-H-E-N", "M-A-R-C-U-S B-R-O-D-Y",
    "A-I-S-H-A P-A-T-E-L", "D-A-V-I-D O-K-O-N-K-W-O",
]

NAME_FRAMES = [
    "Caller spelled {} for the file.",
    "The surname is {}, no first name given.",
    "Agent noted the name {} on the account.",
    "For the record the customer is {}.",
    "She gave it as {} on the recorded line.",
]

#: Measured on this tree, through `analyze`, with the pass off and then on:
#:
#:     found 105 -> 120    person-named 39 -> 70    whole span 86 -> 120
#:
#: Floors rather than equalities so an improvement is not a failure -- but note
#: that two of the three are saturated, which is the finding: every one of these
#: names is now found, and every span now covers the whole run.
FOUND_FLOOR = 120
NAMED_FLOOR = 70
FULL_SPAN_FLOOR = 120


@pytest.mark.model
@pytest.mark.slow
def test_a_spelled_name_stated_nowhere_else_is_found_labelled_and_whole():
    """120 documents, one spelled name each and no plain-text copy of it.

    Three separate defects, so three separate numbers. The raw form scores
    105/120 -- but 66 of those are `SOCIAL_MEDIA_PROFILE`, the same firing that
    puts a finding on `Y-E-S` and `T-H-A-N-K-S`, so its recall here is largely a
    blanket rather than a detector.

    `named` reaches 70 and not the 78 the rejoined pass scores on its own: the
    raw pass's `SOCIAL_MEDIA_PROFILE` finding survives beside it and sometimes
    wins overlap resolution on score. That is the price of the pass being
    additive, and it is a mislabel in the audit trail rather than a leak.
    """
    found = named = whole = 0
    with Redactor(RedactorConfig(cores=4)) as r:
        for spelled in SPELLED_NAMES:
            for frame in NAME_FRAMES:
                text = frame.format(spelled)
                at = text.index(spelled)
                hits = [f for f in r.analyze(text)
                        if f.start < at + len(spelled) and f.end > at]
                if not hits:
                    continue
                found += 1
                best = max(hits, key=lambda f: f.score)
                named += best.sde_id in {"SDE_55", "SDE_64"}
                whole += best.start == at and best.end == at + len(spelled)
    assert (found, named, whole) >= (FOUND_FLOOR, NAMED_FLOOR, FULL_SPAN_FLOOR), (
        found, named, whole
    )


@pytest.mark.model
def test_the_rejoined_pass_can_only_add(differential_texts):
    """The property every other rewrite in this library is justified by, and the
    reason this one is a second pass rather than a substitution: scored
    *instead* of the raw form the rejoin loses three surnames in 120.
    """
    dictated = [frame.format(s) for s in SPELLED_NAMES[:6] for frame in NAME_FRAMES[:2]]
    cfg = RedactorConfig(cores=4)
    with Redactor(cfg) as on, Redactor(replace(cfg, dictation=False)) as off:
        for text in list(differential_texts)[:40] + dictated:
            before = {(f.start, f.end) for f in off.analyze(text)}
            covered = [(f.start, f.end) for f in on.analyze(text)]
            for s, e in before:
                assert any(a <= s and e <= b for a, b in covered), text[:60]


# ------------------------------------------------- the acronym that survives

#: Framings of a spelled organization acronym. The first four are the shapes an
#: acronym read aloud actually takes; the last three name the employer relation
#: outright and are the control -- if the model only fired on those, the label
#: would be doing the job the catalog says it does.
_ORG_FRAMES = [
    "Caller spelled F-B-I for the file.",
    "That's F-B-I, confirming for the record.",
    "She said it stands for F-B-I.",
    "Agent noted F-B-I on the file.",
    "He works at the F-B-I.",
    "The F-B-I opened a case on the account.",
    "Employer is the F-B-I per the application.",
]


@pytest.mark.model
def test_a_spelled_acronym_is_not_suppressed_and_lands_on_the_least_wrong_label():
    """`F-B-I` -> EMPLOYER_NAME survives the rejoined pass. Deliberately.

    SDE_49 is *Employer name* in the catalog, not "organization name" -- that
    wording is the model's **prompt**, kept by `scripts/label_sweep.py` because
    every alternative measured worse, and paid for with a raised 0.45 threshold
    in `ML_DEFAULT_THRESHOLDS`. So an organization that is not the data
    subject's employer is a false positive against the element, and the FBI in a
    servicing note usually is one.

    It is not a false positive this change introduces, and suppressing it would
    be suppressing ML on spelled runs -- the one fix the brief rules out,
    because a spelled name never stated in plaintext has nothing for propagation
    to propagate from. What the rejoin does here is *converge the label*:
    measured over these seven framings, the raw form already redacted the same
    five characters in six of them, as PERSON_NAME twice and
    SOCIAL_MEDIA_PROFILE three times. Both are wrong under any reading;
    EMPLOYER_NAME is at least the right kind of thing, and the two framings that
    state the employer relation outright score higher than they did.

    So the assertion is the label, not its absence.
    """
    with Redactor(RedactorConfig(cores=4)) as r:
        got = [
            [(f.sde_id, f.matched_text) for f in r.analyze(text)
             if f.matched_text == "F-B-I"]
            for text in _ORG_FRAMES
        ]
    assert got == [[("SDE_49", "F-B-I")]] * len(_ORG_FRAMES), got


# --------------------------------------------------- what it does NOT buy

SPELLED_NON_PII = [
    "F-B-I", "U-S-A", "A-T-M", "C-O-D", "P-I-N", "S-S-N", "C-V-V", "I-B-A-N",
    "A-M-E-X", "N-A-S-A", "H-T-T-P", "A-S-A-P", "S-C-U-B-A", "L-A-S-E-R",
    "R-S-V-P", "N-A-T-O", "U-N-E-S-C-O", "C-A-P-T-C-H-A", "A-C-H", "F-I-C-O",
    "W-H-O", "I-R-S", "D-M-V", "E-T-A", "C-E-O", "F-A-Q", "P-D-F", "U-R-L",
    "T-H-A-N-K-S", "C-O-R-R-E-C-T", "Y-E-S", "N-O-P-E", "B-E-A-G-L-E",
    "S-P-R-I-N-G-F-I-E-L-D", "E-X-A-M-P-L-E", "M-A-R-C-H", "A-U-G-U-S-T",
]

CARRIERS = [
    "Cardmember Eleanor Vance, card 378282246310005, ssn 123-45-6789.",
    "Marcus Whitfield called from 555-019-2831 about account 987201938210.",
    "Her maiden name was Highsmith. Email eleanor.vance@example.com.",
    "Sophia Helena Chen, DL-56473829-WA, IBAN US89BARC20000098765432.",
    'The temporary password is "Tr0p1cal#2026!" and the PIN is 4920.',
]

TEMPLATES = [
    "{carrier} She said it stands for {a}.",
    "{carrier} Spelled {a}, and that's all.",
    "{a}. {carrier}",
    "{carrier}\nAgent noted {a} on the file.",
]

#: The hole this change does **not** close, pinned as a number so nobody reads
#: the module docstring and concludes it did. Measured on this tree at 492 of
#: 740, against 436 before the rejoined pass: an additive pass adds false
#: positives too, and this is how many. The rejoined form scored *instead* of
#: the raw one produces 161 -- which is the whole of why replacing the raw pass
#: is tempting, and `test_the_rejoined_pass_can_only_add` is why it is not done.
ACRONYM_CEILING = 500


@pytest.mark.model
@pytest.mark.slow
def test_the_spelled_acronym_hallucination_is_bounded_and_still_there():
    """740 documents pairing real PII with a spelled non-PII word.

    `test_spelled_restatement.py` measures that *propagation* claims none of
    these. This measures the thing that file's docstring explicitly disclaims:
    the model scores them on its own, and it still does. A ceiling rather than
    an equality, because the point is to notice a regression, not to freeze a
    number nobody should be proud of.
    """
    hit = 0
    with Redactor(RedactorConfig(cores=4)) as r:
        for carrier in CARRIERS:
            for spelled in SPELLED_NON_PII:
                for template in TEMPLATES:
                    text = template.format(carrier=carrier, a=spelled)
                    at = text.index(spelled)
                    hit += any(
                        f.start < at + len(spelled) and f.end > at
                        for f in r.analyze(text)
                    )
    assert hit <= ACRONYM_CEILING, hit


# ------------------------------------------------------------ offset safety


@pytest.mark.model
def test_every_finding_slices_back_to_its_own_text_on_dictated_documents():
    """The invariant a rewritten view would put at risk and this design does
    not: the model reads rejoined words, but a finding's offsets were never
    rewritten at all."""
    rng = random.Random(20260730)
    pieces = [
        "Eleanor Vance", "E-L-E-A-N-O-R", "V-A-N-C-E", "H-I-G-H-S-M-I-T-H",
        "H.I.G.H.S.M.I.T.H", "mrs_V-A-N-C-E", "Coca-Cola", "T-Mobile",
        "That's ", " ... ", ", ", "\n", "café", "ﬁancé", "\u200b", "…",
        "3782... 822463... 10005", "F-B-I", "  ", "'", "-", ".", "N-O",
    ]
    texts = [
        "".join(rng.choice(pieces) for _ in range(rng.randint(1, 8)))
        for _ in range(120)
    ]
    with Redactor(RedactorConfig(cores=4)) as r:
        for text in texts:
            for f in r.analyze(text):
                assert text[f.start:f.end] == f.matched_text, repr(text)
                assert 0 <= f.start < f.end <= len(text)


@pytest.mark.model
def test_a_spelled_name_never_stated_in_plain_text_leaves_no_fragment():
    text = "Caller spelled H-I-G-H-S-M-I-T-H for the file."
    with Redactor(RedactorConfig(cores=2)) as r:
        out = r.redact(text).redacted_text
    for fragment in ("H-I-G-H", "HIGHSMITH", "S-M-I-T-H"):
        assert fragment not in out, out
