"""A masked value restated in dictated form.

    it's <PERSON_NAME>. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E.

Masking a name and printing its spelling in the next clause protects nothing.
The dictation view already rejoins the run; what was missing is a reader for it
that names and passwords could pass, because the three recognizers that read
that view are all validator-gated and none of those SDEs has a validator.

The gate this pass uses instead is **a value some recognizer already
confirmed**, which is why it belongs to propagation and not to detection: it
identifies nothing, so it adds no false-positive surface. The adversarial half
of this file is about proving that claim rather than asserting it — the acronym
sweep is the measurement the gate is supposed to survive, and the offset fuzz is
the leak surface reading a rewritten view opens.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import replace
from itertools import pairwise

import pytest

from amex_pii_redactor import Redactor, RedactorConfig
from amex_pii_redactor.catalog.registry import SDE_REGISTRY
from amex_pii_redactor.normalize import dictate, normalize
from amex_pii_redactor.propagate import restated
from amex_pii_redactor.result import DetectionSource, Finding


def finding(sde_id, start, end, text, score=0.9, source=DetectionSource.ML):
    return Finding(
        sde_id=sde_id,
        mask=SDE_REGISTRY[sde_id].mask,
        start=start,
        end=end,
        score=score,
        source=source,
        matched_text=text,
    )


def view(text: str):
    return dictate(normalize(text))


def restate(text: str, findings, **kw):
    return restated(view(text), findings, **kw)


# ------------------------------------------------------------ the mechanism


def test_a_spelled_restatement_of_a_found_value_is_claimed():
    text = "Her maiden name was Highsmith. H-I-G-H-S-M-I-T-H."
    got = restate(text, [finding("SDE_64", 20, 29, "Highsmith")])
    assert [f.matched_text for f in got] == ["H-I-G-H-S-M-I-T-H"]
    assert got[0].sde_id == "SDE_64"
    assert got[0].source is DetectionSource.PROPAGATED


def test_the_claimed_span_covers_the_separators_as_well():
    """Redacting only the letters would leave `-`-shaped holes and, worse, a
    span that does not match its own `matched_text`."""
    text = "was Highsmith. H-I-G-H-S-M-I-T-H."
    f = restate(text, [finding("SDE_64", 4, 13, "Highsmith")])[0]
    assert text[f.start:f.end] == f.matched_text == "H-I-G-H-S-M-I-T-H"


def test_a_word_of_a_multi_word_name_is_claimed_when_spelled():
    """`V-A-N-C-E` restates half of `Eleanor Vance`, which never appears alone."""
    text = "it's Eleanor Vance. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E."
    got = restate(text, [finding("SDE_55", 5, 18, "Eleanor Vance")])
    assert [f.matched_text for f in got] == ["E-L-E-A-N-O-R", "V-A-N-C-E"]


def test_case_is_ignored_because_people_spell_in_capitals():
    text = "call Barnaby then B-A-R-N-A-B-Y then b-a-r-n-a-b-y"
    got = restate(text, [finding("SDE_64", 5, 12, "Barnaby")])
    assert [f.matched_text for f in got] == ["B-A-R-N-A-B-Y", "b-a-r-n-a-b-y"]


def test_a_dotted_spelling_is_the_same_construct():
    text = "was Highsmith. H.I.G.H.S.M.I.T.H."
    got = restate(text, [finding("SDE_64", 4, 13, "Highsmith")])
    assert [f.matched_text for f in got] == ["H.I.G.H.S.M.I.T.H"]


# ------------------------------------------------------------------- guards


def test_plain_text_is_left_to_the_standard_pass():
    """The bare `Vance` on the same line is a *plain-text* occurrence.

    This pass reads a rewritten view, and everything it claims must be
    something the original does not literally contain — otherwise the looser
    rules it applies (case folding, matching one word of a value) would reach
    plain text through the back door, where they have not been measured.
    `propagate` owns that text under its own stricter rules.
    """
    text = "it's Eleanor Vance. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E."
    got = restate(text, [finding("SDE_55", 5, 18, "Eleanor Vance")])
    assert all(f.matched_text != "Vance" for f in got)
    assert "Vance" not in [f.matched_text for f in got]


def test_nothing_is_claimed_without_a_confirmed_finding():
    """The whole gate, stated as the empty case."""
    assert restate("That's E-L-E-A-N-O-R and V-A-N-C-E.", []) == []


def test_a_spelled_run_that_matches_nothing_found_is_not_claimed():
    text = "Highsmith called. Then someone said F-B-I and N-A-S-A."
    got = restate(text, [finding("SDE_64", 0, 9, "Highsmith")])
    assert got == []


def test_a_value_that_is_not_identity_bearing_does_not_restate():
    """A date of birth is an attribute; two people share a birthday."""
    assert not SDE_REGISTRY["SDE_40"].identity_bearing
    text = "born 1985-04-17, and the ward is W-A-R-D-1985-04-17"
    assert restate(text, [finding("SDE_40", 5, 15, "1985-04-17")]) == []


def test_a_word_of_a_structured_value_is_not_a_name_of_it():
    """`example` is a domain label, not a way of naming the address holder.

    Without this guard, a caller spelling out `E-X-A-M-P-L-E` had it masked as
    an email address — the only false positive the acronym sweep below found
    before `_WORDS_ONLY` landed.
    """
    text = "mail eleanor.vance@example.com. He spelled E-X-A-M-P-L-E slowly."
    got = restate(text, [finding("SDE_45", 5, 30, "eleanor.vance@example.com")])
    assert got == []


def test_a_short_value_is_not_searched_for():
    """`PIN` read aloud is three characters, under MIN_PROPAGATION_LENGTH."""
    text = "codeword Pin here, and P-I-N there"
    assert restate(text, [finding("SDE_55", 9, 12, "Pin")]) == []


def test_an_occurrence_a_detector_already_claimed_is_not_doubled():
    text = "was Highsmith. H-I-G-H-S-M-I-T-H."
    found = [finding("SDE_64", 4, 13, "Highsmith"),
             finding("SDE_64", 15, 32, "H-I-G-H-S-M-I-T-H")]
    assert restate(text, found) == []


def test_a_different_field_name_blocks_a_restatement_too():
    """Ambient context is evidence about an *occurrence*; it still wins."""
    from amex_pii_redactor.recognizers.base import AmbientContext

    text = "Highsmith H-I-G-H-S-M-I-T-H"
    ambient = AmbientContext(bounds=((0, 9), (10, 27)), texts=("surname", "qty"))
    found = [finding("SDE_64", 0, 9, "Highsmith")]
    assert restate(text, found, ambient=ambient) == []


def test_the_shortest_confirming_value_wins_the_label():
    """`Eleanor` is a word of the name and of the spoken address; the name is
    what was spelled, and `<EMAIL_ADDRESS>` over `E-L-E-A-N-O-R` is a wrong
    answer in the audit trail even though the same characters get masked."""
    text = "Eleanor Vance, eleanor.vance@example.com. That's E-L-E-A-N-O-R."
    found = [finding("SDE_55", 0, 13, "Eleanor Vance", score=0.44),
             finding("SDE_45", 15, 40, "eleanor.vance@example.com", score=0.95)]
    got = restate(text, found)
    assert [(f.sde_id, f.matched_text) for f in got] == [("SDE_55", "E-L-E-A-N-O-R")]


def test_a_near_miss_the_view_refuses_is_never_reached():
    """Two single letters is every hyphenated word in the language, so the view
    never rejoins one and this pass never sees a candidate."""
    text = "Coca-Cola, e-mail, T-Mobile, X-Ray, and Cola"
    assert restate(text, [finding("SDE_55", 40, 44, "Cola")]) == []


# ------------------------------------------------- the acronym measurement

#: Acronyms and ordinary words read aloud. The brief names the first four as the
#: obvious false positive of any rule that reads rejoined letters.
SPELLED_NON_PII = [
    "F-B-I", "U-S-A", "A-T-M", "C-O-D", "P-I-N", "S-S-N", "C-V-V", "I-B-A-N",
    "A-M-E-X", "N-A-S-A", "H-T-T-P", "A-S-A-P", "S-C-U-B-A", "L-A-S-E-R",
    "R-S-V-P", "N-A-T-O", "U-N-E-S-C-O", "C-A-P-T-C-H-A", "A-C-H", "F-I-C-O",
    "W-H-O", "I-R-S", "D-M-V", "E-T-A", "C-E-O", "F-A-Q", "P-D-F", "U-R-L",
    "T-H-A-N-K-S", "C-O-R-R-E-C-T", "Y-E-S", "N-O-P-E", "B-E-A-G-L-E",
    "S-P-R-I-N-G-F-I-E-L-D", "E-X-A-M-P-L-E", "M-A-R-C-H", "A-U-G-U-S-T",
]

#: Documents that really do produce findings, so the gate is exercised rather
#: than vacuously satisfied by a document with nothing in it.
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


@pytest.mark.model
def test_no_spelled_acronym_is_ever_restated():
    """740 documents pairing a confirmed finding with a spelled non-PII word.

    Requiring a prior confirmed finding is supposed to make these unreachable.
    This measures it: every one of these documents contains real PII, so the
    pass is live on all of them, and the assertion is that it claims none of the
    spelled runs. It caught one — `E-X-A-M-P-L-E`, via the `example` in a
    confirmed address — which is why `_WORDS_ONLY` exists.

    Note what this deliberately does *not* assert: the model scores 38 of these
    runs as entities on its own, which is a pre-existing precision hole in
    GLiNER on spelled text and not something propagation can be answerable for.
    Only PROPAGATED spans are counted. That hole is now measured in its own
    right — and bounded rather than closed — by
    ``test_spelled_ml.py::test_the_spelled_acronym_hallucination_is_bounded_and_still_there``,
    which counts ML spans over these same 740 documents.
    """
    claimed = []
    with Redactor(RedactorConfig()) as r:
        for carrier in CARRIERS:
            for spelled in SPELLED_NON_PII:
                for template in TEMPLATES:
                    text = template.format(carrier=carrier, a=spelled)
                    at = text.index(spelled)
                    for f in r.analyze(text):
                        if (
                            f.source is DetectionSource.PROPAGATED
                            and f.start < at + len(spelled)
                            and f.end > at
                        ):
                            claimed.append((spelled, f.sde_id, f.matched_text))
    assert claimed == [], sorted(set(claimed))


@pytest.mark.model
def test_the_control_in_that_sweep_is_still_claimed():
    """The sweep above only means something if a real spelling would be caught."""
    text = "Cardmember Eleanor Vance, card 378282246310005. Spelled V-A-N-C-E."
    with Redactor(RedactorConfig()) as r:
        got = [f for f in r.analyze(text) if f.matched_text == "V-A-N-C-E"]
    assert [(f.sde_id, f.source) for f in got] == [
        ("SDE_55", DetectionSource.PROPAGATED)
    ]


# ------------------------------------------------------------- offset safety


def test_every_restated_span_slices_back_to_its_own_text():
    """Offsets are the leak surface: a span that does not match its own
    `matched_text` redacts the wrong characters while appearing to redact."""
    rng = random.Random(20260726)
    pieces = [
        "Eleanor Vance", "E-L-E-A-N-O-R", "V-A-N-C-E", "Highsmith",
        "H-I-G-H-S-M-I-T-H", "Barnaby", "b-a-r-n-a-b-y", "Coca-Cola", "e-mail",
        "That's ", " ... ", ", ", "\n", "café", "ﬁancé", "\u200b", "…",
        "3782... 822463... 10005", "F-B-I", "  ", "'", "-", ".", "T-Mobile",
    ]
    findings = [
        finding("SDE_55", 0, 13, "Eleanor Vance"),
        finding("SDE_64", 0, 9, "Highsmith"),
        finding("SDE_64", 0, 7, "Barnaby"),
    ]
    for _ in range(4000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 12)))
        live = [f for f in findings if text[f.start:f.end] == f.matched_text]
        for f in restate(text, live):
            assert text[f.start:f.end] == f.matched_text, repr(text)
            assert 0 <= f.start < f.end <= len(text)


def test_restated_spans_never_overlap_each_other():
    text = "Vance " + " ".join(["V-A-N-C-E"] * 20)
    got = restate(text, [finding("SDE_55", 0, 5, "Vance")])
    assert len(got) == 20
    for a, b in pairwise(got):
        assert a.end <= b.start


def test_the_whole_pipeline_keeps_the_offset_invariant_on_a_dictated_document():
    text = (
        "Sure, it's Eleanor Vance. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E.\n"
        "Her maiden name was Highsmith. H-I-G-H-S-M-I-T-H.\n"
        "The card number is 3782... 822463... 10005.\n"
    )
    with Redactor(RedactorConfig.pattern_only()) as r:
        for f in r.analyze(text):
            assert text[f.start:f.end] == f.matched_text


# ---------------------------------------------------------- engine plumbing


_LINE = "it's Eleanor Vance. That's E-L-E-A-N-O-R... Vance, V-A-N-C-E."


@pytest.mark.model
def test_the_spelling_of_a_masked_name_does_not_survive_redaction():
    with Redactor(RedactorConfig()) as r:
        out = r.redact(_LINE).redacted_text
    for fragment in ("E-L-E-A-N-O-R", "V-A-N-C-E", "ELEANOR", "Eleanor"):
        assert fragment not in out, out


@pytest.mark.model
def test_turning_propagation_off_turns_this_off_too():
    """One switch, and it is the one whose docstring already says what it does.

    Stated over the finding's *source*, because the redacted text stopped being
    a proxy for it. `ml/spelled.py` scores the rejoined run, so with propagation
    off `E-L-E-A-N-O-R` is masked anyway -- by a detector, not by this pass.
    Asserting that the text survives would be asserting that the ML arm cannot
    find a spelled name, which is the opposite of what that arm is for.

    `V-A-N-C-E` is the half the detector does not reach on this line, so it is
    what makes the assertion non-vacuous in both directions.
    """
    cfg = RedactorConfig()
    with Redactor(cfg) as on, Redactor(replace(cfg, propagate=False)) as off:
        claimed = [
            f.matched_text
            for f in on.analyze(_LINE)
            if f.source is DetectionSource.PROPAGATED
        ]
        assert claimed == ["V-A-N-C-E"]
        assert all(
            f.source is not DetectionSource.PROPAGATED for f in off.analyze(_LINE)
        )
        assert "V-A-N-C-E" in off.redact(_LINE).redacted_text


def test_turning_dictation_off_turns_this_off_too():
    text = "Her maiden name was Highsmith. H-I-G-H-S-M-I-T-H."
    cfg = RedactorConfig.pattern_only()
    with Redactor(cfg) as on, Redactor(replace(cfg, dictation=False)) as off:
        assert "H-I-G-H-S-M-I-T-H" not in on.redact(text).redacted_text
        assert "H-I-G-H-S-M-I-T-H" in off.redact(text).redacted_text


def test_the_dictation_view_is_built_for_propagation_alone():
    """It used to be built only for a recognizer that read it, or for the
    de-obfuscated view derived from it. Propagation is the third reader and the
    only one with no recognizer behind it, so a config with de-obfuscation off
    would otherwise silently lose the restatement pass."""
    from amex_pii_redactor.recognizers import DICTATION_VIEW

    cfg = replace(RedactorConfig.pattern_only(), deobfuscate=False)
    with Redactor(cfg) as r:
        assert DICTATION_VIEW in r._build_views("spelled H-I-G-H-S-M-I-T-H here")


# --------------------------------------------------------------- differential


def test_no_corpus_document_gains_or_loses_a_finding(differential_texts):
    """The corpora contain no spelled run at all — `test_dictation.py` pins
    that — so this pass must be provably inert over every one of them.

    Asked of ``restated`` directly rather than by toggling ``dictation``. That
    switch gates three passes, and `corpus_coverage.jsonl` now carries six
    documents that exercise one of the others (`readback`, whose own
    differential is in `test_readback.py`), so flipping it stopped being a
    measurement of *this* pass. Calling it here is also strictly sharper: the
    findings handed to it include everything propagation already claimed, so it
    is offered more to restate than the engine ever offers it, and it must still
    claim nothing.
    """
    from amex_pii_redactor.recognizers import DICTATION_VIEW

    with Redactor(RedactorConfig.pattern_only()) as r:
        for text in differential_texts:
            view = r._build_views(text).get(DICTATION_VIEW)
            if view is None:
                continue
            claimed = restated(view, r.analyze(text))
            assert claimed == [], (
                f"restatement changed {text[:60]!r}: "
                f"{[f.matched_text for f in claimed]}"
            )


def test_a_restatement_can_only_add_to_what_was_found(differential_texts):
    """Propagation never removes: whatever it claims, the detectors' own spans
    are still in the output."""
    dictated = [
        _LINE,
        "was Highsmith. H-I-G-H-S-M-I-T-H.",
        "mail e-l-e-a-n-o-r dot v-a-n-c-e at example dot c-o-m",
    ]
    cfg = RedactorConfig.pattern_only()
    with Redactor(cfg) as on, Redactor(replace(cfg, propagate=False)) as off:
        for text in list(differential_texts) + dictated:
            before = {(f.start, f.end) for f in off.analyze(text)}
            covered = [(f.start, f.end) for f in on.analyze(text)]
            for s, e in before:
                assert any(a <= s and e <= b for a, b in covered), text[:60]


# --------------------------------------------------------------------- ReDoS


@pytest.mark.slow
@pytest.mark.parametrize(
    "blob",
    [
        "Highsmith " + "H-I-G-H-S-M-I-T-H " * 5_000,
        "Highsmith " + "a-b-c " * 20_000,
        "Highsmith " + "h-i-g-h " * 20_000,
        "Highsmith " + "-" * 200_000,
    ],
)
def test_the_restatement_pass_stays_bounded_on_spelled_spam(blob):
    """One alternation of literals over one view; no nesting, no quantifier of
    this pass's own. Pinned rather than assumed."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        t0 = time.perf_counter()
        r.analyze(blob)
        assert time.perf_counter() - t0 < 20.0, len(blob)


def test_a_found_value_goes_into_the_pattern_escaped():
    """A found value goes straight into a pattern, so it must be escaped.

    The decoy is what makes this mean anything: `mrs_V-A-N-C-E` rejoins to
    `mrs_VANCE`, which an unescaped `mrs.vance` matches through the `.`. The
    real restatement next to it proves the test is not passing by matching
    nothing at all.
    """
    text = "mrs.vance here. Spelled mrs.V-A-N-C-E and the decoy mrs_V-A-N-C-E."
    got = restate(text, [finding("SDE_55", 0, 9, "mrs.vance")])
    assert [f.matched_text for f in got] == ["mrs.V-A-N-C-E"]


def test_the_alternation_is_built_longest_first():
    """A value contains its own words, so both are in the pattern. The whole
    value must claim the larger span, or the two halves would be claimed
    separately and the space between them left in the clear."""
    text = "Eleanor Vance. That's E-L-E-A-N-O-R V-A-N-C-E."
    got = restate(text, [finding("SDE_55", 0, 13, "Eleanor Vance")])
    assert [f.matched_text for f in got] == ["E-L-E-A-N-O-R V-A-N-C-E"]
    assert re.fullmatch(r"[A-Z](-[A-Z])* [A-Z](-[A-Z])*", got[0].matched_text)
