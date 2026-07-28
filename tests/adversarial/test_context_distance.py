"""Context confidence falls off with distance, and what that can and cannot buy.

`has_context` returned a bool, so a context word one character from a candidate
and one 45 characters away were worth exactly the same boost, and at 46 the
same word was worth nothing. :func:`context_tier` grades the same reach into
near / medium / far.

**The grading is deliberately mild, and the measurement is why.** The score's
only consumer is a threshold, which is itself a step function, so a discount
changes an *outcome* only when it straddles an arm's critical scale
``(threshold - base) / boost``. At the shipped scale no arm's critical scale is
straddled — ``test_no_arm_loses_a_finding_to_the_far_tier`` proves it — so
grading removes no finding at the default threshold and therefore cannot cause
a leak. What it does change is which of two recognizers wins a contested span:
a JSON key `"Account Number"` 32 characters from an SSN used to outbid the SSN
recognizer's own claim on the same digits.

Everything here is a property of `recognizers/context.py`, so it applies to
every context-scored candidate in the project at once. The refusals carry as
much of the design as the recoveries: a steeper discount, a minimum tier and a
longer far reach were each built, measured and rejected, and each has a test
here saying so with the number that rejected it.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import normalize
from amex_pii_redactor.recognizers import build_recognizers
from amex_pii_redactor.recognizers.base import (
    NO_AMBIENT,
    STD_VIEW,
    AmbientContext,
    PatternDef,
    PatternRecognizer,
    ScanInput,
)
from amex_pii_redactor.recognizers.context import (
    BRIDGE_REACH,
    DEFAULT_TIER_EDGES,
    DEFAULT_TIER_SCALE,
    ContextTier,
    compile_context,
    context_distance,
    context_tier,
    has_context,
)
from amex_pii_redactor.result import DetectionSource


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _rec(**kw):
    defaults = {
        "sde_id": "SDE_11",
        "patterns": [PatternDef(r"\b\d{3}-\d{2}-\d{4}\b", 0.40)],
        "context_words": ["ssn", "social security"],
        "context_boost": 0.40,
    }
    defaults.update(kw)
    return PatternRecognizer(**defaults)


def _scan(text: str, ambient: AmbientContext = NO_AMBIENT) -> ScanInput:
    return ScanInput({STD_VIEW: normalize(text)}, ambient)


# ------------------------------------------------------- distance is distance

def test_distance_is_to_the_nearest_edge_not_the_centre():
    """A long value must not read as a distant label.

    `ssn 123-45-6789` and a twenty-character value under the same label are the
    same evidence; a centre-to-centre measure would call the second one twice
    as far away and grade it down for being long.
    """
    matcher = compile_context(["ssn"])
    for value in ("123-45-6789", "1234567890123456789012345678"):
        text = f"ssn {value}"
        view = normalize(text)
        start = text.index(value)
        d = context_distance(view, start, start + len(value), matcher, 48, 24)
        assert d == 1, f"{value!r} measured {d}"


@pytest.mark.parametrize("gap", [1, 5, 12, 13, 27, 28, 29, 45])
def test_distance_counts_the_characters_actually_between(gap):
    text = "ssn" + " " * gap + "123-45-6789"
    view = normalize(text)
    start = 3 + gap
    assert context_distance(view, start, start + 11, compile_context(["ssn"]),
                            48, 24) == gap


def test_the_window_bounds_where_the_word_may_start_not_where_it_may_end():
    """Unchanged from ``has_context``, and stated because grading invites the
    other reading. A 48-character window searches from ``start - 48``, so a
    three-character term is reachable at a gap of 45, not 48. The tiers
    subdivide that reach; they do not reinterpret it.
    """
    matcher = compile_context(["ssn"])
    for gap, reachable in ((45, True), (46, False)):
        text = "ssn" + " " * gap + "123-45-6789"
        view = normalize(text)
        start = 3 + gap
        got = context_distance(view, start, start + 11, matcher, 48, 24)
        assert (got is not None) is reachable
        assert has_context(view, start, start + 11, matcher, 48, 24) is reachable


def test_a_context_word_after_the_value_is_measured_forwards():
    text = "123-45-6789 is the ssn"
    view = normalize(text)
    assert context_distance(view, 0, 11, compile_context(["ssn"]), 48, 24) == 8


def test_the_nearest_of_several_wins_in_both_directions():
    """`search` finds the first match in the window, which going backwards is
    the *furthest* one. Getting this wrong grades a near label as far."""
    matcher = compile_context(["ssn"])
    text = "ssn ................................ ssn 123-45-6789"
    view = normalize(text)
    start = text.index("123-45-6789")
    assert context_distance(view, start, start + 11, matcher, 60, 24) == 1


def test_a_context_word_inside_the_candidate_span_is_zero():
    """A candidate wide enough to contain its own label — a fixed-width cell
    holding `ssn 123-45-6789` — is as near as it is possible to be."""
    matcher = compile_context(["ssn"])
    text = "ssn 123-45-6789"
    view = normalize(text)
    assert context_distance(view, 0, len(text), matcher, 48, 24) == 0
    assert context_tier(view, 0, len(text), matcher, 48, 24) is ContextTier.NEAR


def test_out_of_window_is_none_not_a_large_number():
    text = "ssn" + " " * 100 + "123-45-6789"
    view = normalize(text)
    start = 103
    matcher = compile_context(["ssn"])
    assert context_distance(view, start, start + 11, matcher, 48, 24) is None
    assert context_distance(view, start, start + 11, matcher, 200, 24) == 100


# ------------------------------------------- reach is exactly has_context's

REACH_CASES = [
    "ssn 123-45-6789",
    "ssn          123-45-6789",
    "ssn" + " " * 47 + "123-45-6789",
    "ssn" + " " * 48 + "123-45-6789",
    "ssn" + " " * 49 + "123-45-6789",
    "123-45-6789 ssn",
    "123-45-6789" + " " * 24 + "ssn",
    "123-45-6789" + " " * 25 + "ssn",
    "no context here 123-45-6789 at all",
    "social security is... um... hold on... it's 123-45-6789",
    "social security is. The engineer replaced it, and 123-45-6789",
    "routingNumber is... hold on... one second... it's 123-45-6789",
]


@pytest.mark.parametrize("text", REACH_CASES)
@pytest.mark.parametrize("bridge", [False, True])
def test_reach_is_identical_to_has_context(text, bridge):
    """The two spellings must never disagree about *whether* a word counts.

    ``has_context`` keeps the cheaper short-circuiting ``search`` because the
    negative channel is its only caller; ``context_distance`` must run a
    ``finditer`` to find the *nearest* hit. Two implementations of one reach is
    how a grading bug turns into a silent non-detection, so they are pinned to
    each other rather than separately to their own examples.
    """
    view = normalize(text)
    start = text.index("123-45-6789")
    matcher = compile_context(["ssn", "social security", "routing number"])
    args = (view, start, start + 11, matcher, 48, 24)
    assert has_context(*args, bridge=bridge) == (
        context_distance(*args, bridge=bridge) is not None
    )


def test_a_none_matcher_has_no_distance_and_no_tier():
    view = normalize("ssn 123-45-6789")
    assert context_distance(view, 4, 15, None, 48, 24) is None
    assert context_tier(view, 4, 15, None, 48, 24) is ContextTier.NONE
    assert not has_context(view, 4, 15, None, 48, 24)


# ------------------------------------------------------------------- grading

@pytest.mark.parametrize(
    "gap,tier",
    [
        (1, ContextTier.NEAR), (12, ContextTier.NEAR),
        (13, ContextTier.MEDIUM), (28, ContextTier.MEDIUM),
        (29, ContextTier.FAR), (45, ContextTier.FAR),
        (46, ContextTier.NONE),
    ],
)
def test_the_tier_boundaries(gap, tier):
    text = "ssn" + " " * gap + "123-45-6789"
    view = normalize(text)
    start = 3 + gap
    assert context_tier(view, start, start + 11, compile_context(["ssn"]),
                        48, 24, edges=DEFAULT_TIER_EDGES) is tier


def test_the_boost_falls_off_and_never_rises():
    """The whole defect in one assertion: the same word, three distances."""
    rec = _rec()
    scores = []
    for gap in (1, 20, 40):
        text = "ssn" + " " * gap + "123-45-6789"
        found = rec.analyze(_scan(text))
        assert len(found) == 1
        scores.append(round(found[0].score, 4))
    near, medium, far = scores
    assert near == 0.80          # 0.40 + 1.00 x 0.40
    assert medium == 0.70        # 0.40 + 0.75 x 0.40
    assert far == 0.60           # 0.40 + 0.50 x 0.40
    assert near > medium > far


def test_a_distant_word_still_marks_the_finding_as_context_promoted():
    """The tier grades the score, not the provenance. A far hit is still the
    reason the candidate scored above its base, and the audit trail has to say
    so or the report loses the distinction between shape and evidence."""
    found = _rec().analyze(_scan("ssn" + " " * 40 + "123-45-6789"))
    assert found[0].source is DetectionSource.PATTERN_CONTEXT


def test_grading_never_raises_a_score_above_the_flat_boost():
    """The removal-only property the whole change rests on.

    Every tier multiplier is <= 1.0 and the tiers only subdivide the existing
    window, so no candidate can score higher than it did before grading and no
    candidate can be found that was not found before. That is what bounds the
    blast radius of a change that touches every context-scored candidate.
    """
    rec = _rec()
    flat = rec.context_boost
    for gap in range(1, 46):
        text = "ssn" + " " * gap + "123-45-6789"
        found = rec.analyze(_scan(text))
        assert len(found) == 1, f"gap {gap} lost the candidate entirely"
        assert found[0].score <= 0.40 + flat + 1e-9


def test_no_arm_loses_a_finding_to_the_far_tier():
    """The cost of grading, pinned as a test rather than left to be found.

    A graded boost can only remove a finding when it drops the score below the
    threshold, so for every real arm the far tier has to clear it:
    ``base + far x boost >= pattern_threshold``. At the shipped defaults every
    arm does, which is why grading cannot cause a leak — and the margin on the
    weakest pair is **zero**, not slack. Lower the far scale, or lower a base
    score under 0.35, and this is the test that says which arm broke.
    """
    threshold = RedactorConfig.pattern_only().pattern_threshold
    tight = []
    for rec in build_recognizers(RedactorConfig.pattern_only()):
        if not isinstance(rec, PatternRecognizer) or not rec.context_words:
            continue
        far = rec.context_tier_scale[2] * rec.context_boost
        for pat in rec.patterns:
            margin = round(pat.base_score + far - threshold, 6)
            assert margin >= 0, (
                f"{type(rec).__name__} ({rec.sde_id}) base {pat.base_score} "
                f"+ far {far:.3f} = {pat.base_score + far:.3f} < {threshold}: "
                f"a far context hit would silently stop being a finding"
            )
            if margin == 0:
                tight.append(f"{type(rec).__name__}/{pat.base_score}")
    # The zero-margin arms are known and named; a new one appearing is a design
    # decision that should be made deliberately rather than discovered.
    assert sorted(set(tight)) == [
        "NanpPhoneRecognizer/0.35", "SsnRecognizer/0.35",
    ]


def test_the_scale_must_be_non_increasing():
    """A more distant context word may never be worth more than a nearer one."""
    with pytest.raises(ValueError, match="non-increasing"):
        _rec(context_tier_scale=(1.0, 0.2, 0.9))
    with pytest.raises(ValueError, match="non-increasing"):
        _rec(context_tier_scale=(1.5, 1.0, 0.5))
    with pytest.raises(ValueError, match="non-decreasing"):
        _rec(context_tier_edges=(30, 10))
    with pytest.raises(ValueError, match="NONE"):
        _rec(context_min_tier=ContextTier.NONE)


def test_the_tiers_are_configurable_per_recognizer():
    """The defaults are measured, not universal; each arm can override them."""
    steep = _rec(context_tier_edges=(2, 6), context_tier_scale=(1.0, 0.5, 0.0))
    text = "ssn" + " " * 20 + "123-45-6789"
    assert steep.analyze(_scan(text))[0].score == pytest.approx(0.40)
    assert _rec().analyze(_scan(text))[0].score == pytest.approx(0.70)


# ------------------------------------------- the three things not to degrade

BRIDGED = "And my Social Security is... hang on, let me grab my wallet... okay, it's"


def test_a_bridged_hit_grades_near_at_every_reach():
    """A hesitation is not distance, and grading must not quietly say it is.

    The bridge exists because a speaker who stalls has not changed the subject,
    which is exactly the claim that the character count between the label and
    the value carries no information here. Grading a bridged hit by that count
    would re-impose the measure the bridge was built to refuse, and it would do
    it silently: the arms it protects are the shape arms, which have no
    checksum behind them, so the failure is a leak rather than an error.
    """
    matcher = compile_context(["social security"])
    for stall in ("... ", "... um... ", "... hang on... one second... ",
                  BRIDGED[len("And my Social Security"):]):
        text = f"And my Social Security{stall}000-12-3401."
        view = normalize(text)
        start = text.index("000-12-3401")
        raw = context_distance(view, start, start + 11, matcher, 48, 24,
                               bridge=True)
        assert raw is not None and raw >= 0
        assert context_tier(view, start, start + 11, matcher, 48, 24,
                            bridge=True) is ContextTier.NEAR


def test_the_bridged_transcript_keeps_its_full_boost(redactor):
    """End to end, on the transcript the bridge was built for."""
    text = BRIDGED + " 000-12-3401."
    found = [f for f in redactor.analyze(text) if f.sde_id == "SDE_11"]
    assert [text[f.start:f.end] for f in found] == ["000-12-3401"]
    assert "000-12-3401" not in redactor.redact(text).redacted_text


def test_a_bridge_beyond_the_window_still_grades_near():
    """The bridged distance genuinely exceeds every tier edge, so this is the
    case where a distance-graded bridge would collapse."""
    matcher = compile_context(["social security"])
    text = BRIDGED + " 000-12-3401."
    start = text.index("000-12-3401")
    view = normalize(text)
    raw = context_distance(view, start, start + 11, matcher, 48, 24, bridge=True)
    assert raw > 48, f"gap {raw} is inside the ordinary window"
    assert raw > DEFAULT_TIER_EDGES[1], f"gap {raw} is not past the medium edge"
    assert context_tier(view, start, start + 11, matcher, 48, 24,
                        bridge=True) is ContextTier.NEAR


def test_the_bridge_reach_is_unchanged_by_grading():
    """Grading subdivides the window; it must not lengthen the bridge."""
    matcher = compile_context(["social security"])
    text = "social security is" + "." * (48 + BRIDGE_REACH) + " 000-12-3401."
    view = normalize(text)
    start = text.index("000-12-3401")
    assert context_tier(view, start, start + 11, matcher, 48, 24,
                        bridge=True) is ContextTier.NONE


def test_ambient_context_is_near_whatever_the_row_number():
    """A column header labels its whole column; row 1 and row 500 are the same
    evidence. Inventing a distance for it would redact the top of a file and
    leave the bottom in the clear — the failure ambient context exists to fix.
    """
    rec = _rec(context_words=["ssn"])
    body = "".join(f"row{i},123-45-678{i % 10}\n" for i in range(40))
    ambient = AmbientContext(bounds=((0, len(body)),), texts=("ssn",))
    found = rec.analyze(_scan(body, ambient))
    assert len(found) == 40
    assert {round(f.score, 4) for f in found} == {0.80}, "some row lost the boost"
    assert {f.source for f in found} == {DetectionSource.PATTERN_CONTEXT}


def test_ambient_beats_a_far_window_hit_rather_than_losing_to_it():
    """Both channels can fire at once. The column name is the better evidence,
    so the tier is the ambient one, not whichever was consulted first."""
    rec = _rec(context_words=["ssn"])
    text = "ssn" + " " * 40 + "123-45-6789"
    plain = rec.analyze(_scan(text))[0]
    ambient = AmbientContext(bounds=((0, len(text)),), texts=("ssn",))
    withamb = rec.analyze(_scan(text, ambient))[0]
    assert round(plain.score, 4) == 0.60
    assert round(withamb.score, 4) == 0.80


def test_negative_context_stays_binary():
    """A graded suppressor suppresses *less*, and a finding that should have
    been suppressed is the failure that matters. The negative channel keeps
    ``has_context`` and gets no tier at all.
    """
    rec = PatternRecognizer(
        sde_id="SDE_57",
        patterns=[PatternDef(r"\b\d+\.\d+\.\d+\.\d+\b", 0.70)],
        negative_context_words=["version"],
        negative_context_window=(24, 0),
    )
    # The window bounds where `version` may *start*, so a 7-character term in a
    # 24-character window suppresses out to a gap of 17 and no further.
    for gap in (1, 10, 17):
        text = "version" + " " * gap + "10.2.14.3"
        assert rec.analyze(_scan(text)) == [], f"gap {gap} was not suppressed"
    text = "version" + " " * 18 + "10.2.14.3"
    assert len(rec.analyze(_scan(text))) == 1, "suppression must stop with reach"


def test_a_negative_context_word_gets_no_extra_reach_from_grading(redactor):
    text = "The build version... um... hold on... one second... it's 10.20.14.3"
    view = normalize(text)
    matcher = compile_context(["version"])
    start = text.index("10.20")
    assert not has_context(view, start, start + 10, matcher, 24, 0)
    assert [f.sde_id for f in redactor.analyze(text) if f.sde_id == "SDE_57"]


# ---------------------------------------------- what grading does, end to end

def test_a_distant_column_name_no_longer_outbids_the_value_s_own_recognizer():
    """The one document in the corpora that grading actually corrects.

    `corpus_tabular.jsonl` doc 41. `BankAccountRecognizer` is context-required
    on `account number`, the JSON key sits 32 characters from the SSN, and at a
    flat boost it scored 0.85 against `SsnRecognizer`'s 0.75 for the identical
    span — so an SSN was recorded as a bank account. The digits were redacted
    either way; what was wrong was the element it was filed under, which is
    what decides the risk tier in the audit trail.
    """
    text = '{"recordId": 88213, "Account Number": "393471646735", ' \
           '"ss_num": "272-75-3343"}'
    with Redactor(RedactorConfig.pattern_only()) as r:
        found = {text[f.start:f.end]: f.sde_id for f in r.analyze(text)}
    assert found["272-75-3343"] == "SDE_11"
    assert found["393471646735"] == "SDE_02"


def test_the_label_beside_its_value_is_untouched_by_grading(redactor):
    """The control. 93.8 % of context-promoted findings are this shape, and
    every one of them must score exactly what it scored before."""
    for text, sde, value in [
        ("routing number 021000021 for the wire", "SDE_02", "021000021"),
        ("My Social Security is 000-12-3401.", "SDE_11", "000-12-3401"),
        ("cvv: 4821", "SDE_36", "4821"),
    ]:
        found = [f for f in redactor.analyze(text) if f.sde_id == sde]
        assert [text[f.start:f.end] for f in found] == [value], text


@pytest.mark.parametrize(
    "text",
    [
        "The routing number was discussed. The invoice came to 4,850.00",
        "The routing number was discussed. The invoice came to 4850.00 today.",
        "We covered the account number policy. The order quantity was 87421.",
        "Her date of birth was verified. The batch shipped 20260724 items.",
        "The policy number is on file. The invoice came to 3460.24 in total.",
    ],
)
def test_a_context_word_that_belongs_to_another_subject_claims_nothing(
    redactor, text
):
    """The brief's hard negatives, and they were **already clean**.

    Measured before anything changed: the window runs out before the number in
    every one of them, so these are not evidence that distance grading is
    needed — they are evidence that the flat boost's *reach* was already the
    thing holding the line. They are pinned here so that a future widening of
    the window, or a steeper grade that tempts one, turns a test red.
    """
    assert redactor.analyze(text) == []


# --------------------------------------------------- the rejected alternatives

def test_requiring_a_minimum_tier_is_refused_with_its_number():
    """Interaction 4, measured. `context_required` arms have no checksum, so
    demanding a nearer word looks protective — and costs 18 gold findings
    across the corpora to remove 2 false positives, taking `corpus_coverage`
    off its 1.000 lock on SDE_40 and SDE_81 (both 1.000 -> 0.957) and
    `corpus_tabular` SDE_02 from 47 true positives to 40.

    The default is therefore FAR, which is exactly today's reach. The knob
    exists, per recognizer, and this test records what it costs.
    """
    assert PatternRecognizer(
        sde_id="SDE_11", patterns=[PatternDef(r"\d{3}-\d{2}-\d{4}", 0.40)],
        context_words=["ssn"],
    ).context_min_tier is ContextTier.FAR

    strict = _rec(context_min_tier=ContextTier.MEDIUM, context_required=True)
    assert strict.analyze(_scan("ssn 123-45-6789"))
    assert strict.analyze(_scan("ssn" + " " * 40 + "123-45-6789")) == []


def test_the_defaults_are_the_measured_ones():
    """A guard on the numbers the report and the docs quote."""
    assert DEFAULT_TIER_EDGES == (12, 28)
    assert DEFAULT_TIER_SCALE == (1.0, 0.75, 0.5)
    rec = _rec()
    assert rec.context_tier_edges == DEFAULT_TIER_EDGES
    assert rec.context_tier_scale == DEFAULT_TIER_SCALE


# ----------------------------------------------------------------------- ReDoS

def test_the_nearest_scan_scales_linearly(assert_scales_linearly):
    """`context_distance` replaced a short-circuiting `search` with a
    `finditer` over the same bounded window. The window is what bounds it, but
    a run of near-matching context prefixes is the shape that would expose a
    quadratic if the bound were ever lost.
    """
    matcher = compile_context(["social security", "account number", "routing"])

    def build(n: int) -> str:
        return "social securit " * (n // 15) + " 123-45-6789"

    def run(payload: str) -> None:
        view = normalize(payload)
        start = payload.index("123-45-6789")
        context_distance(view, start, start + 11, matcher, 48, 24, bridge=True)

    assert_scales_linearly(run, build)


def test_grading_a_whole_document_scales_linearly(assert_scales_linearly):
    """Every candidate in the document is graded, so the per-candidate cost is
    multiplied by the candidate count. Ratio, not wall clock — the box is
    routinely loaded and an absolute budget would report on the runner."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        def build(n: int) -> str:
            return ("account number ssn routing number 123-45-6789 "
                    "021000021 " * (n // 60))

        assert_scales_linearly(lambda p: r.analyze(p), build, base=6_000)
