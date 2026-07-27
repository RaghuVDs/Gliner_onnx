"""Differential proof for the mechanical pattern-path shortcuts.

Four changes that must not alter a single finding:

1. the Amex/other-network PAN recognizers share one candidate pass,
2. a single-pattern single-view recognizer drops the ``seen`` dedup dict and
   compares against its previous emission instead,
3. ``_to_findings`` reads a precomputed per-SDE policy instead of recomputing
   threshold, mask and enablement per finding,
4. ``canonicalize_digits`` deletes separators inside its translation table.

Each is checked against a reimplementation of the code it replaced, over every
labeled document and the adversarial set. "It still passes the F1 gates" is not
the same claim: the gates only cover 11 SDEs, and every one of these shortcuts
is reachable from all 32 recognizers.
"""
from __future__ import annotations

import random
import string

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import normalize
from amex_pii_redactor.recognizers.base import (
    STD_VIEW,
    PatternDef,
    PatternRecognizer,
    ScanInput,
)
from amex_pii_redactor.recognizers.charset import (
    AGGRESSIVE_MAP,
    CONSERVATIVE_MAP,
    SEPARATOR_CHARS,
    canonicalize_digits,
)
from amex_pii_redactor.result import DetectionSource


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


def _spans(redactor, text):
    return [
        (f.sde_id, f.start, f.end, round(f.score, 9), f.mask)
        for f in redactor.analyze(text)
    ]


def _assert_same(redactor, texts, before, label):
    for text, was in zip(texts, before):
        assert was == _spans(redactor, text), f"{label} changed the result for {text[:60]!r}"


# ------------------------------------------------------- 1. shared PAN pass


def test_pan_recognizers_hold_the_same_candidate_grammar(redactor):
    """The premise of sharing: same regex sources, same flags, same order.

    The pair carries two patterns each since edge tolerance landed — the strict
    candidate and the edge-tolerant one — so what has to be identical is the
    whole list, not a single regex. Two recognizers with the same grammar in a
    different order would still share correctly, but they would not be the same
    recognizer pair any more, and the memo would silently hold four entries.
    """
    pans = [r for r in redactor._recognizers if type(r).__name__.endswith("PanRecognizer")]
    grammars = {tuple((p.pattern, p.flags) for p in r._compiled) for r in pans if r.share_scan}
    assert len(grammars) == 1, "the shared pass is only sound if the grammar is identical"


def test_shared_pass_is_computed_once_per_view(redactor):
    """One memo entry per distinct pattern, however many recognizers hold it.

    Four sharers now, not two: the two shape arms carry the strict PAN
    candidate character-for-character, which is deliberate — the weak arms cost
    no scan at all because the memo already holds their pass. The assertion is
    therefore about distinct regex sources rather than about the count of
    recognizers, which is what ``shared_pass`` is keyed on anyway.
    """
    scan = ScanInput({STD_VIEW: normalize("card 4111111111111111 amex 378282246310005")})
    sharing = [rec for rec in redactor._recognizers if rec.share_scan]
    assert len(sharing) == 4, "the PAN checksum pair and the PAN shape pair"
    distinct = {(p.pattern, p.flags) for rec in sharing for p in rec._compiled}
    for rec in sharing:
        rec.analyze(scan)
    assert len(scan._passes) == len(distinct), (
        "one memo entry per distinct pattern, and no recognizer may add a second"
    )


def test_sharing_the_pan_pass_changes_nothing(redactor, differential_texts, monkeypatch):
    with_sharing = [_spans(redactor, t) for t in differential_texts]
    for rec in redactor._recognizers:
        monkeypatch.setattr(rec, "share_scan", False)  # the old independent passes
    _assert_same(redactor, differential_texts, with_sharing, "shared PAN pass")


# ------------------------------------------------------- 2. the seen dict


def test_dropping_the_dedup_dict_changes_nothing(redactor, differential_texts, monkeypatch):
    with_shortcut = [_spans(redactor, t) for t in differential_texts]
    for rec in redactor._recognizers:
        monkeypatch.setattr(rec, "_interleaves", True)  # the old unconditional dict
    _assert_same(redactor, differential_texts, with_shortcut, "dedup shortcut")


def test_an_expanding_map_can_still_fold_two_spans_onto_one(monkeypatch):
    """The case the dict existed for, on a single-pattern single-view scanner.

    'ﬁ' normalizes to 'fi', so two normalized matches map to ONE original span.
    The shortcut must collapse them exactly as the dict did — highest score
    wins, one finding out — or it is not a shortcut but a behaviour change.
    """
    rec = PatternRecognizer("SDE_45", [PatternDef(r"[a-z]", 0.6)])
    assert not rec._interleaves
    scan = ScanInput({STD_VIEW: normalize("ﬁ")})
    out = rec.analyze(scan)
    assert [(f.start, f.end) for f in out] == [(0, 1)], "one original span, one finding"

    monkeypatch.setattr(rec, "_interleaves", True)
    assert rec.analyze(scan) == out


def test_multi_pattern_recognizers_keep_the_dict():
    rec = PatternRecognizer("SDE_45", [PatternDef(r"a", 0.6), PatternDef(r"a", 0.9)])
    assert rec._interleaves
    out = rec.analyze(ScanInput({STD_VIEW: normalize("a")}))
    assert len(out) == 1 and out[0].score == pytest.approx(0.9)


# ------------------------------------------------------- 3. _to_findings


def _to_findings_v1(redactor, text, raw):
    """`_to_findings` as it stood before the per-SDE policy was precomputed."""
    cfg = redactor.config
    from amex_pii_redactor.result import Finding

    out = []
    for r in raw:
        threshold = cfg.per_label_thresholds.get(r.sde_id)
        if threshold is None:
            threshold = (
                cfg.ml_threshold
                if r.source is DetectionSource.ML
                else cfg.pattern_threshold
            )
        if r.score < threshold:
            continue
        if not cfg.is_enabled(r.sde_id):
            continue
        out.append(
            Finding(
                sde_id=r.sde_id,
                mask=cfg.mask_for(r.sde_id),
                start=r.start,
                end=r.end,
                score=min(1.0, r.score),
                source=r.source,
                matched_text=text[r.start:r.end],
            )
        )
    return out


@pytest.mark.parametrize(
    "config",
    [
        RedactorConfig.pattern_only(),
        RedactorConfig.pattern_only(enabled_sdes=frozenset({"SDE_11", "SDE_45"})),
        RedactorConfig.pattern_only(per_label_thresholds={"SDE_11": 0.99, "SDE_82": 0.2}),
        RedactorConfig.pattern_only(mask_overrides={"SDE_11": "TAXPAYER"}),
        RedactorConfig.pattern_only(pattern_threshold=0.99),
    ],
    ids=["default", "restricted", "thresholds", "masks", "strict"],
)
def test_precomputed_policy_matches_the_per_finding_lookups(config, differential_texts):
    """Including the configs that make the deleted enablement check tempting."""
    with Redactor(config) as r:
        for text in differential_texts:
            raw = []
            scan = ScanInput(r._build_views(text)) if text else None
            if scan is not None:
                for rec in r._recognizers:
                    raw.extend(rec.analyze(scan))
            assert r._to_findings(text, raw) == _to_findings_v1(r, text, raw)


def test_no_recognizer_can_emit_a_disabled_sde():
    """The premise of deleting the enablement check, stated directly."""
    config = RedactorConfig.pattern_only(enabled_sdes=frozenset({"SDE_11"}))
    with Redactor(config) as r:
        assert {rec.sde_id for rec in r._recognizers} == {"SDE_11"}


# ------------------------------------------------------- 4. canonicalize_digits


def _canonicalize_v1(s: str, *, aggressive: bool = False) -> str | None:
    """The list-comprehension form `canonicalize_digits` replaced."""
    table = str.maketrans(
        {**CONSERVATIVE_MAP, **AGGRESSIVE_MAP} if aggressive else CONSERVATIVE_MAP
    )
    kept = [ch for ch in s if ch not in SEPARATOR_CHARS]
    digits = "".join(kept).translate(table)
    return digits if digits.isdigit() else None


#: Digits, every lookalike, every separator, and the characters a candidate
#: can pick up at its edges — including a fullwidth digit and a zero-width
#: space, which `str.isdigit()` and `str.translate` disagree about.
_ALPHABET = (
    string.digits + "OoIlBSGZq" + "".join(sorted(SEPARATOR_CHARS)) + "aX%^;=+é１\u200b"
)


@pytest.mark.parametrize("aggressive", [False, True])
def test_canonicalize_matches_the_comprehension_form(aggressive):
    rng = random.Random(20260725)
    cases = ["", " ", "-", "0", "O", "l" * 40, string.digits, _ALPHABET]
    cases += [
        "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(1, 24)))
        for _ in range(20_000)
    ]
    for s in cases:
        assert canonicalize_digits(s, aggressive=aggressive) == _canonicalize_v1(
            s, aggressive=aggressive
        ), repr(s)


def test_separators_and_lookalikes_are_disjoint():
    """Folding the two tables into one is only exact while this holds."""
    lookalikes = set(CONSERVATIVE_MAP) | set(AGGRESSIVE_MAP)
    assert not (lookalikes & SEPARATOR_CHARS)
    assert not (set("".join(CONSERVATIVE_MAP.values())) & SEPARATOR_CHARS)


def test_a_separator_only_string_is_not_a_number():
    """`''.isdigit()` is False, so deleting everything must still reject.

    The one place folding the tables could have changed an answer: the old
    form built an empty string by filtering, the new one by translating.
    """
    assert canonicalize_digits(" - . ") is None
    assert canonicalize_digits("") is None
