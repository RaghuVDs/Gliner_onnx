"""SDE_36: the CVV length is *not* checked against the brand of the card beside it.

    Amex 3782-822463-10005 with CVV 341.    -> 341  is reported
    Visa 4111-1111-1111-1111 with CVV 3412. -> 3412 is reported

An Amex CID is four digits and every other network's CVV is three, so both of
those are internally inconsistent, and enforcing the rule was considered. It was
implemented as a measurement, measured, and **rejected**. This file is the lock
that keeps it out, because the next reader will have the same idea.

**It is reachable.** ``re.Match.string`` is the whole view, so a ``validate()``
can read the text around its own candidate; the premise that a validator sees
nothing but its match is wrong. The reason not to do it is not access.

**There is no precision to buy.** Measured over the nine pattern corpora (1393
documents), SDE_36 scores 23 true positives, 0 false positives -- precision
1.000. A rule can only remove findings, and every finding is already correct, so
on the measured data every rejection it makes is a true positive destroyed:

    variant                                   rejects   of which TP   of which FP
    brand from a detected PAN within 64 chars       2             2             0
    brand from a brand *word* within 64 chars       4             4             0

Recall 1.000 -> 0.913 and 0.826 respectively. Three shipped assertions break
with it: the two rows below, ``test_the_expiry_survives_the_cvv_beside_it``, and
``test_engine_pattern_only``'s round trip.

**The rule is wrong even where it is cheap.** A candidate only becomes SDE_36
because the document called it a security code -- context is mandatory and the
word list is `cvv`, `cvc`, `cid`, `security code`. A brand disagreement has
three explanations: the code was transcribed wrong, the code belongs to a
different card than the PAN beside it, or the data is synthetic. In the first
two the value is still a live security code, and refusing it publishes a CVV
under a heading that says CVV. That is the failure `docs/recognizers.md` already
names -- "An instrument that fails its checksum leaks whole" -- and the shape
arms exist because this project paid for it once.

**And it cannot be kept honest at this layer.** A validator sees text, not
findings, so it cannot know whether the digits beside it were actually accepted
as a PAN: Luhn may have failed, ``is_amount_list`` may have refused the run, or
the shape arm may have claimed it under a different score. Re-deriving the brand
inside the CVV validator means a second copy of the IIN table that can drift
from ``validators.amex_pan_shape`` -- the exact thing the shape/checksum split
in that module was written to make impossible.

Where it belongs, if anywhere: a post-resolution pass, where every finding is
visible, expressed as a *consistency signal on the audit record* -- never as a
rejection. SDE_36 already scores 0.90 with context, so such a pass has no score
work to do either, which is why none is proposed here.
"""
from __future__ import annotations

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.normalize import normalize
from amex_pii_redactor.recognizers.base import STD_VIEW, ScanInput
from amex_pii_redactor.recognizers.global_ import CardSecurityCodeRecognizer


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.mark.parametrize(
    "text,pan_sde,pan,code",
    [
        # The two cases as reported. Both are kept.
        ("Amex 3782-822463-10005 with CVV 341.", "SDE_01", "3782-822463-10005", "341"),
        ("Visa 4111-1111-1111-1111 with CVV 3412.", "SDE_03",
         "4111-1111-1111-1111", "3412"),
    ],
)
def test_a_security_code_survives_disagreeing_with_the_card_beside_it(
    redactor, text, pan_sde, pan, code
):
    found = {f.sde_id: text[f.start:f.end] for f in redactor.analyze(text)}
    assert found.get(pan_sde) == pan
    assert found.get("SDE_36") == code, (
        "the CVV was dropped. If a brand/length cross-check was added, read this "
        "module's docstring: it removes true positives and publishes a value the "
        "document labelled a security code."
    )


@pytest.mark.parametrize(
    "text,code",
    [
        # The gold corpus rows the rule would have deleted (corpus_coverage).
        ("Amex card 376950794030462, cvv 349, exp 02/27 — read back over the phone.",
         "349"),
        ("Amex card 373547465295110, cvv 731, exp 12/2031 — read back over the phone.",
         "731"),
        # ...and the two the brand-*word* variant would have deleted as well.
        ("cid 643 on the front of the Amex plastic.", "643"),
        ("cid 515 on the front of the Amex plastic.", "515"),
    ],
)
def test_the_gold_entities_a_brand_rule_would_have_deleted(redactor, text, code):
    found = [text[f.start:f.end] for f in redactor.analyze(text) if f.sde_id == "SDE_36"]
    assert found == [code]


def test_a_validator_can_in_fact_see_the_text_around_its_candidate():
    """The premise correction, executable rather than asserted in prose.

    ``re.Match.string`` is the entire normalized view -- ``PatternRecognizer``
    calls ``pattern.finditer(view.text)`` -- so a ``validate()`` *can* read the
    PAN sitting beside its candidate. Access was never the obstacle.

    What is genuinely out of reach is the other recognizers' *findings*: this
    probe can see the digits `3782-822463-10005`, but not that
    ``AmexPanRecognizer`` accepted them, nor at what score, nor whether
    ``is_amount_list`` refused the run. That gap -- text yes, findings no -- is
    what decides that a cross-field rule cannot be kept honest here.
    """
    seen: list[str] = []

    class Probe(CardSecurityCodeRecognizer):
        def validate(self, match):
            seen.append(match.string)
            return True

    text = "Amex 3782-822463-10005 with CVV 341."
    Probe().analyze(ScanInput({STD_VIEW: normalize(text)}))
    assert seen, "the probe never saw a candidate"
    assert "3782-822463-10005" in seen[0]


def test_the_length_rule_itself_is_still_true():
    """Refusing to *enforce* the rule is not the same as believing it is false.

    Recorded so the refusal reads as a decision about where evidence belongs
    rather than as ignorance of how cards are printed.
    """
    amex_cid_digits, other_cvv_digits = 4, 3
    assert amex_cid_digits != other_cvv_digits
