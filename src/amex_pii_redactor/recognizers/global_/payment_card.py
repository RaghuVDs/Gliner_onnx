"""Payment-card recognizers: PAN (Amex / other networks), track data,
expiration date, security code."""
from __future__ import annotations

import re

from ..base import DICTATION_VIEW, STD_VIEW, PatternDef, PatternRecognizer
from ..charset import (
    SEP_RUN,
    SEP_RUN_WIDE,
    canonicalize_digits,
    digit_class,
    digit_class_body,
    head_lookalike,
    lookalikes_of,
    tail_lookalike,
)
from ..validators import (
    amex_pan_shape,
    expiry_plausible,
    is_amex_pan,
    is_amount_list,
    is_other_network_pan,
    luhn,
    other_network_pan_shape,
)

#: Every first digit ``is_amex_pan`` or ``is_other_network_pan`` can accept:
#: Amex 34/37, Visa 4, Mastercard 51-55 and 2221-2720, Discover 6011/65/644-649,
#: JCB 3528-3589. A leading OCR letter has to stand for one of these or the
#: validator rejects the candidate whatever the pattern does, so the tolerant
#: head class is narrowed to ``S`` (5), ``G`` (6) and ``Z`` (2) — 3 and 4 have
#: no lookalike at all, which is why no Amex PAN can begin with a letter.
_PAN_HEAD_LOOKALIKES = lookalikes_of("23456", aggressive=True)


def _pan_candidate(
    aggressive: bool, *, tolerant_edges: bool = False, wide_separators: bool = False
) -> str:
    """13-19 digits with OCR/separator tolerance.

    The lookbehind/lookahead widen to the full (possibly aggressive) digit
    class so a candidate cannot sub-match inside a longer OCR-letter run.

    ``tolerant_edges`` lets a lookalike *letter* be the first or last character,
    under the token-boundary and adjacency rules in ``charset.head_lookalike``
    / ``tail_lookalike``. It is a second pattern rather than a replacement for
    the strict one — see :func:`_pan_patterns` — and it requires *at least one*
    edge to be a letter, so it re-finds none of the strict pattern's matches.
    That is what keeps the second pass nearly free on clean text: on a document
    with no OCR damage it yields nothing, and the per-candidate Luhn check the
    strict pass already paid is not paid again.

    ``wide_separators`` swaps ``SEP_RUN`` for ``SEP_RUN_WIDE`` — a comma, pipe
    or tilde between groups, and a run of four rather than three. Legal here
    and nowhere else in this module because Luhn plus the IIN table is what
    rejects a wrong join; the context-only shape arms keep ``SEP_RUN``.
    """
    d, b = digit_class(aggressive), digit_class_body(aggressive)
    strict_head, strict_tail = rf"(?<![{b}])[0-9]", "[0-9]"
    sep = SEP_RUN_WIDE if wide_separators else SEP_RUN

    def run(head: str, tail: str) -> str:
        return rf"{head}(?:{sep}{d}){{11,17}}{sep}{tail}"

    if not tolerant_edges:
        return rf"{run(strict_head, strict_tail)}(?![{b}])"
    letter_head = head_lookalike(aggressive, letters=_PAN_HEAD_LOOKALIKES)
    letter_tail = tail_lookalike(aggressive)
    return (
        rf"(?:{run(letter_head, rf'(?:{strict_tail}|{letter_tail})')}"
        rf"|{run(strict_head, letter_tail)})(?![{b}])"
    )


def _pan_patterns() -> list[PatternDef]:
    """The strict-edge candidate, then the edge-tolerant one. Order matters.

    Two patterns, not one widened pattern, because a regex that *matches* and
    then fails ``validate`` is not free: ``finditer`` resumes past it, so an
    over-long candidate deletes the valid one inside it rather than merely
    failing. Edge tolerance necessarily admits longer candidates, so on its own
    it trades false negatives for the recall it buys — measured, that is
    exactly what the first attempt did.

    Running the strict pattern as well makes the widening provably additive:
    the first ``PatternDef`` is character-for-character the pattern that shipped
    before, so every span found today is still found at the same score, and the
    tolerant pass can only add. ``PatternRecognizer`` already de-duplicates
    identical original spans across patterns and keeps the higher score, so the
    overlap between the two costs nothing but the scan.

    The third is the wide-separator candidate, added for the same reason and
    kept additive the same way. `3782 -- 822463 -- 10005`, `3782 | 822463 |
    10005` and `3782~822463~10005` all reached the engine as three unrelated
    numbers: the first because ` -- ` is four characters and `SEP_RUN` is
    bounded at three, the other two because the class holds neither character.
    (`3782... 822463... 10005` already worked, through the dictation view; that
    was checked before anything here changed, so this is not a second fix for
    it.) It goes last because it is the widest net, and it is confined to the
    checksum arms because Luhn is what rejects the joins it collects.

    **`3782, 822463, 10005` is reported in the same defect and is not fixed.**
    The comma was implemented, measured and taken out again: in the data that
    contains it most it is a field delimiter, and joining across it merged CSV
    columns that then won the overlap and *deleted* the correct finding — eight
    true positives and eight false positives on `corpus_tabular.jsonl`, one of
    them an SSN reported as SDE_03. See `charset.WIDE_SEPARATOR_CHARS` for the
    numbers and `test_separator_widening.py` for the assertions that keep it
    out.
    """
    return [
        PatternDef(_pan_candidate(aggressive=True), 0.90),
        PatternDef(_pan_candidate(aggressive=True, tolerant_edges=True), 0.90),
        PatternDef(_pan_candidate(aggressive=True, wide_separators=True), 0.90),
    ]


#: The views a checksum-gated numeric recognizer scans. The dictation view
#: rejoins a number a speaker paused in the middle of ("3782... 822463...
#: 10005"), and the standard view is scanned as well -- which is what makes the
#: addition safe rather than a trade. A rewritten view admits longer candidates,
#: and a candidate that fails Luhn is not free: `finditer` resumes past it, so an
#: inflated candidate deletes the valid number inside it. Scanning both views
#: means every span found before is still found at the same score in the
#: standard one, and `PatternRecognizer` de-duplicates the overlap by original
#: span. Same argument as the two-pattern edge tolerance above it.
_NUMERIC_VIEWS = (STD_VIEW, DICTATION_VIEW)


def _pan_digits(match: re.Match[str]) -> str | None:
    """The candidate's digits, or ``None`` if it is not a card number at all.

    Every PAN arm in this module goes through here, checksum-gated and
    context-gated alike, and the amount guard is why it is one function.

    A separator-tolerant run can span a column of money: `4 850.00 / 1 234.56 /
    9 012.34 / 5` is nineteen digits beginning with 4, which is a real Visa
    length and a real BIN. That is not new — the shipped ``SEP_RUN`` already
    matched it, because space, dot and slash were always in the class — and it
    is *worse* on the weak arm than the strong one. The strong arm needs the
    join to pass Luhn, which is a one-in-ten accident; the shape arm needs it to
    **fail** Luhn, which is the other nine. Measured before this guard moved
    here, `Card batch 4 850.00 / 1 234.56 / 9 012.34 / 6 678.90` was reported as
    SDE_03 while the same sentence ending `5 678.90` was not.

    ``wide`` unconditionally: the strict and edge-tolerant patterns cannot match
    a pipe or a tilde, so dropping those characters is a no-op for them and one
    canonicalizer covers every pass.
    """
    raw = match.group()
    if is_amount_list(raw):
        return None
    return canonicalize_digits(raw, aggressive=True, wide=True)


_CARD_CONTEXT = (
    "card", "credit", "debit", "amex", "american express", "visa",
    "mastercard", "discover", "jcb", "pan", "account number", "card number",
    "payment",
)

#: The shape arms' context list, and it is deliberately **not** `_CARD_CONTEXT`.
#: The checksum arms need no context at all, so theirs is a scoring boost and
#: can afford to be broad; the shape arms have nothing but this, so every term
#: has to name a payment card rather than merely appear near one. Three come
#: out:
#:
#: - `payment` — a payment reference, a payment date and a payment amount are
#:   all "payment", and none of them is a card.
#: - `account number` — that is SDE_02's wording, and `BankAccountRecognizer`
#:   already owns a digit run under it. Leaving it here would let a bank
#:   account be reported as a PAN whenever its digits happened to fit a BIN.
#: - bare `credit` / `debit` — "credit posted", "debit memo", "credit balance".
#:   `credit card` and `debit card` are kept, and `card` covers them anyway.
_CARD_SHAPE_CONTEXT = (
    "card", "card number", "card no", "card #", "cardnumber", "pan",
    "credit card", "debit card", "amex", "american express", "visa",
    "mastercard", "discover", "jcb",
)


class AmexPanRecognizer(PatternRecognizer):
    """SDE_01: American Express account number (15 digits, IIN 34/37).

    OCR-aggressive: the Luhn checksum + 34/37 IIN gate rejects false positives
    that the B/S/G/Z/q substitutions might otherwise invite.

    ``share_scan``: this and :class:`OtherPanRecognizer` are one candidate
    grammar split by IIN, so they hold the identical compiled pattern (``re``
    caches it) and used to run it twice over every document. They stay two
    recognizers because they carry different SDE ids, scores and validators —
    and because ``build_recognizers`` filters on ``sde_id``, so a config that
    enables only one must still get only one. Only the pass is shared.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_01",
            _pan_patterns(),
            context_words=_CARD_CONTEXT,
            context_boost=0.10,
            ocr_aggressive=True,
            share_scan=True,
            views=_NUMERIC_VIEWS,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = _pan_digits(match)
        return digits is not None and is_amex_pan(digits)


class OtherPanRecognizer(PatternRecognizer):
    """SDE_03: Visa / Mastercard / Discover / JCB account number.

    OCR-aggressive: gated by Luhn + IIN range.

    Shares its candidate pass with :class:`AmexPanRecognizer`; see there.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_03",
            _pan_patterns(),
            context_words=_CARD_CONTEXT,
            context_boost=0.10,
            ocr_aggressive=True,
            share_scan=True,
            views=_NUMERIC_VIEWS,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = _pan_digits(match)
        return digits is not None and is_other_network_pan(digits)


#: The shape arms' candidate: character-for-character the checksum arms' strict
#: pattern, so ``ScanInput.shared_pass`` recognises the two as one pass and the
#: weak arm costs no scan at all. Deliberately *not* the edge-tolerant variant
#: and deliberately not the dictation view — both exist to recover damage a
#: checksum can then confirm, and neither has anything confirming it here.
_PAN_SHAPE_CANDIDATE = _pan_candidate(aggressive=True)


class _PanShapeRecognizer(PatternRecognizer):
    """A PAN-shaped run that cannot pass Luhn — context required.

    The weak half of a two-arm pair, built exactly like
    :class:`~..bank_intl.IbanShapeRecognizer` and for exactly the same reason:
    **an element gated on a validator alone leaks 100% when the validator says
    no, not partially.** A transcribed PAN with one wrong digit, an OCR slip, a
    keyed-in typo or synthetic test data all produce a number that fails Luhn,
    and fifteen of sixteen correct digits is not anonymous.

    Three things keep the weak arm honest, and each is the counterpart of
    something the IBAN pair carries:

    - **A value guard beyond the shape.** ``amex_pan_shape`` /
      ``other_network_pan_shape`` are the strong arms' own IIN-and-length test,
      called through the same function rather than copied, so the two arms
      cannot drift apart. They reject roughly four of five arbitrary digit runs
      of the right size — the job ``iban_country_exists`` does there.
    - **It rejects anything the checksum arm accepts**, so a candidate has one
      owner and a valid PAN can never be reported at the weak arm's score.
    - **Context is mandatory and the list is narrow** (`_CARD_SHAPE_CONTEXT`).

    Scored 0.45 + 0.40, the same numbers the IBAN shape arm uses: below
    ``pattern_threshold`` on its own so only a context word promotes it, and
    capped at 0.85 so it can never outrank the 0.90 checksum arm.
    """

    def __init__(self, sde_id: str) -> None:
        super().__init__(
            sde_id,
            [PatternDef(_PAN_SHAPE_CANDIDATE, 0.45)],
            context_words=_CARD_SHAPE_CONTEXT,
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
            ocr_aggressive=True,
            share_scan=True,
        )


class AmexPanShapeRecognizer(_PanShapeRecognizer):
    """SDE_01: 15 digits, IIN 34/37, failing Luhn. See :class:`_PanShapeRecognizer`."""

    def __init__(self) -> None:
        super().__init__("SDE_01")

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = _pan_digits(match)
        return digits is not None and amex_pan_shape(digits) and not luhn(digits)


class OtherPanShapeRecognizer(_PanShapeRecognizer):
    """SDE_03: a Visa/MC/Discover/JCB BIN and length, failing Luhn."""

    def __init__(self) -> None:
        super().__init__("SDE_03")

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = _pan_digits(match)
        return digits is not None and other_network_pan_shape(digits) and not luhn(digits)


class TrackDataRecognizer(PatternRecognizer):
    """SDE_12: magstripe track 1 / track 2 data with an embedded valid PAN.

    OCR-aggressive on the embedded PAN digits; gated by the rigid track
    framing plus the embedded-PAN Luhn check.

    Deliberately *not* anchored, despite `%B` and `;` being mandatory: both
    patterns begin with that literal, so the regex engine already prescans for
    it and the whole recognizer costs 0.06 ms per 200 KB. An anchor here would
    add a pass and save nothing. The literal has to be unreachable by the
    prescan — behind an alternation or a lookbehind — for a probe to pay.
    """

    def __init__(self) -> None:
        # Capture the PAN in a named group so validate reads it precisely — the
        # aggressive class contains 'B', which would otherwise let an
        # independent search swallow the track-1 '%B' sentinel into the PAN.
        pan = digit_class(True)
        super().__init__(
            "SDE_12",
            [
                # Track 1: %B<PAN>^NAME^YYMM...
                PatternDef(
                    rf"%B(?P<pan>{pan}{{13,19}})\^[^\^?\n]{{2,26}}\^\d{{4}}[^?\n]{{0,80}}\??",
                    0.95,
                ),
                # Track 2: ;<PAN>=YYMM...
                PatternDef(rf";(?P<pan>{pan}{{13,19}})=\d{{4}}\d{{0,32}}\??", 0.95),
            ],
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group("pan"), aggressive=self.ocr_aggressive)
        return digits is not None and luhn(digits)


class CardExpirationRecognizer(PatternRecognizer):
    """SDE_35: card expiration date (MM/YY, MM/YYYY, MM-YY).

    Base score sits below the default pattern threshold: a bare MM/YY is just
    a date, so a card-ish context word is what promotes it into a finding.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_35",
            [PatternDef(r"(?<![\d/])(0[1-9]|1[0-2])\s*[/\-]\s*(20\d{2}|\d{2})(?![\d/])", 0.40)],
            context_words=(
                "exp", "expiry", "expiration", "expires", "exp date",
                "valid thru", "valid through", "good thru", "good through",
            ) + _CARD_CONTEXT,
            context_boost=0.40,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        return expiry_plausible(int(match.group(1)), int(match.group(2)))


class CardSecurityCodeRecognizer(PatternRecognizer):
    """SDE_36: CVV/CVC (3-4 digits) — meaningless without explicit context."""

    def __init__(self) -> None:
        # Conservative only (O/o/l/I): a CVV is a contiguous 3-4 digit field
        # with no internal separators and no checksum, so no SEP_RUN and no
        # aggressive letters (would over-match near "code").
        #
        # A CVV is always a standalone token, so it must be isolated from
        # word characters AND hyphens on both sides. Without that it matches
        # inside longer tokens that merely sit near the words "security code"
        # -- "550" inside a GUID, "602" inside 602-555-0143 -- and then wins
        # the overlap contest against them on risk.
        #
        # A slash counts as glue for the same reason. `cvv 731, exp 12/2031`
        # had "2031" taken as a second CVV; it outscored the expiry date it
        # sits inside, and resolution trimmed that date down to "12/". Nothing
        # leaked -- the date was still covered -- but the audit trail called a
        # year a security code.
        d = digit_class(False)
        super().__init__(
            "SDE_36",
            [PatternDef(rf"(?<![-\w./]){d}{{3,4}}(?![-\w])(?!\.\d)(?!/\d)", 0.50)],
            context_words=(
                "cvv", "cvc", "cvv2", "cvc2", "cid", "security code",
                "card verification", "verification code", "card code",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(32, 12),
        )


_PARTIAL_TAIL = (
    r"[^\n\d]{0,24}?"
    r"(?:ending in|ends in|last (?:four|4|5)(?: digits)?)"
    r"\s*[:\-]?\s*"
    r"(\d{4,5})(?!\d)"
)

#: The disclosure wording above, spelled out as literals. Every partial-PAN
#: pattern ends in `_PARTIAL_TAIL`, so a document without one of these cannot
#: produce a candidate. Anchoring on the tail rather than on the brand names is
#: what makes this worth doing: "card" is in every second servicing note,
#: "ending in" is not.
PARTIAL_ANCHORS = ("ending in", "ends in", "last four", "last 4", "last 5")


class AmexPartialPanRecognizer(PatternRecognizer):
    """SDE_01: partial Amex PAN disclosures ("Amex ending in 10005").

    A brandless "card ending in NNNN" also lands here: this is an
    Amex-enterprise library and SDE_01/SDE_03 share risk treatment
    (P1, PCI, PAN), so the default only affects the mask label.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_01",
            [
                PatternDef(
                    r"(?<![a-z])(?:amex|american express)(?![a-z])" + _PARTIAL_TAIL,
                    0.85,
                    re.IGNORECASE,
                ),
                PatternDef(
                    r"(?<![a-z])card(?! type)(?![a-z])" + _PARTIAL_TAIL, 0.75, re.IGNORECASE
                ),
            ],
            anchors=PARTIAL_ANCHORS,
            match_group=1,
        )


class OtherPartialPanRecognizer(PatternRecognizer):
    """SDE_03: partial other-network PAN disclosures ("Visa ending in 4242")."""

    def __init__(self) -> None:
        super().__init__(
            "SDE_03",
            [
                PatternDef(
                    r"(?<![a-z])(?:visa|master\s?card|discover|jcb)(?![a-z])(?:\s+card)?"
                    + _PARTIAL_TAIL,
                    0.85,
                    re.IGNORECASE,
                ),
            ],
            anchors=PARTIAL_ANCHORS,
            match_group=1,
        )
