"""SDE_02: US bank routing (ABA) and account numbers."""
from __future__ import annotations

import re

from ...recognizers.base import (
    DICTATION_VIEW,
    STD_VIEW,
    PatternDef,
    PatternRecognizer,
)
from ...recognizers.charset import (
    DIGIT_CONS,
    SEP_RUN,
    canonicalize_digits,
    digit_class,
    digit_class_body,
    head_lookalike,
    lookalikes_of,
    tail_lookalike,
)
from ...recognizers.validators import aba_checksum, aba_prefix_valid, ipv4_valid

#: ``aba_checksum`` accepts the two-digit prefixes 00-12, 21-32, 61-72 and 80,
#: so a routing number's first digit is one of 0 1 2 3 6 7 8. A leading OCR
#: letter has to stand for one of those, which admits O/o (0), I/l (1), Z (2),
#: G (6) and B (8) and excludes S and q outright.
_ABA_HEAD_LOOKALIKES = lookalikes_of("0123678", aggressive=True)


def _routing_candidate(*, tolerant_edges: bool = False) -> str:
    """9 digits with OCR/separator tolerance, optionally at the edges too.

    The recognizer's own boundary rule — no ``-`` or ``.`` on either side, so a
    dotted version string cannot donate a group — is passed through to the
    lookalike branches as ``guard``; otherwise the tolerant edge would be the
    one way past it.

    ``tolerant_edges`` requires at least one edge to be a letter, for the reason
    given in ``payment_card._pan_candidate``.
    """
    d, b = digit_class(True), digit_class_body(True)
    strict_head, strict_tail = rf"(?<![{b}\-.])[0-9]", "[0-9]"

    def run(head: str, tail: str) -> str:
        return rf"{head}(?:{SEP_RUN}{d}){{7}}{SEP_RUN}{tail}"

    if not tolerant_edges:
        return rf"{run(strict_head, strict_tail)}(?![{b}\-])(?!\.\d)"
    letter_head = head_lookalike(True, letters=_ABA_HEAD_LOOKALIKES, guard=r"\-.")
    letter_tail = tail_lookalike(True, guard=r"\-")
    return (
        rf"(?:{run(letter_head, rf'(?:{strict_tail}|{letter_tail})')}"
        rf"|{run(strict_head, letter_tail)})(?![{b}\-])(?!\.\d)"
    )


class RoutingNumberRecognizer(PatternRecognizer):
    """ABA routing number: 9 digits, checksum-validated.

    OCR-aggressive: the ABA mod-10 checksum + valid-prefix gate rejects the
    false positives the B/S/G/Z/q substitutions invite. Base score sits below
    the default pattern threshold — banking context promotes it.

    Fixes a prior wiring bug: the checksum used to run on the raw matched span,
    so any separator or lookalike broke it; it now canonicalizes first.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            # Strict-edge pattern first, edge-tolerant second, so the widening
            # is additive rather than a trade — see payment_card._pan_patterns
            # for why a single widened pattern loses findings.
            [
                PatternDef(_routing_candidate(), 0.40),
                PatternDef(_routing_candidate(tolerant_edges=True), 0.40),
            ],
            context_words=(
                "routing", "aba", "rtn", "wire", "ach", "swift",
                "bank", "transit number",
            ),
            context_boost=0.50,
            ocr_aggressive=True,
            # Also scans the dictation view, which rejoins a routing number the
            # speaker paused inside. Checksum-gated, which is the condition for
            # reading a rewritten view at all -- see payment_card._NUMERIC_VIEWS.
            views=(STD_VIEW, DICTATION_VIEW),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        return digits is not None and aba_checksum(digits)


#: The shape arm's context list, and it is a third of the checksum arm's.
#: `bank`, `wire`, `ach` and `swift` come out. Every one of them is also
#: `BankAccountRecognizer`'s territory — a nine-digit run beside the word
#: "bank" is an account number at least as readily as a routing number, and
#: that recognizer already claims it under the same SDE id. What is left names
#: this element specifically, which is the whole precision budget a shape arm
#: has.
_ROUTING_SHAPE_CONTEXT = ("routing", "routing number", "aba", "aba number",
                          "rtn", "transit number")


class RoutingNumberShapeRecognizer(PatternRecognizer):
    """Nine digits with a real Federal Reserve prefix, failing the weighted sum.

    The weak half of the routing pair. `RoutingNumberRecognizer` is gated on
    ``aba_checksum`` alone, so `routing number 021000022` — one digit away from
    the Fed's own example — is emitted nowhere at all, and the account it
    identifies leaves the document whole.

    ``aba_prefix_valid`` is the value guard, and it is the strong arm's own
    prefix test called through the same function: 38 of 100 two-digit prefixes
    are assigned, so it rejects roughly three of five arbitrary nine-digit
    runs.

    **Nine unbroken digits, and that is measured rather than tidy.** The strong
    arm tolerates a separator run between every digit because the weighted sum
    re-confirms whatever the run collected; with the checksum gone, that same
    tolerance is the wide net with nothing underneath it — the reason
    ``IbanShapeRecognizer`` drops the grouped pattern. Built with
    ``_routing_candidate()`` first, this arm produced exactly that, twice, on
    the structured corpus:

        Ticket ... ABA 271704847. logged in from 2.12.156.146.
            -> `2.12.156.146` strips to 212156146, prefix 21, SDE_02 at 0.75
        routing number 612588693.\\nEIN 31-8966233
            -> `31-8966233` strips to 318966233, prefix 31, SDE_02 at 0.75

    An IPv4 address reported as a routing number is `BankAccountRecognizer`'s
    documented `10.50.2.11` failure in a second element, and an EIN reported as
    one is a whole other SDE's value under the wrong label. A routing number is
    printed as an unbroken MICR field, so requiring that costs nothing real and
    removes both: every routing miss in ``corpus_ocr_digit`` is contiguous.

    Strict edges and the standard view only. Edge tolerance and the dictation
    view both exist to recover damage a checksum can then re-confirm, and there
    is no checksum here to re-confirm it.

    0.40 + 0.35 = 0.75, capped below the strong arm's 0.40 + 0.50 = 0.90.
    """

    def __init__(self) -> None:
        d, b = digit_class(True), digit_class_body(True)
        super().__init__(
            "SDE_02",
            [PatternDef(rf"(?<![{b}\-.]){d}{{9}}(?![{b}\-])(?!\.\d)", 0.40)],
            context_words=_ROUTING_SHAPE_CONTEXT,
            context_boost=0.35,
            context_required=True,
            ocr_aggressive=True,
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        digits = canonicalize_digits(match.group(), aggressive=self.ocr_aggressive)
        # The checksum arm owns anything it can prove.
        return (
            digits is not None
            and aba_prefix_valid(digits)
            and not aba_checksum(digits)
        )


class BankAccountRecognizer(PatternRecognizer):
    """Bank account number: 6-17 digits, context required.

    Conservative (O/o/l/I only): no checksum, so aggressive letters would
    over-match. Separators (incl. tab/./!) tolerated inside the run.

    Dots are tolerated as group separators, which makes an IPv4 address a
    perfectly good candidate: `10.50.2.11` strips to `1050211`, seven digits,
    inside the 6-17 range. In a sentence like `Bank IBAN is ... IP address
    10.50.2.11` the banking context words are right there, so it fired -- and
    because this element is P1 it then *won* the overlap against the IP
    recognizer. Ten addresses in one call transcript came out labelled
    `BANK_ACCOUNT_NUMBER`. The text was still redacted, but a network address
    recorded as a bank account is tiered under the wrong risk, which is an
    audit failure rather than a cosmetic one.
    """

    def __init__(self) -> None:
        super().__init__(
            "SDE_02",
            [PatternDef(
                rf"(?<![\d\-.])[0-9][{DIGIT_CONS} \t.\-_/\\!]{{4,18}}[0-9](?![\d\-])(?!\.\d)",
                0.45,
            )],
            context_words=(
                "account number", "account #", "acct", "acct no", "acc no",
                "bank account", "checking account", "savings account",
                "checking", "savings", "iban", "deposit account",
            ),
            context_boost=0.40,
            context_required=True,
            context_window=(48, 12),
        )

    def validate(self, match: re.Match[str]) -> bool | float:
        candidate = match.group()
        # A dotted quad is an address, not an account. Dots are tolerated as
        # group separators here, so `10.50.2.11` strips to seven digits and
        # passes the length check -- see the class docstring for what that cost.
        if ipv4_valid(candidate.strip()):
            return False
        digits = canonicalize_digits(candidate, aggressive=False)
        return digits is not None and 6 <= len(digits) <= 17
