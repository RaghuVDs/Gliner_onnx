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
from ...recognizers.validators import aba_checksum, ipv4_valid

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
