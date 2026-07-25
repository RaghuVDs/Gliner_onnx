"""De-obfuscation view: rewrites like ``john (at) gmail (dot) com``.

Consumed ONLY by recognizers that opt into the ``deobf`` view (email in v1).
A false rewrite is harmless unless it completes a full entity pattern, so the
bracketed rules favor recall; the email recognizer's own grammar provides
precision.

The **bare** ``" at "`` form is the exception, because it is also ordinary
English. Rewriting every one of them costs work on documents that contain no
obfuscated address at all, and — worse — mis-spans the ones that do: in
``reach me at john dot smith at example dot com`` the leftmost rewrite wins and
the domain is left in the clear. So the bare form fires only inside a
plausible email shape: a word before it, a dotted host with an alphabetic TLD
after it, and no *later* ``" at "`` competing for the same address.

Rule order matters and is load-bearing: the dot rules run first so that
``example dot com`` is already ``example.com`` by the time the at-rule looks
for a host to its right.
"""
from __future__ import annotations

import re
from re import Pattern

from .normalizer import NormalizedText

#: A host with at least one label and an alphabetic TLD — what has to sit to
#: the right of a bare " at " for it to be an address rather than a preposition.
#: The trailing guard rejects ``@`` as well as word characters, so
#: ``contact me at john.smith@example.com`` — already a plain address — does not
#: get a second ``@`` spliced in front of it.
_HOST = r"[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}(?![\w@-])"

#: Another " at " immediately after the next token, i.e. this is not the last
#: " at " of the address. `reach me at john.smith at example.com` must rewrite
#: the second one, not the first.
_LATER_AT = r"[\w.+-]+ +at +"

_DEOBF_RULES: tuple[tuple[Pattern[str], str], ...] = (
    # "(dot)" / "[dot]" / " {.} " between word chars -> "."
    (
        re.compile(r"(?<=\w)\s*[(\[{]\s*(?:dot|\.)\s*[)\]}]\s*(?=\w)", re.IGNORECASE),
        ".",
    ),
    (re.compile(r"(?<=\w) +dot +(?=\w)", re.IGNORECASE), "."),
    # "(at)" / "[at]" / "{at}" / "(@)" between word chars -> "@"
    (
        re.compile(r"(?<=\w)\s*[(\[{]\s*(?:at|@)\s*[)\]}]\s*(?=\w)", re.IGNORECASE),
        "@",
    ),
    # bare " at ", only where an address is plausible on both sides
    (
        re.compile(rf"(?<=\w) +at +(?!{_LATER_AT})(?={_HOST})", re.IGNORECASE),
        "@",
    ),
)


def deobfuscate(norm: NormalizedText) -> NormalizedText:
    """Derive the de-obfuscated view from the standard normalized view.

    Returns ``norm`` itself when no rule rewrote anything, so the caller can
    tell a view that adds nothing from one that does.
    """
    return norm.derive(_DEOBF_RULES)
