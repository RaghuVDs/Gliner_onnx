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
from collections.abc import Iterator
from re import Pattern

from .normalizer import NormalizedText

#: Brackets any of the bracketed rules must find. Checked with `str.__contains__`
#: rather than a regex: three C substring scans cost 0.09 ms per 200 KB against
#: the 5.7 ms of pattern passes they gate.
_BRACKETS = ("(", "[", "{")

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

#: A dot that was written out rather than typed -- ``" dot "`` or ``(dot)`` /
#: ``[.]`` between word characters. This is the corroboration the bare-" at "
#: rule demands, and it is a pattern rather than a literal because `(dot)` and
#: ` dot ` are the same intent expressed two ways, while a bare `(` is not.
_DOT_OBFUSCATED = re.compile(
    r"(?<=\w)(?: +dot +|\s*[(\[{]\s*(?:dot|\.)\s*[)\]}]\s*)(?=\w)", re.IGNORECASE
)

#: Bare " at " with a plausible address on both sides. Named so `_applicable`
#: can single it out for the corroboration check.
_BARE_AT = re.compile(
    rf"(?<=\w) +at +(?!{_LATER_AT})(?={_HOST})", re.IGNORECASE
)

#: ``(pattern, replacement, required literals)``. At least one of the literals
#: occurs in every match of that pattern, so a document containing none of them
#: cannot be rewritten by that rule and the whole pass over it is skipped.
#: ``" at "`` and ``" dot "`` are exact because the rules spell the separator as
#: ``' '+``, not ``\\s``; and none of the literals carries a character on which
#: ``str.lower`` and ``re.IGNORECASE`` disagree, so searching the lowered view
#: is sound (see ``recognizers.base.compile_anchor`` for where that bites).
_DEOBF_RULES: tuple[tuple[Pattern[str], str, tuple[str, ...]], ...] = (
    # "(dot)" / "[dot]" / " {.} " between word chars -> "."
    (
        re.compile(r"(?<=\w)\s*[(\[{]\s*(?:dot|\.)\s*[)\]}]\s*(?=\w)", re.IGNORECASE),
        ".",
        _BRACKETS,
    ),
    (re.compile(r"(?<=\w) +dot +(?=\w)", re.IGNORECASE), ".", (" dot ",)),
    # "(at)" / "[at]" / "{at}" / "(@)" between word chars -> "@"
    (
        re.compile(r"(?<=\w)\s*[(\[{]\s*(?:at|@)\s*[)\]}]\s*(?=\w)", re.IGNORECASE),
        "@",
        _BRACKETS,
    ),
    # Bare " at ", only where an address is plausible on both sides -- AND only
    # in a document that also spells out " dot " somewhere.
    #
    # Without that second condition the rule cannot tell an obfuscated address
    # from a sentence: `john at example.com` and `posted at instagram.com` are
    # the same shape, and so are `shipped at fedex.com` and
    # `the meeting is at noon.example`. All three of those prose cases were
    # being redacted as email addresses. Someone hiding an address from a
    # scraper hides the dot too; someone writing a sentence does not, so the
    # spelled-out dot is the only signal that separates them.
    #
    # The cost is `john at example.com` with a literal dot and no other
    # obfuscation, which is now missed. That form is genuinely ambiguous --
    # nothing distinguishes it from prose -- and the `@` and ` dot ` variants
    # both still work.
    (_BARE_AT, "@", (" at ",)),
)


def _applicable(norm: NormalizedText) -> Iterator[tuple[Pattern[str], str]]:
    """The rules whose required literal is present, in declaration order."""
    low = norm.text_lower
    corroborated: bool | None = None
    for pattern, repl, literals in _DEOBF_RULES:
        # The literal precheck is a pure optimization: a rule whose literal is
        # absent could not have matched anyway.
        if not any(lit in low for lit in literals):
            continue
        # The corroboration check is not. It deliberately declines to rewrite a
        # bare " at " in a document that shows no other sign of obfuscation,
        # because there is nothing to distinguish that from a preposition.
        if pattern is _BARE_AT:
            if corroborated is None:
                corroborated = has_dot_obfuscation(norm.text)
            if not corroborated:
                continue
        yield pattern, repl


def has_dot_obfuscation(text: str) -> bool:
    """Whether ``text`` spells a dot out rather than typing one.

    The corroboration the bare-" at " rule requires. Someone hiding an address
    from a scraper hides the dot too; someone writing "posted at example.com"
    does not.
    """
    return _DOT_OBFUSCATED.search(text) is not None


def deobfuscate(norm: NormalizedText) -> NormalizedText:
    """Derive the de-obfuscated view from the standard normalized view.

    Returns ``norm`` itself when no rule rewrote anything, so the caller can
    tell a view that adds nothing from one that does.
    """
    return norm.derive(_applicable(norm))
