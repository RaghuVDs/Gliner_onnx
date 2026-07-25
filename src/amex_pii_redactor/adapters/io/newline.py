"""Line-ending policy, applied on the way *out*.

Input-side CRLF needs no special handling: `\\r` is not one of the separators
any recognizer tolerates between digit groups (see `recognizers/charset.py`),
so a line ending can never be absorbed into a match. Output-side it does need
a policy, because a byte-exact adapter must not silently rewrite the file's
line endings and a normalizing one must do so consistently.

Translation happens as bytes are written rather than over the finished
document, so a streaming adapter never has to materialize the whole output.
The only subtlety is a `\\r\\n` split across two writes; :class:`NewlineWriter`
holds the trailing `\\r` back until it knows what follows.
"""
from __future__ import annotations

import enum
import re
from collections import Counter
from typing import TextIO

#: Any of the three line endings, longest first so `\r\n` is one match.
_EOL = re.compile(r"\r\n|\r|\n")


class NewlinePolicy(str, enum.Enum):
    """What the output's line endings should be."""

    PRESERVE = "preserve"
    """Write every line ending exactly as it arrived. The only policy
    compatible with a byte-exact fidelity claim."""
    LF = "lf"
    CRLF = "crlf"
    CR = "cr"

    @property
    def terminator(self) -> str | None:
        """The literal this policy writes, or ``None`` for PRESERVE."""
        return {"lf": "\n", "crlf": "\r\n", "cr": "\r"}.get(self.value)


def apply_newline(text: str, policy: NewlinePolicy) -> str:
    """Rewrite every line ending in ``text`` to ``policy``."""
    target = policy.terminator
    if target is None:
        return text
    return _EOL.sub(target, text)


def dominant_newline(text: str, default: str = "\n") -> str:
    """The line ending this text mostly uses.

    A CSV writer has to pick one terminator for the whole file, and picking
    `\\r\\n` (the `csv` module's default) for a file that arrived LF-only is a
    gratuitous whole-file diff.
    """
    counts = Counter(m.group() for m in _EOL.finditer(text))
    if not counts:
        return default
    # Ties go to the longer ending: a file with one `\r\n` and one bare `\n`
    # is far more likely CRLF with a damaged line than the reverse.
    return max(counts, key=lambda eol: (counts[eol], len(eol)))


class NewlineWriter:
    """A text stream wrapper that rewrites line endings as they are written.

    Wraps rather than post-processes so a 1M-row file never needs its whole
    output resident. ``close`` must be called (the driver does): a document
    ending in a bare `\\r` leaves one character buffered.
    """

    def __init__(self, stream: TextIO, policy: NewlinePolicy) -> None:
        self._stream = stream
        self._target = policy.terminator
        self._pending_cr = False

    def write(self, text: str) -> int:
        if self._target is None:
            return self._stream.write(text)
        if self._pending_cr:
            # The previous write ended on `\r`; only now do we know whether it
            # was a lone CR or the first half of a CRLF.
            self._pending_cr = False
            if text.startswith("\n"):
                text = "\r\n" + text[1:]
            else:
                text = "\r" + text
        if text.endswith("\r"):
            self._pending_cr = True
            text = text[:-1]
        return self._stream.write(_EOL.sub(self._target, text))

    def flush(self) -> None:
        self._drain()
        self._stream.flush()

    def close(self) -> None:
        self._drain()

    def _drain(self) -> None:
        if self._pending_cr:
            self._pending_cr = False
            assert self._target is not None
            self._stream.write(self._target)
