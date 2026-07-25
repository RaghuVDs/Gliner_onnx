"""Decoding input bytes, and why a wrong guess here is a leak.

Decode is the boundary of the library: above it everything is `str`, and every
offset the engine produces indexes that string. Offsets are therefore exact
*if and only if* the decode was lossless.

The order is explicit -> BOM -> strict UTF-8 -> `charset-normalizer` (optional
extra) -> fail. What is deliberately missing from that list is a fallback to
latin-1 or to `errors="replace"`. Both always "succeed": latin-1 maps all 256
bytes and `replace` swallows anything left. The result is mojibake, mojibake
breaks every regex, and a document that produces zero findings looks exactly
like a clean one. A :class:`DecodeError` naming the file and the encodings we
tried is the only outcome that cannot be mistaken for a redacted file.
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass

from ...errors import DecodeError
from ..extras import find_module

#: BOM prefixes, longest first — UTF-32-LE's BOM starts with UTF-16-LE's.
_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


@dataclass(frozen=True, slots=True)
class DecodedBytes:
    """A losslessly decoded document and how it was decoded."""

    text: str
    encoding: str
    from_bom: bool = False
    detected: bool = False
    """True when the encoding came from `charset-normalizer` rather than from
    the caller, a BOM, or a strict UTF-8 decode."""


def sniff_bom(data: bytes) -> str | None:
    """The encoding a byte-order mark declares, if there is one."""
    for bom, name in _BOMS:
        if data.startswith(bom):
            return name
    return None


def decode_bytes(
    data: bytes,
    *,
    origin: str,
    encoding: str | None = None,
    errors: str = "strict",
) -> DecodedBytes:
    """Decode ``data``, or raise :class:`DecodeError` naming what was tried.

    ``encoding`` is the caller's explicit choice and wins outright — including
    its ``errors`` policy, because a caller who asks for ``errors="replace"``
    has accepted the consequence. Everything else is strict.
    """
    if encoding is not None:
        try:
            return DecodedBytes(data.decode(encoding, errors), encoding)
        except (UnicodeDecodeError, LookupError) as exc:
            raise DecodeError(
                f"{origin}: cannot decode as {encoding!r}: {exc}"
            ) from exc

    tried: list[str] = []
    bom = sniff_bom(data)
    if bom is not None:
        # A BOM is a declaration, not a hint: if it is present and the body
        # does not decode, the file is damaged and no other guess is credible.
        try:
            return DecodedBytes(data.decode(bom), bom, from_bom=True)
        except UnicodeDecodeError as exc:
            raise DecodeError(
                f"{origin}: byte-order mark declares {bom!r} but the content "
                f"does not decode as it: {exc}"
            ) from exc

    try:
        return DecodedBytes(data.decode("utf-8"), "utf-8")
    except UnicodeDecodeError:
        tried.append("utf-8")

    detected = _detect(data)
    if detected is not None:
        name, text = detected
        return DecodedBytes(text, name, detected=True)
    tried.append(_detector_state())

    raise DecodeError(
        f"{origin}: could not decode losslessly; tried {', '.join(tried)}. "
        f"Pass encoding= explicitly, or install the 'charset' extra "
        f"(pip install 'amex-pii-redactor[charset]') for detection. "
        f"A lossy decode is refused: mojibake produces a zero-finding run "
        f"that is indistinguishable from a clean file."
    )


def probe_encoding(
    head: bytes,
    *,
    origin: str,
    encoding: str | None = None,
) -> str:
    """Choose an encoding from the first bytes of a file we intend to stream.

    Same order as :func:`decode_bytes`, but the sample is a prefix, so a
    multi-byte character straddling its end must not be read as a decode
    failure — an incremental decoder answers "so far, so good" instead.

    The choice is provisional by construction: a bad byte later in the file
    still raises while streaming. That is why the sink is atomic — a decode
    failure at row 900,000 discards the whole partial output rather than
    leaving a half-redacted file in place.
    """
    if encoding is not None:
        return encoding
    bom = sniff_bom(head)
    if bom is not None:
        return bom
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        decoder.decode(head, False)
        return "utf-8"
    except UnicodeDecodeError:
        pass
    detected = _detect(head)
    if detected is not None:
        return detected[0]
    raise DecodeError(
        f"{origin}: could not decode the first {len(head)} bytes losslessly; "
        f"tried utf-8, {_detector_state()}. Pass encoding= explicitly. "
        f"A lossy decode is refused: mojibake produces a zero-finding run "
        f"that looks exactly like a clean file."
    )


def _detector_state() -> str:
    """How to name `charset-normalizer` in an error, present or not."""
    if find_module("charset_normalizer") is None:
        return "charset-normalizer (not installed)"
    return "charset-normalizer"


def _detect(data: bytes) -> tuple[str, str] | None:
    """Best-effort detection via the optional `charset-normalizer` extra."""
    if find_module("charset_normalizer") is None:
        return None
    import charset_normalizer

    best = charset_normalizer.from_bytes(data).best()
    if best is None:
        return None
    name = best.encoding
    try:
        # Re-decode strictly ourselves: the detector's own str is built with
        # its own error policy, and we only accept a lossless result.
        return name, data.decode(name)
    except (UnicodeDecodeError, LookupError):
        return None
