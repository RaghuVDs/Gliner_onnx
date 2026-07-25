"""Byte-level plumbing shared by every adapter: decode, newlines, output, caps.

Everything above this package is `str`. That is deliberate — offsets are only
safe if the decode that produced the string was lossless, so the decision is
made once, here, and fails loudly rather than guessing.
"""
from __future__ import annotations

from .encoding import DecodedBytes, decode_bytes, probe_encoding, sniff_bom
from .limits import Limits, check_depth, check_size
from .newline import NewlinePolicy, NewlineWriter, apply_newline, dominant_newline
from .sink import AtomicTextSink, CollectingSink, Sink

__all__ = [
    "AtomicTextSink",
    "CollectingSink",
    "DecodedBytes",
    "Limits",
    "NewlinePolicy",
    "NewlineWriter",
    "Sink",
    "apply_newline",
    "check_depth",
    "check_size",
    "decode_bytes",
    "dominant_newline",
    "probe_encoding",
    "sniff_bom",
]
