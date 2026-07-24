"""Normalization with exact offset mapping back to the original text."""
from .deobfuscate import deobfuscate
from .normalizer import NormalizedText, normalize

__all__ = ["NormalizedText", "deobfuscate", "normalize"]
