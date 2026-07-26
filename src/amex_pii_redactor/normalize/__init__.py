"""Normalization with exact offset mapping back to the original text."""
from .deobfuscate import deobfuscate
from .dictation import dictate
from .normalizer import NormalizedText, normalize

__all__ = ["NormalizedText", "deobfuscate", "dictate", "normalize"]
