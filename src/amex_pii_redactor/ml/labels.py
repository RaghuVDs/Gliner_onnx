"""GLiNER zero-shot label strings and their SDE mapping.

This is the ONLY place free-text model labels exist. Order is irrelevant
here; the runtime label list (and therefore class indices) is built per
config in :class:`GlinerOnnxModel`.
"""
from __future__ import annotations

ML_LABELS: dict[str, str] = {
    "person name": "SDE_55",
    "street address": "SDE_80",
    "organization name": "SDE_49",
    "health information": "SDE_25",
    "biometric identifier": "SDE_13",
    "occupation": "SDE_66",
    "mother's maiden name": "SDE_64",
    "emergency contact": "SDE_46",
    "social media profile": "SDE_77",
    "username": "SDE_85",
    "travel record locator": "SDE_83",
}

# Calibrated on the labeled ML corpus against the UINT8-quantized model:
# generic role words ("Customer") and internal team mentions score just above
# the global 0.30 default for these two labels. User-supplied
# per_label_thresholds always override these.
ML_DEFAULT_THRESHOLDS: dict[str, float] = {
    "SDE_66": 0.40,  # occupation
    "SDE_49": 0.45,  # employer/organization name
}
