"""GLiNER zero-shot label strings and their SDE mapping.

This is the ONLY place free-text model labels exist. Order is irrelevant
here; the runtime label list (and therefore class indices) is built per
config in :class:`GlinerOnnxModel`.
"""
from __future__ import annotations

# The prompt label is not documentation -- it is the query, and this model is
# measurably sensitive to its wording.
#
# `"person name"` scored the same names 3-5x lower than `"name"` *and*
# mis-bounded the span, returning `'Eleanor'` where `"name"` returns
# `'Eleanor Vance'`. Switching took the ML regression lock from F1 0.974 to
# 1.000 and every person name in a real call transcript from leaking to
# redacted.
#
# Nor do more labels mean more coverage: mapping *both* wordings to SDE_55 was
# worse than either alone (that lock fell to 0.889), because a zero-shot model
# divides its probability across the labels it is given rather than taking the
# best of them. Read the table in `docs/recognizers.md` before rewording any of
# these, and re-measure -- do not assume a clearer-sounding label is a better
# query.
#
# Every wording below has now been swept by `scripts/label_sweep.py`, which
# holds the other ten fixed and scores the ML corpora plus the negatives corpus
# one candidate at a time. Three changed; eight kept their wording *because the
# alternatives measured worse*, which is a result, not an absence of one. Two
# things that sweep established, both counterintuitive:
#
# - A wording that wins one corpus can lose badly on another. `"profession"`
#   beat `"job title"` on `ml_coverage` (F1 0.857 vs 0.818) and produced 73
#   false positives on the multi-window corpus against 2. Never adopt a wording
#   on one number.
# - Deleting a label is not free either. SDE_83's label contributes *zero* true
#   positives (its pattern recognizer finds all nine) and 12 spurious findings
#   on the negatives corpus, yet removing it made overall precision worse on
#   both ML corpora: the freed probability mass went to the remaining labels,
#   which then over-fired. Subtracting a label adds to the others, exactly as
#   adding one subtracts.
ML_LABELS: dict[str, str] = {
    "name": "SDE_55",
    "street address": "SDE_80",
    "organization name": "SDE_49",
    "health information": "SDE_25",
    "biometric identifier": "SDE_13",
    "job title": "SDE_66",
    "mother's maiden name": "SDE_64",
    "emergency contact": "SDE_46",
    "social media handle": "SDE_77",
    "login name": "SDE_85",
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
