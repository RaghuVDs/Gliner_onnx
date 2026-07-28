"""MaskPolicy rendering: the modes, their guards, and their edge cases.

The adversarial cases here all target one question: can a mask policy be
configured, by accident or on purpose, so that the "redacted" output still
contains the secret? Every path that could answer yes is closed and tested.

The four modes added after ``callable`` — ``partial``, ``hash``, ``encrypt``
and ``surrogate`` — have their own file, ``test_redaction_types.py``, because
each answers that question in a different way and the reasoning is longer than
the tests. ``tests/adversarial/test_mask_echo.py`` is where the attacks live.
What stays here is the shared machinery every mode has to satisfy: pickling,
freezing, per-SDE dispatch, and the whole-output leak check.
"""
from __future__ import annotations

import dataclasses
import pickle

import pytest

from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import (
    DEFAULT_MASK_POLICY,
    MaskMode,
    MaskPolicy,
    build_redacted,
)
from amex_pii_redactor.result import DetectionSource, Finding

TEXT = "Verified SSN 123-45-6789 today."
SSN = Finding(
    sde_id="SDE_11",
    mask="SSN",
    start=13,
    end=24,
    score=0.99,
    source=DetectionSource.PATTERN,
    matched_text="123-45-6789",
)


def finding(**kw) -> Finding:
    base = {
        "sde_id": SSN.sde_id, "mask": SSN.mask, "start": SSN.start,
        "end": SSN.end, "score": SSN.score, "source": SSN.source,
        "matched_text": SSN.matched_text,
    }
    base.update(kw)
    return Finding(**base)  # type: ignore[arg-type]


# ----------------------------------------------------------------- the modes


def test_placeholder_is_the_default():
    assert DEFAULT_MASK_POLICY.mode is MaskMode.PLACEHOLDER
    assert DEFAULT_MASK_POLICY.render(SSN) == "<SSN>"
    assert build_redacted(TEXT, [SSN]) == "Verified SSN <SSN> today."


def test_placeholder_honours_a_custom_template():
    policy = MaskPolicy(template="[[{mask}]]")
    assert policy.render(SSN) == "[[SSN]]"


def test_fixed_ignores_both_the_label_and_the_length():
    policy = MaskPolicy(mode=MaskMode.FIXED, literal="****")
    assert policy.render(SSN) == "****"
    assert build_redacted(TEXT, [SSN]) is not None
    assert build_redacted(TEXT, [SSN], policy) == "Verified SSN **** today."


def test_fill_preserves_the_span_width():
    policy = MaskPolicy(mode=MaskMode.FILL)
    out = build_redacted(TEXT, [SSN], policy)
    assert out == "Verified SSN *********** today."
    assert len(out) == len(TEXT), "column alignment must survive a fill mask"


def test_fill_uses_the_configured_character():
    policy = MaskPolicy(mode=MaskMode.FILL, fill_char="#")
    assert policy.render(SSN) == "#" * 11


def test_fill_is_capped_by_fill_max():
    """A pathological span must not turn into megabytes of output."""
    policy = MaskPolicy(mode=MaskMode.FILL, fill_max=8)
    assert policy.render(finding(start=0, end=1_000_000)) == "*" * 8


def test_fill_of_a_single_character_span():
    policy = MaskPolicy(mode=MaskMode.FILL)
    assert policy.render(finding(start=5, end=6, matched_text="1")) == "*"


# ------------------------------------------------------------- per-SDE rules


def test_per_sde_override_applies_only_to_that_sde():
    policy = MaskPolicy(per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FILL)})
    email = finding(sde_id="SDE_45", mask="EMAIL_ADDRESS")
    assert policy.render(SSN) == "*" * 11
    assert policy.render(email) == "<EMAIL_ADDRESS>"


def test_per_sde_override_is_used_whole_not_merged():
    """The nested policy's own fields win — it is not patched onto the outer one."""
    policy = MaskPolicy(
        fill_char="#",
        per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FILL, fill_char="X")},
    )
    assert policy.render(SSN) == "X" * 11


def test_per_sde_nesting_does_not_recurse_forever():
    inner = MaskPolicy(mode=MaskMode.FIXED, literal="INNER")
    policy = MaskPolicy(per_sde={"SDE_11": inner})
    assert policy.render(SSN) == "INNER"


def test_per_sde_rejects_a_non_policy_value():
    with pytest.raises(ConfigError, match="per_sde"):
        MaskPolicy(per_sde={"SDE_11": "****"})  # type: ignore[dict-item]


# ---------------------------------------------------------------- callables


def upper_label(f: Finding) -> str:
    return f"<<{f.mask.upper()}>>"


def echo_the_secret(f: Finding) -> str:
    return f"redacted:{f.matched_text}"


def returns_an_int(f: Finding) -> int:  # type: ignore[return-value]
    return 42


NOT_CALLABLE = "just a string"


def test_callable_is_resolved_from_an_import_string():
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:upper_label")
    assert policy.render(SSN) == "<<SSN>>"


def test_callable_that_echoes_the_match_is_rejected():
    """The one way a mask function can defeat redaction outright."""
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:echo_the_secret")
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(SSN)


def test_callable_returning_a_non_string_is_rejected():
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:returns_an_int")
    with pytest.raises(ConfigError, match="expected str"):
        policy.render(SSN)


def test_callable_mode_requires_a_func():
    with pytest.raises(ConfigError, match="requires func"):
        MaskPolicy(mode=MaskMode.CALLABLE)


@pytest.mark.parametrize(
    "spec",
    ["no_colon", ":name", "module:", "amex_pii_redactor.masking:does_not_exist",
     "amex_pii_redactor.no_such_module:thing"],
)
def test_unresolvable_func_specs_raise_config_error(spec):
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=spec)
    with pytest.raises(ConfigError):
        policy.render(SSN)


def test_func_pointing_at_a_non_callable_is_rejected():
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:NOT_CALLABLE")
    with pytest.raises(ConfigError, match="not callable"):
        policy.render(SSN)


# ---------------------------------------------------------------- validation


def test_template_must_contain_the_mask_field():
    with pytest.raises(ConfigError, match=r"\{mask\}"):
        MaskPolicy(template="REDACTED")


@pytest.mark.parametrize("char", ["", "**", "ab"])
def test_fill_char_must_be_exactly_one_character(char):
    with pytest.raises(ConfigError, match="fill_char"):
        MaskPolicy(fill_char=char)


@pytest.mark.parametrize("value", [0, -1])
def test_fill_max_must_be_positive(value):
    with pytest.raises(ConfigError, match="fill_max"):
        MaskPolicy(fill_max=value)


def test_fixed_mode_requires_a_non_empty_literal():
    """An empty literal would delete the span, changing the text silently."""
    with pytest.raises(ConfigError, match="literal"):
        MaskPolicy(mode=MaskMode.FIXED, literal="")


def test_policy_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_MASK_POLICY.template = "{mask}"  # type: ignore[misc]


@pytest.mark.parametrize(
    "policy",
    [
        MaskPolicy(),
        MaskPolicy(mode=MaskMode.FIXED, literal="[X]"),
        MaskPolicy(mode=MaskMode.FILL, fill_char="#", fill_max=32),
        MaskPolicy(mode=MaskMode.CALLABLE, func="tests.unit.test_masking:upper_label"),
        MaskPolicy(per_sde={"SDE_11": MaskPolicy(mode=MaskMode.FILL)}),
        MaskPolicy(mode=MaskMode.PARTIAL, keep_first=2, keep_last=2),
        MaskPolicy(mode=MaskMode.HASH, salt=b"a salt", hash_length=12),
        MaskPolicy(mode=MaskMode.ENCRYPT, key=b"a key"),
        MaskPolicy(mode=MaskMode.SURROGATE, key=b"a key"),
        MaskPolicy(per_sde={"SDE_36": MaskPolicy(mode=MaskMode.HASH, salt=b"s")}),
    ],
)
def test_every_policy_shape_is_picklable(policy):
    """The pool ships policies to spawned workers; a live callable could not go.

    The secret-carrying shapes are here for a second reason: bytes pickle, an
    environment variable *name* pickles, and nothing else on this dataclass is
    allowed to be the thing that only fails at spawn time.
    """
    assert pickle.loads(pickle.dumps(policy)) == policy


# ------------------------------------------------------------- build_redacted


def test_build_redacted_accepts_a_bare_template_string():
    assert build_redacted(TEXT, [SSN], "{{{mask}}}") == "Verified SSN {SSN} today."


def test_no_findings_returns_the_original_object():
    assert build_redacted(TEXT, []) is TEXT


def test_empty_text_and_no_findings():
    assert build_redacted("", []) == ""


def test_multiple_findings_in_order():
    a = finding(start=0, end=4, matched_text="Veri")
    b = finding(start=25, end=30, mask="OTHER", matched_text="today")
    out = build_redacted(TEXT, [a, b])
    assert out == "<SSN>fied SSN 123-45-6789 <OTHER>."


def test_adjacent_findings_leave_nothing_between_them():
    a = finding(start=13, end=19, matched_text="123-45")
    b = finding(start=19, end=24, mask="OTHER", matched_text="-6789")
    assert build_redacted(TEXT, [a, b]) == "Verified SSN <SSN><OTHER> today."


def test_finding_at_the_very_end_of_the_text():
    f = finding(start=len(TEXT) - 6, end=len(TEXT), matched_text="today.")
    assert build_redacted(TEXT, [f]) == "Verified SSN 123-45-6789 <SSN>"


def test_finding_covering_the_whole_text():
    f = finding(start=0, end=len(TEXT), matched_text=TEXT)
    assert build_redacted(TEXT, [f]) == "<SSN>"


def test_out_of_order_findings_are_rejected():
    """Silently mis-joining would emit the secret between the two masks."""
    a = finding(start=13, end=24)
    b = finding(start=0, end=4, matched_text="Veri")
    with pytest.raises(ValueError, match="non-overlapping"):
        build_redacted(TEXT, [a, b])


def test_overlapping_findings_are_rejected():
    a = finding(start=13, end=24)
    b = finding(start=20, end=28, matched_text="6789 to")
    with pytest.raises(ValueError, match="non-overlapping"):
        build_redacted(TEXT, [a, b])


@pytest.mark.parametrize(
    "policy",
    [
        MaskPolicy(),
        MaskPolicy(mode=MaskMode.FIXED, literal="[REDACTED]"),
        MaskPolicy(mode=MaskMode.FILL),
        MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:upper_label"),
        MaskPolicy(mode=MaskMode.PARTIAL),
        MaskPolicy(mode=MaskMode.HASH, salt=b"a salt"),
        MaskPolicy(mode=MaskMode.ENCRYPT, key=b"a key"),
        MaskPolicy(mode=MaskMode.SURROGATE, key=b"a key"),
    ],
)
def test_no_mode_ever_leaves_the_secret_in_the_output(policy):
    assert "123-45-6789" not in build_redacted(TEXT, [SSN], policy)


def test_unicode_span_is_masked_by_codepoint_not_byte():
    text = "naïve ✉ 123-45-6789 ✉"
    f = finding(start=8, end=19)
    assert text[8:19] == "123-45-6789"
    assert build_redacted(text, [f]) == "naïve ✉ <SSN> ✉"
    assert build_redacted(text, [f], MaskPolicy(mode=MaskMode.FILL)) == (
        "naïve ✉ *********** ✉"
    )
