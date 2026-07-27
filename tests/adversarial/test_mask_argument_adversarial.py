"""Hostile spellings of `mask=`, and the one that must never be accepted.

`redact_any` now takes a mask and arbitrary keywords, which is a new surface
with a specific danger: a call that *looks* configured, runs, reports success,
and renders the document some other way. Every case here is a spelling
somebody would plausibly write, and each has to end in a `ConfigError` naming
what was wrong rather than in a green run.

The two that matter most are at the bottom. A well-shaped `module:qualname`
that resolves to nothing builds a policy `MaskPolicy` accepts and `render`
refuses — so a document with no findings runs green on a mask that can never
work, and the next document raises. And a keyword swallowed into a policy is
how `output_paths=` writes no file and returns cleanly.
"""
from __future__ import annotations

import io

import pytest

from amex_pii_redactor import RedactorConfig, redact_any
from amex_pii_redactor.adapters.route import build_mask_policy
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import MaskMode, MaskPolicy

SSN = "123-45-6789"
TEXT = f"ssn {SSN}"


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.mark.parametrize(
    "mask",
    [
        "",
        " ",
        "FILL",                 # a mode name is not case-folded
        "ﬁll",                  # a ligature is not an f and an i
        "fill ",                # a trailing space is not whitespace-stripped
        "fil",
        "placeholder,fill",
        "x" * 4096,
        "\x00fill",
    ],
)
def test_a_mode_name_that_is_not_one_is_refused(mask):
    with pytest.raises(ConfigError):
        build_mask_policy(mask)


@pytest.mark.parametrize("mask", [":", "a:", ":b", "::", " : "])
def test_a_half_written_callable_spec_is_refused_at_the_call(mask):
    """`MaskPolicy` accepts these and only `render` refuses them, so a
    zero-finding document would run green on a spec that resolves to nothing."""
    with pytest.raises(ConfigError):
        build_mask_policy(mask)


@pytest.mark.parametrize("mask", [1, 1.0, True, ["fill"], {"mode": "fill"}, object()])
def test_a_mask_that_is_not_a_string_or_a_policy_is_refused_by_type(mask):
    with pytest.raises(ConfigError, match="mask must be"):
        build_mask_policy(mask)


def test_a_mode_name_smuggled_in_as_a_parameter_does_not_win():
    """Two spellings for one setting, and no rule for which wins."""
    with pytest.raises(ConfigError, match="mode="):
        build_mask_policy("fill", {"mode": MaskMode.FIXED})


def test_a_policy_nested_where_a_mode_name_belongs_is_refused():
    with pytest.raises(ConfigError, match="mask must be"):
        build_mask_policy("placeholder", {"per_sde": {"SDE_11": {"mode": "fill"}}})


def test_an_empty_per_sde_is_accepted_because_it_asks_for_nothing():
    """The refusals above are for parameters that would be *ignored*. An empty
    mapping is not ignored, it is satisfied."""
    assert build_mask_policy("fill", {"per_sde": {}}).per_sde == {}


def test_a_keyword_that_belongs_to_redact_any_is_not_absorbed(redactor, tmp_path):
    """`output_paths=` would otherwise become a mask parameter, be ignored,
    write no file, and return a result that reads as success."""
    dst = tmp_path / "out.txt"
    with pytest.raises(ConfigError, match="output_paths="):
        redact_any(redactor, TEXT, mask="fixed", output_paths=str(dst))
    assert not dst.exists()


def test_a_keyword_with_no_mask_at_all_is_not_absorbed(redactor, tmp_path):
    dst = tmp_path / "out.txt"
    with pytest.raises(ConfigError, match="output_paths="):
        redact_any(redactor, TEXT, output_paths=str(dst))
    assert not dst.exists()


def test_the_refusal_fires_on_every_input_type_before_anything_is_read(
    redactor, tmp_path
):
    """A bad mask must not be discovered per-path. Each of the five would
    otherwise reach a different amount of machinery first."""
    src = tmp_path / "in.txt"
    src.write_text(TEXT, encoding="utf-8")
    pd = pytest.importorskip("pandas")
    sources = [src, str(src), TEXT.encode(), io.StringIO(TEXT), TEXT,
               pd.DataFrame({"ssn": [SSN]})]
    for source in sources:
        with pytest.raises(ConfigError, match="'shred'"):
            redact_any(redactor, source, mask="shred")


def test_a_stream_is_not_consumed_by_a_call_that_refuses_the_mask(redactor):
    """A refusal that has already drained the stream cannot be retried."""
    stream = io.StringIO(TEXT)
    with pytest.raises(ConfigError):
        redact_any(redactor, stream, mask="fill", literal="X")
    assert stream.tell() == 0
    assert redact_any(redactor, stream, mask="fill").redacted_text == "ssn " + "*" * 11


def test_a_per_call_mask_cannot_widen_what_was_found(redactor):
    """The mask decides how a span is drawn and nothing else. A policy that
    renders the empty string still leaves the same span replaced."""
    out = redact_any(redactor, TEXT, mask=MaskPolicy(mode=MaskMode.FILL, fill_char="*",
                                                     fill_max=1)).redacted_text
    assert out == "ssn *"
    assert SSN not in out


def test_an_ignored_parameter_is_refused_even_when_it_matches_the_default():
    """`fill_max=4096` *is* the default, so accepting it on `fixed` would
    change nothing and prove nothing — and would teach the caller that the
    parameter applies."""
    with pytest.raises(ConfigError, match="fill_max="):
        build_mask_policy("fixed", {"fill_max": 4096})
