"""A mask chosen at the call site, on every input and on both seams.

Two things are being pinned here, and the second is the reason for the first.

**Every input type honours an explicit mask, asserted one path at a time.**
`redact_any` takes five kinds of input and they do not share a route: a path
and bytes reach `drive` through `redact_path`/`redact_bytes`, a stream and a
bare string are re-encoded and sent through the byte path, and a frame goes
through `redact_frame`. A policy that reached four of the five would produce a
run that completes, reports success, and renders one input type the way
somebody else chose. Nothing downstream can tell that apart from the redaction
that was asked for, so each path gets its own assertion rather than one
parametrized sweep whose failure would name a case and not a route.

**Omitting the mask changes nothing.** The config policy is still what renders
a call that says nothing about rendering, on all five paths and on both seams
(`Redactor.redact` and `drive`). That is the whole safety argument for making
the policy reachable from the call at all.
"""
from __future__ import annotations

import io
import os
import pickle
import warnings

import pytest

from amex_pii_redactor import RedactorConfig, redact_any
from amex_pii_redactor.adapters import route
from amex_pii_redactor.adapters.options import RedactOptions
from amex_pii_redactor.adapters.route import (
    InputKind,
    build_mask_policy,
    close_default_redactor,
    default_redactor,
)
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import MaskMode, MaskPolicy

SSN = "123-45-6789"
TEXT = f"ssn {SSN}"
CSV = f"name,ssn\nSarah,{SSN}\n"

#: Short, unmistakable, and not a substring of any placeholder token.
MASK = {"mask": "fixed", "literal": "XXX"}


@pytest.fixture(scope="module")
def redactor():
    with Redactor(RedactorConfig.pattern_only()) as r:
        yield r


@pytest.fixture(scope="module")
def filled():
    """A redactor whose *config* asks for a fill, so "config" and "per-call"
    can never be confused for one another in an assertion."""
    cfg = RedactorConfig.pattern_only(mask=MaskPolicy(mode=MaskMode.FILL))
    with Redactor(cfg) as r:
        yield r


def quiet(**kwargs) -> RedactOptions:
    kwargs.setdefault("warn_on_zero_findings", False)
    return RedactOptions(**kwargs)


# ------------------------------------------------- one path at a time: text


def test_text_honours_an_explicit_mask(redactor):
    """A bare `str` is the one input that does not arrive as a document: it is
    encoded here and pushed through `redact_bytes`, so it has its own way to
    lose the policy."""
    assert redact_any(redactor, TEXT, **MASK).redacted_text == "ssn XXX"


def test_text_without_a_mask_is_unchanged(redactor):
    assert redact_any(redactor, TEXT).redacted_text == "ssn <SSN>"


def test_bytes_honour_an_explicit_mask(redactor):
    assert redact_any(redactor, TEXT.encode(), **MASK).redacted_text == "ssn XXX"


def test_bytes_without_a_mask_are_unchanged(redactor):
    assert redact_any(redactor, TEXT.encode()).redacted_text == "ssn <SSN>"


def test_a_path_honours_an_explicit_mask(redactor, tmp_path):
    path = tmp_path / "note.txt"
    path.write_text(TEXT, encoding="utf-8")
    assert redact_any(redactor, path, **MASK).redacted_text == "ssn XXX"


def test_a_path_without_a_mask_is_unchanged(redactor, tmp_path):
    path = tmp_path / "note.txt"
    path.write_text(TEXT, encoding="utf-8")
    assert redact_any(redactor, path).redacted_text == "ssn <SSN>"


def test_a_file_like_object_honours_an_explicit_mask(redactor):
    assert redact_any(redactor, io.StringIO(TEXT), **MASK).redacted_text == "ssn XXX"


def test_a_byte_stream_honours_an_explicit_mask(redactor):
    stream = io.BytesIO(CSV.encode())
    stream.name = "customers.csv"
    result = redact_any(redactor, stream, **MASK)
    assert result.format == "csv"
    assert result.redacted_text == "name,ssn\nSarah,XXX\n"


def test_a_file_like_object_without_a_mask_is_unchanged(redactor):
    assert redact_any(redactor, io.StringIO(TEXT)).redacted_text == "ssn <SSN>"


def test_a_dataframe_honours_an_explicit_mask(redactor):
    """The one path with no sink and no byte form; it reaches `drive` through
    `redact_frame` and shares nothing else with the four above."""
    pd = pytest.importorskip("pandas")
    result = redact_any(redactor, pd.DataFrame({"ssn": [SSN]}), **MASK)
    assert result.redacted_frame.iloc[0, 0] == "XXX"


def test_a_dataframe_without_a_mask_is_unchanged(redactor):
    pd = pytest.importorskip("pandas")
    result = redact_any(redactor, pd.DataFrame({"ssn": [SSN]}))
    assert result.redacted_frame.iloc[0, 0] == "<SSN>"


def test_every_input_kind_has_a_mask_test_of_its_own():
    """A sixth input kind added without a sixth assertion above is the exact
    shape of the bug this file is arranged to prevent."""
    asserted = {"text", "bytes", "path", "stream", "frame"}
    assert {k.value for k in InputKind} - {"auto"} == asserted


def test_an_output_file_is_written_with_the_per_call_mask(redactor, tmp_path):
    """The path that returns nothing to inspect. `collect_output` is off when
    an output path is given, so the file is the only evidence there is."""
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text(CSV, encoding="utf-8")
    redact_any(redactor, src, output_path=dst, **MASK)
    assert dst.read_text(encoding="utf-8") == "name,ssn\nSarah,XXX\n"


def test_an_escaping_adapter_escapes_the_per_call_mask(redactor, tmp_path):
    """HTML escapes the rendered mask and only the mask. A per-call policy has
    to arrive early enough to be escaped like any other — a raw `<` written
    into a text node is a tag, and the rest of the paragraph is inside it."""
    src = tmp_path / "t.html"
    src.write_text(f"<p>ssn {SSN} and more text</p>", encoding="utf-8")
    result = redact_any(redactor, src, mask="fixed", literal="a<b")
    assert result.redacted_text == "<p>ssn a&lt;b and more text</p>"


# ------------------------------------------------------------------ the seam


def test_a_per_call_mask_beats_the_config_on_the_driver_path(filled):
    assert redact_any(filled, TEXT, **MASK).redacted_text == "ssn XXX"


def test_the_config_still_renders_when_the_call_says_nothing(filled):
    assert redact_any(filled, TEXT).redacted_text == "ssn " + "*" * 11


def test_a_per_call_mask_beats_the_config_on_the_engine_path(filled):
    assert filled.redact(TEXT, mask="fixed").redacted_text == "ssn [REDACTED]"
    assert filled.redact(TEXT).redacted_text == "ssn " + "*" * 11


def test_the_engine_path_takes_a_policy_a_mode_name_and_a_func_spec(redactor):
    assert redactor.redact(TEXT, mask=MaskPolicy(mode=MaskMode.FILL)).redacted_text == (
        "ssn " + "*" * 11
    )
    assert redactor.redact(TEXT, mask="fill").redacted_text == "ssn " + "*" * 11
    with pytest.raises(ConfigError, match="'shred'"):
        redactor.redact(TEXT, mask="shred")


def test_the_two_seams_agree_with_each_other(filled):
    """`Redactor.redact` and `drive` read the policy in two different places.
    Two places is how they come to disagree."""
    for mask in (None, "fill", "fixed", MaskPolicy(template="[{mask}]")):
        engine = filled.redact(TEXT, mask=mask).redacted_text
        door = redact_any(filled, TEXT, mask=mask).redacted_text
        assert engine == door, mask


def test_the_option_carries_the_policy_on_its_own(redactor, tmp_path):
    """`RedactOptions(mask=...)` is the seam; `mask=` is sugar over it.

    So the entry points that never grew a `mask=` keyword — `redact_file`,
    `redact_dataframe` — reach it through the object they already take.
    """
    policy = MaskPolicy(mode=MaskMode.FIXED, literal="XXX")
    assert redact_any(redactor, TEXT, options=quiet(mask=policy)).redacted_text == (
        "ssn XXX"
    )
    src = tmp_path / "note.txt"
    src.write_text(TEXT, encoding="utf-8")
    assert redactor.redact_file(src, options=quiet(mask=policy)).redacted_text == (
        "ssn XXX"
    )
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"ssn": [SSN]})
    result = redactor.redact_dataframe(frame, options=quiet(mask=policy))
    assert result.redacted_frame.iloc[0, 0] == "XXX"


def test_naming_the_policy_twice_is_refused_rather_than_resolved(redactor):
    """Whichever lost would be a mask somebody configured and nothing applied."""
    with pytest.raises(ConfigError, match="both name a policy"):
        redact_any(
            redactor,
            TEXT,
            options=quiet(mask=MaskPolicy(mode=MaskMode.FILL)),
            **MASK,
        )


def test_the_option_takes_a_policy_and_not_a_mode_name():
    with pytest.raises(ConfigError, match="must be a MaskPolicy"):
        RedactOptions(mask="fill")


def test_a_per_call_mask_does_not_touch_the_findings(filled):
    """The audit trail must not move when the visible style does."""
    plain = redact_any(filled, TEXT)
    masked = redact_any(filled, TEXT, **MASK)
    assert [f.sde_id for f in plain.findings] == [f.sde_id for f in masked.findings]
    assert [f.mask for f in plain.findings] == [f.mask for f in masked.findings]
    assert plain.report.findings_total == masked.report.findings_total


def test_two_masks_over_one_text_share_one_scan(redactor):
    """Detection runs before rendering and the result cache is keyed on the
    config, so asking for a second style costs no second scan."""
    cfg = RedactorConfig.pattern_only(result_cache=32)
    with Redactor(cfg) as r:
        assert r.redact(TEXT, mask="fill").redacted_text == "ssn " + "*" * 11
        assert (r.cache_stats.hits, r.cache_stats.misses) == (0, 1)
        assert r.redact(TEXT, mask="fixed").redacted_text == "ssn [REDACTED]"
        assert (r.cache_stats.hits, r.cache_stats.misses) == (1, 1)


# ------------------------------------------------------- the refusals, by name


def test_an_unknown_mode_through_the_front_door_names_the_parameter(redactor):
    with pytest.raises(ConfigError, match="'shred'"):
        redact_any(redactor, TEXT, mask="shred")


def test_a_keyword_the_mode_ignores_through_the_front_door(redactor):
    with pytest.raises(ConfigError, match="literal="):
        redact_any(redactor, TEXT, mask="fill", literal="XXX")


def test_a_keyword_with_no_mask_through_the_front_door(redactor):
    with pytest.raises(ConfigError, match="keep_last="):
        redact_any(redactor, TEXT, keep_last=4)


def test_a_misspelled_redact_any_keyword_does_not_become_a_mask_parameter(
    redactor, tmp_path
):
    """`output_paths=` is refused rather than swallowed. A silently absorbed
    keyword here would write no file and report success."""
    with pytest.raises(ConfigError, match="output_paths="):
        redact_any(redactor, TEXT, mask="fixed", output_paths=str(tmp_path / "o.txt"))


def test_the_refusal_happens_before_any_document_is_read(redactor, tmp_path):
    """A bad mask must not cost a 40 GB read first, and must not half-write an
    output file."""
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text(CSV, encoding="utf-8")
    with pytest.raises(ConfigError):
        redact_any(redactor, src, output_path=dst, mask="shred")
    assert not dst.exists()


# ------------------------------------------------------- the optional redactor


@pytest.fixture
def default_is_pattern_only(monkeypatch):
    """Stand a pattern-only Redactor in for the cached default.

    The real default loads the ONNX model on first use; these tests are about
    the plumbing, not the model.
    """
    r = Redactor(RedactorConfig.pattern_only())
    monkeypatch.setattr(route, "_DEFAULT_REDACTOR", r)
    monkeypatch.setattr(route, "_DEFAULT_PID", os.getpid())
    yield r
    r.close()


def test_a_one_liner_needs_no_redactor(default_is_pattern_only):
    assert redact_any(TEXT).redacted_text == "ssn <SSN>"


def test_a_one_liner_takes_a_mask_too(default_is_pattern_only):
    assert redact_any(TEXT, **MASK).redacted_text == "ssn XXX"


def test_the_source_may_be_named(default_is_pattern_only):
    assert redact_any(source=TEXT, **MASK).redacted_text == "ssn XXX"


def test_the_redactor_may_be_named(redactor, default_is_pattern_only):
    assert redact_any(TEXT, redactor=redactor).redacted_text == "ssn <SSN>"


def test_the_pre_0_3_positional_order_still_works(redactor):
    """Every call site in this repository is written this way."""
    assert redact_any(redactor, TEXT).redacted_text == "ssn <SSN>"
    assert redact_any(redactor, TEXT, **MASK).redacted_text == "ssn XXX"


def test_the_method_on_the_redactor_forwards_the_mask(redactor):
    assert redactor.redact_any(TEXT, **MASK).redacted_text == "ssn XXX"
    with pytest.raises(ConfigError, match="literal="):
        redactor.redact_any(TEXT, mask="fill", literal="XXX")


def test_a_redactor_and_nothing_to_redact_is_a_typeerror(redactor):
    with pytest.raises(TypeError, match="nothing to redact"):
        redact_any(redactor)


def test_no_arguments_at_all_is_a_typeerror():
    with pytest.raises(TypeError, match="needs something to redact"):
        redact_any()


def test_two_positional_arguments_that_are_not_redactor_and_source(redactor):
    with pytest.raises(TypeError, match="pre-0.3 order"):
        redact_any(TEXT, TEXT)


def test_a_source_given_twice_is_a_typeerror(redactor):
    with pytest.raises(TypeError, match="source"):
        redact_any(redactor, TEXT, source=TEXT)
    with pytest.raises(TypeError, match="source"):
        redact_any(TEXT, source=TEXT)


def test_a_redactor_given_twice_is_a_typeerror(redactor):
    with pytest.raises(TypeError, match="twice"):
        redact_any(redactor, TEXT, redactor=redactor)


# ----------------------------------------------- the cached default's lifetime


def test_the_default_is_built_once_and_reused():
    """It owns an ONNX session and a thread pool; two of them is the cost this
    cache exists to avoid."""
    close_default_redactor()
    try:
        first = default_redactor()
        assert default_redactor() is first
    finally:
        close_default_redactor()


def test_closing_the_default_releases_it_and_the_next_call_rebuilds():
    close_default_redactor()
    try:
        first = default_redactor()
        close_default_redactor()
        assert route._DEFAULT_REDACTOR is None
        assert default_redactor() is not first
    finally:
        close_default_redactor()


def test_closing_a_default_that_was_never_built_is_a_no_op():
    close_default_redactor()
    close_default_redactor()
    assert route._DEFAULT_REDACTOR is None


def test_a_forked_child_does_not_inherit_the_parents_session():
    """An ONNX session carried across `fork` is the deadlock `parallel` spawns
    to avoid. The pid is what notices."""
    close_default_redactor()
    try:
        first = default_redactor()
        route._DEFAULT_PID = -1          # as a fork would leave it
        second = default_redactor()
        assert second is not first
        assert route._DEFAULT_PID == os.getpid()
    finally:
        close_default_redactor()


# ------------------------------------------------------------------- the pool


def test_a_policy_built_by_the_front_door_pickles_unchanged():
    policy = build_mask_policy("fill", {"fill_char": "#"})
    assert pickle.loads(pickle.dumps(policy)) == policy


@pytest.mark.slow
def test_a_policy_built_by_the_front_door_survives_a_spawned_pool():
    """The front door builds the policy; a spawned worker has to render it.

    A live callable would fail here at spawn time, which is why `func` is an
    import string. Follows `test_mask_modes.test_policy_survives_the_process_pool`.
    """
    from amex_pii_redactor.parallel import MIN_TOTAL_CHARS

    policy = build_mask_policy("fill", {"fill_char": "#"})
    cfg = RedactorConfig.pattern_only(cores=2, mask=policy)
    texts = [TEXT + " padding text " * 1000 for _ in range(16)]
    assert sum(map(len, texts)) > MIN_TOTAL_CHARS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Redactor(cfg) as r:
            pooled = r.redact_batch(texts)
            assert r._pool is not None
            sequential = [r.redact(t) for t in texts]
    assert [p.redacted_text for p in pooled] == [s.redacted_text for s in sequential]
    assert "#" * 11 in pooled[0].redacted_text
    assert SSN not in pooled[0].redacted_text
