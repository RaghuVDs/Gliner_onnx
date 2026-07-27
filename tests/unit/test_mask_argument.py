"""The mask argument: every parameter either configures something, or raises.

`redact_any(source, mask="fill", fill_char="#")` reads as a sentence, and that
is exactly the danger. A keyword that is accepted and then ignored produces a
run that completes, reports success, and renders the document in a style
nobody chose — which is indistinguishable from the redaction that was asked
for. Everything here is about a mask parameter that must not go quietly
missing.

The second theme is that **no mode is named in the resolver's control flow**.
A mode is a string looked up with `MaskMode(value)` and a parameter is a field
read off `MaskPolicy`, so a mode added to `masking.py` tomorrow is usable from
the front door the same day. The two `future` tests below simulate exactly
that by handing the resolver an enum and a dataclass it has never seen.
"""
from __future__ import annotations

import dataclasses
import enum
import pickle

import pytest

from amex_pii_redactor.adapters import route
from amex_pii_redactor.adapters.route import build_mask_policy, mask_parameters
from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import DEFAULT_MASK_POLICY, MaskMode, MaskPolicy

# ------------------------------------------------------------- what resolves


@pytest.mark.parametrize("mode", list(MaskMode))
def test_every_mode_the_enum_has_resolves_from_its_own_name(mode):
    """Parametrized over the enum, not over a list of names.

    A mode added to `masking.py` joins this test with no edit here, which is
    the same property `redact_any` itself has to have.
    """
    params = {"func": "os.path:basename"} if mode is MaskMode.CALLABLE else {}
    policy = build_mask_policy(mode.value, params)
    assert policy is not None
    assert policy.mode is mode


@pytest.mark.parametrize("mode", list(MaskMode))
def test_a_mode_member_is_accepted_as_well_as_its_name(mode):
    params = {"func": "os.path:basename"} if mode is MaskMode.CALLABLE else {}
    assert build_mask_policy(mode, params).mode is mode


def test_a_colon_makes_it_a_callable_rather_than_a_mode_name():
    """No mode name contains a colon, which is the whole rule."""
    policy = build_mask_policy("mypkg.masks:render")
    assert policy.mode is MaskMode.CALLABLE
    assert policy.func == "mypkg.masks:render"


def test_a_whole_policy_passes_through_untouched():
    policy = MaskPolicy(mode=MaskMode.FILL, fill_char="#")
    assert build_mask_policy(policy) is policy


def test_no_mask_and_no_parameters_is_the_one_way_to_say_nothing():
    """`None` is what makes every pre-0.3 call byte-identical."""
    assert build_mask_policy(None) is None
    assert build_mask_policy(None, {}) is None


def test_mode_specific_keywords_are_collected_into_the_policy():
    policy = build_mask_policy("fill", {"fill_char": "#", "fill_max": 8})
    assert (policy.mode, policy.fill_char, policy.fill_max) == (MaskMode.FILL, "#", 8)


def test_the_built_policy_is_picklable():
    """It has to survive `RedactorConfig` going to a spawned pool worker."""
    policy = build_mask_policy("fill", {"fill_char": "#"})
    assert pickle.loads(pickle.dumps(policy)) == policy


# --------------------------------------------------- what raises, and by name


def test_an_unknown_mode_names_the_modes_that_exist():
    with pytest.raises(ConfigError) as caught:
        build_mask_policy("shred")
    message = str(caught.value)
    assert "'shred'" in message
    for mode in MaskMode:
        assert mode.value in message
    assert "module:qualname" in message


def test_a_misspelled_parameter_is_refused_by_name():
    """The commonest way a mask parameter goes missing: one character."""
    with pytest.raises(ConfigError, match="fillchar="):
        build_mask_policy("fill", {"fillchar": "#"})


def test_a_parameter_the_mode_ignores_is_refused_and_says_what_it_reads():
    """`fill` never looks at `literal`. Accepting it would render the document
    as a full-width fill while the caller believes they set the text."""
    with pytest.raises(ConfigError) as caught:
        build_mask_policy("fill", {"literal": "XXX"})
    message = str(caught.value)
    assert "literal=" in message
    assert "'fill'" in message
    assert "fill_char" in message and "fill_max" in message


@pytest.mark.parametrize(
    ("mode", "ignored"),
    [
        ("placeholder", "literal"),
        ("placeholder", "fill_char"),
        ("fixed", "template"),
        ("fixed", "fill_char"),
        ("fill", "template"),
        ("callable", "literal"),
    ],
)
def test_each_declared_mode_refuses_the_parameters_it_does_not_read(mode, ignored):
    params = {ignored: "X" if ignored != "fill_char" else "#"}
    if mode == "callable":
        params["func"] = "os.path:basename"
    with pytest.raises(ConfigError, match=f"{ignored}="):
        build_mask_policy(mode, params)


def test_per_sde_is_read_by_every_mode_and_never_refused():
    """`render` consults `per_sde` before it looks at the mode at all."""
    for mode in MaskMode:
        params = {"per_sde": {"SDE_11": "fill"}}
        if mode is MaskMode.CALLABLE:
            params["func"] = "os.path:basename"
        policy = build_mask_policy(mode, params)
        assert policy.per_sde["SDE_11"].mode is MaskMode.FILL


def test_parameters_without_a_mask_are_refused_rather_than_collected():
    """The silent no-op in its purest form.

    Nothing reads them, the run succeeds, and the document renders in whatever
    style the config already had — while the caller believes they chose one.
    """
    with pytest.raises(ConfigError) as caught:
        build_mask_policy(None, {"fill_char": "#"})
    message = str(caught.value)
    assert "fill_char=" in message
    assert "mask=" in message


def test_a_whole_policy_plus_keywords_refuses_rather_than_picking_one():
    with pytest.raises(ConfigError) as caught:
        build_mask_policy(MaskPolicy(mode=MaskMode.FILL), {"fill_char": "#"})
    assert "fill_char=" in str(caught.value)


def test_mode_is_not_accepted_as_a_keyword_beside_mask():
    """Two spellings for one setting, and no rule for which wins."""
    with pytest.raises(ConfigError) as caught:
        build_mask_policy("fill", {"mode": "fixed"})
    assert "mode=" in str(caught.value)


def test_a_func_spec_and_a_func_keyword_name_two_functions():
    with pytest.raises(ConfigError, match="already names the function"):
        build_mask_policy("a.b:c", {"func": "d.e:f"})


def test_two_missing_parameters_are_both_named():
    with pytest.raises(ConfigError) as caught:
        build_mask_policy("fill", {"literal": "X", "template": "[{mask}]"})
    message = str(caught.value)
    assert "literal=" in message and "template=" in message


# ------------------------------------------------------------------- per_sde


def test_per_sde_accepts_mode_names_as_well_as_policies():
    policy = build_mask_policy(
        "placeholder", {"per_sde": {"SDE_11": "fill", "SDE_03": MaskPolicy()}}
    )
    assert policy.per_sde["SDE_11"].mode is MaskMode.FILL
    assert policy.per_sde["SDE_03"] == MaskPolicy()


def test_a_per_sde_override_on_an_id_that_does_not_exist_is_refused():
    """It would never fire, and nothing would report that it had not."""
    with pytest.raises(ConfigError, match="SDE_9999"):
        build_mask_policy("placeholder", {"per_sde": {"SDE_9999": "fill"}})


def test_a_per_sde_entry_of_none_is_refused():
    with pytest.raises(ConfigError, match="SDE_11"):
        build_mask_policy("placeholder", {"per_sde": {"SDE_11": None}})


def test_per_sde_must_be_a_mapping():
    with pytest.raises(ConfigError, match="mapping"):
        build_mask_policy("placeholder", {"per_sde": ["SDE_11"]})


def test_a_bad_mode_inside_per_sde_is_refused_too():
    with pytest.raises(ConfigError, match="'shred'"):
        build_mask_policy("placeholder", {"per_sde": {"SDE_11": "shred"}})


# ------------------------------------------------------- nothing is hardcoded


def test_the_accepted_parameters_are_read_off_the_dataclass():
    """Not a list in this module. A field added to `MaskPolicy` is accepted
    the moment it exists, which is what lets a new mode ship without an edit
    here."""
    expected = {f.name for f in dataclasses.fields(MaskPolicy)} - {"mode"}
    assert mask_parameters() == expected
    assert "template" in expected and "func" in expected


def test_every_declared_mode_is_a_real_mode():
    """The other direction: a stale entry in the table is a rule for a mode
    that no longer exists, and nothing else would notice."""
    assert set(route.MODE_PARAMETERS) <= {m.value for m in MaskMode}


def test_every_declared_parameter_is_a_real_field():
    declared = set().union(*route.MODE_PARAMETERS.values())
    assert declared | route.UNIVERSAL_PARAMETERS <= mask_parameters()


class FutureMode(str, enum.Enum):
    """`MaskMode` as a later version of `masking.py` might have it."""

    PLACEHOLDER = "placeholder"
    FIXED = "fixed"
    FILL = "fill"
    CALLABLE = "callable"
    PARTIAL = "partial"


@dataclasses.dataclass(frozen=True)
class FuturePolicy:
    """`MaskPolicy` with the field that mode would bring with it."""

    mode: object = FutureMode.PLACEHOLDER
    template: str = "<{mask}>"
    keep_last: int = 4
    per_sde: dict = dataclasses.field(default_factory=dict)


def test_a_mode_this_module_has_never_heard_of_still_resolves(monkeypatch):
    """`MaskMode(value)` is the whole lookup, so this needs no code change."""
    monkeypatch.setattr(route, "MaskMode", FutureMode)
    monkeypatch.setattr(route, "MaskPolicy", FuturePolicy)
    policy = build_mask_policy("partial")
    assert policy.mode is FutureMode.PARTIAL


def test_a_mode_this_module_has_never_heard_of_takes_its_own_parameters(monkeypatch):
    """The headline call from the brief, run against a mode and a field that
    do not exist in this tree yet."""
    monkeypatch.setattr(route, "MaskMode", FutureMode)
    monkeypatch.setattr(route, "MaskPolicy", FuturePolicy)
    policy = build_mask_policy("partial", {"keep_last": 2})
    assert (policy.mode, policy.keep_last) == (FutureMode.PARTIAL, 2)


def test_the_typo_guard_still_applies_to_a_mode_nobody_declared(monkeypatch):
    """An unknown mode loses the relevance check — documented in
    MODE_PARAMETERS — but never the check that the name is a real field.
    That one is derived, so it holds for every mode there will ever be."""
    monkeypatch.setattr(route, "MaskMode", FutureMode)
    monkeypatch.setattr(route, "MaskPolicy", FuturePolicy)
    with pytest.raises(ConfigError, match="keeplast="):
        build_mask_policy("partial", {"keeplast": 2})


def test_an_undeclared_mode_is_not_refused_for_a_parameter_it_may_read(monkeypatch):
    """The deliberate open world. Refusing here would make every new mode
    unusable from the front door until someone edited this file, and the
    keyword reaches the policy either way — `MaskPolicy` is the authority on
    what it does with it."""
    monkeypatch.setattr(route, "MaskMode", FutureMode)
    monkeypatch.setattr(route, "MaskPolicy", FuturePolicy)
    assert "partial" not in route.MODE_PARAMETERS
    assert build_mask_policy("partial", {"template": "[{mask}]"}).template == "[{mask}]"


# -------------------------------------------------------------- the defaults


def test_the_default_policy_is_reachable_by_name_and_equals_the_shared_one():
    assert build_mask_policy("placeholder") == DEFAULT_MASK_POLICY
