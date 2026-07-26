"""Unit tests for the prompt-label sweep's one piece of real logic.

`scripts/label_sweep.py` is a measurement tool, so the thing worth pinning is
the substitution it measures *through*. Two ways for it to lie, both of which
would produce a plausible-looking table:

- appending a wording instead of replacing one, which measures the
  two-wordings-per-SDE configuration already known to be worse than either
  wording alone;
- reordering the labels, which changes prompt order and therefore class indices
  and scores, attributing to a wording what was really a position change. This
  one was a live bug in the first draft: it moved SDE_66 precision 0.692 ->
  0.750 with no label text changed at all.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from amex_pii_redactor.ml.labels import ML_LABELS

ROOT = Path(__file__).resolve().parents[2]


def _load_sweep():
    """Import the script by path -- `scripts/` is deliberately not a package."""
    sys.path.insert(0, str(ROOT / "tests"))
    spec = importlib.util.spec_from_file_location(
        "label_sweep", ROOT / "scripts" / "label_sweep.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Registered before exec: @dataclass resolves annotations through
    # sys.modules[cls.__module__], which is None for an unregistered module.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sweep = _load_sweep()


# ------------------------------------------------------------- substitution


def test_swapping_replaces_rather_than_adds():
    out = sweep.labels_with(ML_LABELS, "SDE_66", "job title")
    assert out["job title"] == "SDE_66"
    assert "occupation" not in out
    assert len(out) == len(ML_LABELS)


def test_exactly_one_wording_maps_to_the_swept_sde():
    """The measured trap: two wordings for one SDE scored worse than either."""
    out = sweep.labels_with(ML_LABELS, "SDE_55", "full name")
    assert [s for s in out.values() if s == "SDE_55"] == ["SDE_55"]


def test_position_is_preserved_so_prompt_order_is_not_a_confound():
    """Insertion order is prompt order is class-index order."""
    before = list(ML_LABELS.values())
    after = list(sweep.labels_with(ML_LABELS, "SDE_66", "job title").values())
    assert before == after


@pytest.mark.parametrize("sde", sorted(set(ML_LABELS.values())))
def test_every_sde_keeps_its_position_under_a_swap(sde):
    original = list(ML_LABELS.values())
    swapped = sweep.labels_with(ML_LABELS, sde, "zzz placeholder wording")
    assert list(swapped.values()) == original
    assert swapped[next(lbl for lbl, s in swapped.items() if s == sde)] == sde


def test_the_other_labels_are_untouched():
    out = sweep.labels_with(ML_LABELS, "SDE_85", "login name")
    for label, sde in ML_LABELS.items():
        if sde != "SDE_85":
            assert out[label] == sde


def test_reusing_another_sdes_wording_is_refused():
    """Adversarial: 'name' already queries SDE_55. Silently accepting it would
    collapse two SDEs onto one string and score the result as if it were a
    candidate for the second."""
    with pytest.raises(ValueError, match="already the label"):
        sweep.labels_with(ML_LABELS, "SDE_46", "name")


@pytest.mark.parametrize("sde", sorted(set(ML_LABELS.values())))
def test_swapping_a_wording_for_itself_is_a_no_op(sde):
    """The shipped row is measured through the same code path as candidates, so
    the identity case has to round-trip rather than trip the duplicate guard.

    Parametrized off ``ML_LABELS`` rather than naming a wording: an earlier
    version hardcoded ``'occupation'`` and started failing the moment that
    label was swept to ``'job title'``, which is a test asserting history
    rather than behaviour.
    """
    shipped = next(lbl for lbl, s in ML_LABELS.items() if s == sde)
    assert sweep.labels_with(ML_LABELS, sde, shipped) == dict(ML_LABELS)


def test_the_input_mapping_is_not_mutated():
    before = dict(ML_LABELS)
    sweep.labels_with(ML_LABELS, "SDE_66", "job title")
    assert dict(ML_LABELS) == before


# ------------------------------------------------------------- dropping


def test_dropping_removes_only_that_sdes_label():
    out = sweep.labels_with(ML_LABELS, "SDE_83", sweep.DROP)
    assert "SDE_83" not in out.values()
    assert len(out) == len(ML_LABELS) - 1
    for label, sde in ML_LABELS.items():
        if sde != "SDE_83":
            assert out[label] == sde


def test_dropping_preserves_the_order_of_what_remains():
    out = sweep.labels_with(ML_LABELS, "SDE_83", sweep.DROP)
    expected = [s for s in ML_LABELS.values() if s != "SDE_83"]
    assert list(out.values()) == expected


def test_dropping_an_sde_that_has_no_label_is_an_error():
    """Adversarial: dropping twice must not silently report a second success and
    let a caller believe it measured a configuration it never built."""
    once = sweep.labels_with(ML_LABELS, "SDE_83", sweep.DROP)
    with pytest.raises(AssertionError, match="no label to drop"):
        sweep.labels_with(once, "SDE_83", sweep.DROP)


def test_drop_sentinel_is_not_a_usable_wording():
    """'(none)' must never reach the prompt as a literal label string."""
    assert sweep.DROP not in ML_LABELS
    assert all(sweep.DROP not in w for w in sweep.CANDIDATES.values())


# ------------------------------------------------------------- candidate set


def test_every_ml_sde_has_candidate_wordings():
    """A sweep that silently skips an SDE is the failure this task started from:
    ten labels had never been measured."""
    assert set(sweep.CANDIDATES) == set(ML_LABELS.values())


@pytest.mark.parametrize("sde", sorted(set(ML_LABELS.values())))
def test_candidates_are_distinct_and_include_something_new(sde):
    wordings = sweep.CANDIDATES[sde]
    assert len(set(wordings)) == len(wordings), f"{sde} has a duplicate candidate"
    assert len(wordings) >= 2, f"{sde} needs an alternative to compare against"


def test_negatives_corpus_is_scored_because_nothing_else_gates_it():
    assert "corpus_negatives.jsonl" in sweep.FAST_CORPORA
