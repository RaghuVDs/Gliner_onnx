"""Every way a mask could be made to hand back the thing it masked.

`tests/unit/test_masking.py` opens with the question; this file is the attack
surface for it. Each test below is a configuration a caller could plausibly
write — some by accident, some on purpose — that would put the secret back into
the "redacted" output, and each one is refused.

The organising idea is that a mask is a *transform*, and every leak here is the
transform quietly becoming the identity somewhere:

- a ``PARTIAL`` window that covers the value
- a ``FIXED`` literal that is the value
- a ``PLACEHOLDER`` template or SDE token that contains the value
- a ``CALLABLE`` that interpolates ``matched_text``
- a ``SURROGATE`` pool entry that happens to be a real one
- a nested ``per_sde`` policy that undoes the outer one

`build_redacted` never sees a value it has not been given, so the last test
takes the belt-and-braces position: over every corpus finding and every mode,
the secret is not in the output.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.crypto import DIGEST_PREFIX, ENCRYPT_PREFIX
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import MaskMode, MaskPolicy, build_redacted
from amex_pii_redactor.result import DetectionSource, Finding

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SALT = b"a stable salt"
KEY = b"a stable key"

SECRET = "123-45-6789"
TEXT = f"Verified SSN {SECRET} today."
SSN = Finding(
    sde_id="SDE_11", mask="SSN", start=13, end=24, score=0.99,
    source=DetectionSource.PATTERN, matched_text=SECRET,
)


def finding(**kw) -> Finding:
    base = {
        "sde_id": SSN.sde_id, "mask": SSN.mask, "start": SSN.start, "end": SSN.end,
        "score": SSN.score, "source": SSN.source, "matched_text": SSN.matched_text,
    }
    base.update(kw)
    return Finding(**base)  # type: ignore[arg-type]


ALL_MODES = (
    MaskPolicy(),
    MaskPolicy(mode=MaskMode.FIXED, literal="[REDACTED]"),
    MaskPolicy(mode=MaskMode.FILL),
    MaskPolicy(mode=MaskMode.PARTIAL),
    MaskPolicy(mode=MaskMode.HASH, salt=SALT),
    MaskPolicy(mode=MaskMode.ENCRYPT, key=KEY),
    MaskPolicy(mode=MaskMode.SURROGATE, key=KEY),
)


# --------------------------------------------------------------- the attacks


def test_a_partial_window_that_covers_the_value_is_refused():
    """The single most likely accident: last-4 applied to a four-digit PIN."""
    pin = finding(sde_id="SDE_09", mask="PASSWORD", matched_text="4821", start=0, end=4)
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        MaskPolicy(mode=MaskMode.PARTIAL).render(pin)


def test_a_partial_window_wider_than_the_value_is_refused():
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        MaskPolicy(mode=MaskMode.PARTIAL, keep_last=99).render(SSN)


def test_a_partial_window_split_across_both_ends_is_still_refused():
    """`keep_first` and `keep_last` each look modest; together they are the
    whole value, and only their sum is checked."""
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        MaskPolicy(mode=MaskMode.PARTIAL, keep_first=6, keep_last=3).render(SSN)


def test_a_fixed_literal_equal_to_the_secret_is_refused():
    """Contrived on purpose: a literal built from the value being masked, which
    is what a templated config generator can produce by accident."""
    policy = MaskPolicy(mode=MaskMode.FIXED, literal=SECRET)
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(SSN)


def test_a_fixed_literal_merely_containing_the_secret_is_refused():
    policy = MaskPolicy(mode=MaskMode.FIXED, literal=f"[REDACTED {SECRET}]")
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(SSN)


def test_a_placeholder_whose_token_is_the_secret_is_refused():
    """`mask_overrides` lets a caller rename the SDE token, and nothing stopped
    that token from being the value until now."""
    policy = MaskPolicy(template="<{mask}>")
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(finding(mask=SECRET))


def test_a_placeholder_template_that_smuggles_the_value_is_refused():
    policy = MaskPolicy(template=f"<{{mask}} was {SECRET}>")
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(SSN)


def echo_the_secret(f: Finding) -> str:
    return f"redacted:{f.matched_text}"


def test_a_callable_that_interpolates_the_match_is_refused():
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:echo_the_secret")
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(SSN)


def digest_shaped_echo(f: Finding) -> str:
    """A callable dressed up as a hash. It is still a callable, so it is still
    subject to containment — the structural guard is not a way around it."""
    return DIGEST_PREFIX + f.matched_text


def test_a_callable_wearing_a_digest_prefix_is_still_refused():
    policy = MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:digest_shaped_echo")
    with pytest.raises(ConfigError, match="echoed"):
        policy.render(SSN)


def test_a_nested_per_sde_policy_cannot_undo_the_outer_one():
    """The nested policy is used whole, so a leak inside it is a leak — and it
    is checked by the same guard, at the same point."""
    inner = MaskPolicy(mode=MaskMode.FIXED, literal=SECRET)
    outer = MaskPolicy(mode=MaskMode.FILL, per_sde={"SDE_11": inner})
    with pytest.raises(ConfigError, match="echoed"):
        outer.render(SSN)


def test_a_surrogate_pool_entry_equal_to_the_value_would_be_refused():
    """The pools are curated, so this cannot happen today. The test exists so
    that it cannot start happening: it drives a value through the surrogate
    path that the pool does contain."""
    from amex_pii_redactor.surrogates import POOLS

    entry = POOLS["SDE_11"][0]
    policy = MaskPolicy(mode=MaskMode.SURROGATE, key=KEY)
    f = finding(matched_text=entry, start=0, end=len(entry))
    # Either the pool picks a different entry (fine) or it picks this one and
    # the guard fires. Both are correct; silently emitting the input is not.
    try:
        out = policy.render(f)
    except ConfigError as exc:
        assert "echoed" in str(exc)
    else:
        assert out != entry


def test_a_hash_policy_cannot_be_configured_to_pass_the_value_through():
    """There is no field that turns HASH into the identity: `hash_length`
    truncates, and the body is still hex."""
    for length in (1, 8, 32, 64, None):
        out = MaskPolicy(mode=MaskMode.HASH, salt=SALT, hash_length=length).render(SSN)
        assert out.startswith(DIGEST_PREFIX)
        assert set(out[len(DIGEST_PREFIX):]) <= set("0123456789abcdef")
        assert SECRET not in out


def test_an_encrypt_policy_cannot_be_configured_to_pass_the_value_through():
    for key in (b"k", b"a much longer key than that one", KEY):
        out = MaskPolicy(mode=MaskMode.ENCRYPT, key=key).render(SSN)
        assert out.startswith(ENCRYPT_PREFIX)
        assert SECRET not in out


def test_the_guard_cannot_be_made_quadratic(assert_scales_linearly):
    """The guard now runs on the default path, so its cost is everyone's cost.

    Measured over the 2340 corpus findings, it adds 0.07 us per render —
    `placeholder` goes 0.19 -> 0.26 us and `fill` 0.21 -> 0.29 us, against a
    38.9 us scan, so 0.2% of one scan. That is the average; what would actually
    hurt is a substring search that degrades on a long span, so the assertion
    is on the *shape* of the cost rather than a wall-clock budget, which is
    only ever as stable as the machine is idle.
    """
    policy = MaskPolicy(mode=MaskMode.FILL, fill_max=1_000_000)

    def build(n: int) -> Finding:
        text = "a" * n
        return finding(matched_text=text, start=0, end=n)

    assert_scales_linearly(policy.render, build, base=200_000)


def test_a_span_far_longer_than_its_mask_costs_nothing_to_check():
    """`matched_text in out` short-circuits on length, so the pathological
    case — a megabyte span rendered as `<SSN>` — never scans anything."""
    huge = finding(matched_text="x" * 1_000_000, start=0, end=1_000_000)
    assert MaskPolicy().render(huge) == "<SSN>"
    assert MaskPolicy(mode=MaskMode.FILL).render(huge) == "*" * 4096


def test_an_empty_matched_text_does_not_make_the_guard_vacuous():
    """`"" in anything` is True, so the guard has to skip empty matches rather
    than reject everything — and skipping must not be reachable for a real
    finding, which always carries its text."""
    blank = finding(matched_text="")
    assert MaskPolicy().render(blank) == "<SSN>"


# ------------------------------------------------------- the belt and braces


def _corpus_findings():
    """Every finding the pattern path makes over every corpus, with its text."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        for fixture in sorted(FIXTURES.glob("*.jsonl")):
            for line in fixture.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                text = json.loads(line)["text"]
                findings = r.analyze(text)
                if findings:
                    yield fixture.name, text, findings


@pytest.fixture(scope="module")
def corpus_findings():
    return list(_corpus_findings())


#: The five modes whose output can carry caller-supplied text, and for which
#: "the secret is not in the document" is therefore the right assertion.
TEXTUAL_MODES = tuple(
    p for p in ALL_MODES if p.mode not in (MaskMode.HASH, MaskMode.ENCRYPT)
)


@pytest.mark.parametrize("policy", TEXTUAL_MODES, ids=lambda p: p.mode.value)
def test_no_textual_mode_leaves_any_corpus_value_in_its_document(
    policy, corpus_findings
):
    """Over every finding in all twelve corpora, not only the crafted ones.

    ``PARTIAL`` is allowed to *refuse* rather than render — that is its bounded
    retention rule meeting a value it cannot mask — but it is not allowed to
    render the value. Refusing and leaking are the two outcomes this
    distinguishes.
    """
    checked = refused = 0
    for name, text, findings in corpus_findings:
        try:
            out = build_redacted(text, findings, policy)
        except ConfigError as exc:
            assert policy.mode is MaskMode.PARTIAL, f"{policy.mode.value}: {exc}"
            assert "leaving nothing masked" in str(exc)
            refused += 1
            continue
        for f in findings:
            checked += 1
            assert f.matched_text not in out, f"{policy.mode.value} leaked in {name}"
    if policy.mode is not MaskMode.PARTIAL:
        assert checked > 2000, f"only {checked} findings checked; the corpora moved"
    else:
        assert refused, "the refusal path must be exercised, not just available"


@pytest.mark.parametrize(
    "policy",
    [MaskPolicy(mode=MaskMode.HASH, salt=SALT),
     MaskPolicy(mode=MaskMode.ENCRYPT, key=KEY)],
    ids=["hash", "encrypt"],
)
def test_the_encoded_modes_replace_every_span_with_an_encoding(
    policy, corpus_findings
):
    """The right assertion for HASH and ENCRYPT, and the wrong one, side by side.

    Whole-document containment is the wrong test here and it took a failing run
    to see why: `731`, a three-digit security code in `corpus_coverage`, sits
    inside its own SHA-256 by coincidence, so "the secret is not in the
    document" reports a leak where nothing was disclosed — nobody can pick the
    three characters of the CVV out of sixty-four hex characters, and a
    three-digit value is brute-forceable from any digest whose salt is known
    anyway.

    What is actually true, and is what gets asserted, is that **every masked
    span is an encoding**: the value is not there, whatever a substring search
    says about the surrounding hex.
    """
    prefix = DIGEST_PREFIX if policy.mode is MaskMode.HASH else ENCRYPT_PREFIX
    alphabet = (
        set("0123456789abcdef") if policy.mode is MaskMode.HASH
        else set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
    )
    checked = 0
    for _name, _text, findings in corpus_findings:
        for f in findings:
            out = policy.render(f)
            assert out.startswith(prefix)
            assert set(out[len(prefix):]) <= alphabet, out
            checked += 1
    assert checked > 2000, checked


def test_partial_with_the_default_window_refuses_60_of_2340_corpus_findings(
    corpus_findings,
):
    """The cost of ``keep_last=4`` as a *global* policy, measured and pinned.

    Sixty of the 2340 pattern-path findings across the twelve corpora are three
    to five characters long, and last-4 covers all of them: card security
    codes, expiry dates, PINs, and the short partial account numbers SDE_01 and
    SDE_03 are written for. So ``mask="partial"`` is not a whole-document
    policy on mixed data — it needs ``per_sde`` for the short elements, and
    :func:`test_the_per_sde_recipe_that_makes_partial_usable` is the recipe.

    The number is pinned rather than described because a new short-value
    recognizer would change it silently, and the failure mode of *not*
    noticing is an aborted production run.
    """
    policy = MaskPolicy(mode=MaskMode.PARTIAL)
    refused: dict[str, int] = {}
    lengths: set[int] = set()
    total = 0
    for _name, _text, findings in corpus_findings:
        for f in findings:
            total += 1
            try:
                policy.render(f)
            except ConfigError:
                refused[f.sde_id] = refused.get(f.sde_id, 0) + 1
                lengths.add(len(f.matched_text))
    assert total == 2340, f"corpora moved: {total} findings"
    assert sum(refused.values()) == 60, refused
    assert refused == {
        "SDE_01": 9, "SDE_03": 6, "SDE_09": 4,
        "SDE_11": 6, "SDE_35": 12, "SDE_36": 23,
    }, refused
    assert lengths == {3, 4, 5}, lengths


def test_the_per_sde_recipe_that_makes_partial_usable(corpus_findings):
    """The documented way out: the short elements get a mode that has no
    retention window at all, and the rest keep last-4."""
    policy = MaskPolicy(
        mode=MaskMode.PARTIAL,
        per_sde={
            sde: MaskPolicy(mode=MaskMode.FILL)
            for sde in ("SDE_01", "SDE_03", "SDE_09", "SDE_11", "SDE_35", "SDE_36")
        },
    )
    for name, text, findings in corpus_findings:
        out = build_redacted(text, findings, policy)
        for f in findings:
            assert f.matched_text not in out, f"{name}"


def test_the_encoded_modes_coincide_with_a_real_value_once_in_ten_thousand(
    corpus_findings,
):
    """The measurement behind the structural guard, kept as a regression lock.

    ``HASH`` and ``ENCRYPT`` are guarded by their encoding rather than by
    substring containment. The reason is this number: over fifty salts and all
    2340 corpus findings — 117 000 renders — a finding turns up inside its own
    digest 11 times, 0.0094%, and inside its own ciphertext never. Eleven in
    fifty salts means roughly **one salt in five aborts a full-corpus run** on a
    coincidence that discloses nothing: the offender is `615`, a three-digit
    security code, sitting somewhere in a 64-character hex string.

    That is the whole argument for the structural guard, so the number is a
    lock. If it goes to zero the guard is over-cautious and containment could
    come back; if it climbs, the encoding is doing less than it should.
    """
    findings = [f for _n, _t, fs in corpus_findings for f in fs]
    assert len(findings) == 2340, len(findings)
    assert min(len(f.matched_text) for f in findings) == 3

    hash_hits = encrypt_hits = 0
    salts = 50
    for i in range(salts):
        hashed = MaskPolicy(mode=MaskMode.HASH, salt=f"salt-{i}".encode())
        sealed = MaskPolicy(mode=MaskMode.ENCRYPT, key=f"key-{i}".encode())
        for f in findings:
            hash_hits += f.matched_text in hashed.render(f)
            encrypt_hits += f.matched_text in sealed.render(f)
    assert hash_hits == 11, (
        f"{hash_hits} digest coincidences over {salts} salts x {len(findings)} "
        f"findings (was 11); re-derive the structural guard's justification"
    )
    assert encrypt_hits == 0, encrypt_hits
    # And none of them is a real disclosure: the body is still only hex.
    for i in range(salts):
        hashed = MaskPolicy(mode=MaskMode.HASH, salt=f"salt-{i}".encode())
        for f in findings[:50]:
            body = hashed.render(f)[len(DIGEST_PREFIX):]
            assert set(body) <= set("0123456789abcdef")
