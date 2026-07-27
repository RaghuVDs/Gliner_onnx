"""The four new modes through the real engine, the pool, and the file adapters.

`tests/unit/test_redaction_types.py` covers rendering; these check the parts
only an end-to-end run can:

- the policy survives a **spawned** worker, which is where an unpicklable field
  or a secret resolved at construction time would fail
- a secret held as `key_env` really does resolve *inside* the worker, which is
  the entire reason to prefer the environment form
- determinism holds twice in one document and across two processes, not just
  across two calls in one interpreter
- `driver.split()` rewriting `matched_text` at a unit boundary changes the
  digest and the ciphertext, which is a real and documented consequence of
  redacting a clipped span
- decrypt round-trips every value the corpora contain
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.crypto import ENCRYPT_PREFIX, decrypt, digest, encrypt
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.errors import ConfigError
from amex_pii_redactor.masking import MaskMode, MaskPolicy
from amex_pii_redactor.parallel import MIN_TOTAL_CHARS
from amex_pii_redactor.surrogates import POOLS

SRC = Path(__file__).resolve().parents[2] / "src"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

SALT = b"a stable salt"
KEY = b"a stable key"

TEXT = (
    "Case note: SSN 123-45-6789, email jane.doe@example.com, "
    "card 3782 822463 10005. Confirmed SSN 123-45-6789 again."
)
SECRETS = ("123-45-6789", "jane.doe@example.com", "3782 822463 10005")

#: `keep_last=4` covers a security code and an expiry whole, so a whole-corpus
#: partial policy needs these six elements handled another way. Measured in
#: `tests/adversarial/test_mask_echo.py`.
SHORT_ELEMENTS = ("SDE_01", "SDE_03", "SDE_09", "SDE_11", "SDE_35", "SDE_36")

MODES = {
    "partial": MaskPolicy(
        mode=MaskMode.PARTIAL,
        per_sde={s: MaskPolicy(mode=MaskMode.FILL) for s in SHORT_ELEMENTS},
    ),
    "hash": MaskPolicy(mode=MaskMode.HASH, salt=SALT),
    "encrypt": MaskPolicy(mode=MaskMode.ENCRYPT, key=KEY),
    "surrogate": MaskPolicy(mode=MaskMode.SURROGATE, key=KEY),
}


def redact_with(policy: MaskPolicy) -> str:
    with Redactor(RedactorConfig.pattern_only(mask=policy)) as r:
        return r.redact(TEXT).redacted_text


# ------------------------------------------------------------ through the engine


@pytest.mark.parametrize("name", sorted(MODES))
def test_the_policy_reaches_build_redacted(name):
    out = redact_with(MODES[name])
    assert out != TEXT
    assert "<SSN>" not in out or name == "surrogate"


@pytest.mark.parametrize("name", sorted(MODES))
def test_no_mode_leaves_a_secret_in_a_real_engine_run(name):
    out = redact_with(MODES[name])
    for secret in SECRETS:
        assert secret not in out


@pytest.mark.parametrize("name", sorted(MODES))
def test_two_occurrences_of_one_value_render_identically(name):
    """`123-45-6789` appears twice in TEXT as two separate findings. Nothing
    correlates them; they match because every mode is a pure function."""
    with Redactor(RedactorConfig.pattern_only(mask=MODES[name])) as r:
        result = r.redact(TEXT)
    ssns = [f for f in result.findings if f.sde_id == "SDE_11"]
    assert len(ssns) == 2, [f.matched_text for f in result.findings]
    rendered = {MODES[name].render(f) for f in ssns}
    assert len(rendered) == 1, rendered


@pytest.mark.parametrize("name", sorted(MODES))
def test_the_same_document_redacts_identically_twice(name):
    assert redact_with(MODES[name]) == redact_with(MODES[name])


def test_findings_keep_the_semantic_sde_token_whatever_the_mode():
    """The audit trail must not degrade when the visible style changes."""
    with Redactor(RedactorConfig.pattern_only(mask=MODES["surrogate"])) as r:
        findings = r.analyze(TEXT)
    assert {f.mask for f in findings} >= {"SSN", "EMAIL_ADDRESS"}


def test_the_default_is_untouched():
    with Redactor(RedactorConfig.pattern_only()) as r:
        assert "<SSN>" in r.redact(TEXT).redacted_text


def test_a_fixed_literal_equal_to_the_secret_no_longer_redacts_to_itself():
    """The reported one-liner, through a real engine run.

    Before the guard covered every mode this produced
    `'Her SSN is 123-45-6789.'` and reported success — the mask "redacted" the
    secret to itself and nothing anywhere said so. It became a realistic
    accident rather than a theoretical one when `redact_any` gained a `mask`
    argument, because `literal=` is now one keyword on the public front door
    instead of two objects constructed by hand.

    `FIXED` was not one of the four modes this work adds. It is covered because
    the guard is now per-*policy* rather than per-mode, which is the only
    version of it that closes the hole rather than moving it.
    """
    text = "Her SSN is 123-45-6789."
    # The reported form, and the one that merely *contains* the secret, which
    # is the same failure with a decoration around it.
    for literal in ("123-45-6789", "[REDACTED 123-45-6789]"):
        policy = MaskPolicy(mode=MaskMode.FIXED, literal=literal)
        with Redactor(RedactorConfig.pattern_only(mask=policy)) as r, \
                pytest.raises(ConfigError, match="echoed"):
            r.redact(text)
    # And an ordinary literal is untouched by the guard.
    ordinary = MaskPolicy(mode=MaskMode.FIXED, literal="[REDACTED]")
    with Redactor(RedactorConfig.pattern_only(mask=ordinary)) as r:
        assert r.redact(text).redacted_text == "Her SSN is [REDACTED]."


# ---------------------------------------------------------------- determinism


_ACROSS_RUNS = """
import os, sys
sys.path.insert(0, %(src)r)
from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor
from amex_pii_redactor.masking import MaskMode, MaskPolicy
policy = %(policy)s
with Redactor(RedactorConfig.pattern_only(mask=policy)) as r:
    print(r.redact(%(text)r).redacted_text)
"""


def _in_a_fresh_process(policy_expr: str, env: dict | None = None) -> str:
    source = _ACROSS_RUNS % {"src": str(SRC), "policy": policy_expr, "text": TEXT}
    out = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, check=False,
        env={**os.environ, **(env or {})},
    )
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip()


@pytest.mark.parametrize(
    "name,expr",
    [
        ("hash", "MaskPolicy(mode=MaskMode.HASH, salt=b'a stable salt')"),
        ("encrypt", "MaskPolicy(mode=MaskMode.ENCRYPT, key=b'a stable key')"),
        ("surrogate", "MaskPolicy(mode=MaskMode.SURROGATE, key=b'a stable key')"),
    ],
)
def test_output_is_identical_across_two_separate_processes(name, expr):
    """Not just twice in one interpreter: a Python hash seed differs per
    process, and anything that leaned on `hash()` would diverge here."""
    first = _in_a_fresh_process(expr)
    second = _in_a_fresh_process(expr)
    assert first == second
    assert first == redact_with(MODES[name])


def test_an_env_resolved_secret_gives_the_same_answer_as_raw_bytes():
    from_env = _in_a_fresh_process(
        "MaskPolicy(mode=MaskMode.ENCRYPT, key_env='AMEX_PII_TEST_KEY')",
        env={"AMEX_PII_TEST_KEY": "a stable key"},
    )
    assert from_env == redact_with(MODES["encrypt"])


# ------------------------------------------------------------------- the pool


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(MODES))
def test_every_mode_survives_a_real_spawned_pool(name):
    """A live callable would pickle-fail here; so would a lazily-set attribute
    or a secret captured at construction time."""
    policy = MODES[name]
    cfg = RedactorConfig.pattern_only(cores=2, mask=policy)
    texts = [TEXT + " padding text " * 1000 for _ in range(16)]
    assert sum(map(len, texts)) > MIN_TOTAL_CHARS
    with Redactor(cfg) as r:
        pooled = r.redact_batch(texts)
        assert r._pool is not None
        sequential = [r.redact(t) for t in texts]
    assert [p.redacted_text for p in pooled] == [s.redacted_text for s in sequential]
    for secret in SECRETS:
        assert secret not in pooled[0].redacted_text


@pytest.mark.slow
def test_key_env_resolves_inside_the_spawned_worker(monkeypatch):
    """The whole point of the environment form: the secret is never in the
    pickle, so it has to be found again on the far side of the spawn. A worker
    inherits the parent's environment, which is what makes that work."""
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "a stable key")
    policy = MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")
    cfg = RedactorConfig.pattern_only(cores=2, mask=policy)
    texts = [TEXT + " padding text " * 1000 for _ in range(16)]
    with Redactor(cfg) as r:
        pooled = r.redact_batch(texts)
        assert r._pool is not None
    assert ENCRYPT_PREFIX in pooled[0].redacted_text
    # The padded text differs only by its trailing filler, so the redacted
    # prefix has to be character-identical to the in-process render: the same
    # key was found on both sides of the spawn or these tokens would differ.
    assert pooled[0].redacted_text.startswith(redact_with(MODES["encrypt"]))
    for secret in SECRETS:
        assert secret not in pooled[0].redacted_text


# -------------------------------------------------------- the round trip


def _corpus_values() -> list[str]:
    """Every distinct value the pattern path finds across all twelve corpora."""
    seen: dict[str, None] = {}
    with Redactor(RedactorConfig.pattern_only()) as r:
        for fixture in sorted(FIXTURES.glob("*.jsonl")):
            for line in fixture.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    for f in r.analyze(json.loads(line)["text"]):
                        seen[f.matched_text] = None
    return list(seen)


@pytest.fixture(scope="module")
def corpus_values() -> list[str]:
    return _corpus_values()


def test_decrypt_round_trips_every_corpus_value(corpus_values):
    """A reversible mode nobody can reverse is not reversible."""
    assert len(corpus_values) > 500, len(corpus_values)
    for value in corpus_values:
        assert decrypt(KEY, encrypt(KEY, value)) == value


def test_equal_values_encrypt_equally_across_the_whole_corpus(corpus_values):
    """The property a downstream join depends on."""
    tokens = {v: encrypt(KEY, v) for v in corpus_values}
    assert len(set(tokens.values())) == len(tokens), "distinct values collided"
    for value, token in tokens.items():
        assert encrypt(KEY, value) == token


def test_hash_is_stable_across_the_whole_corpus(corpus_values):
    first = {v: digest(SALT, v) for v in corpus_values}
    assert all(digest(SALT, v) == d for v, d in first.items())
    assert len(set(first.values())) == len(first)


def test_every_surrogate_a_corpus_value_maps_to_is_from_its_pool(corpus_values):
    policy = MODES["surrogate"]
    with Redactor(RedactorConfig.pattern_only()) as r:
        for fixture in sorted(FIXTURES.glob("*.jsonl")):
            for line in fixture.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                for f in r.analyze(json.loads(line)["text"]):
                    out = policy.render(f)
                    pool = POOLS.get(f.sde_id)
                    if pool is None:
                        assert out == f"<{f.mask}>"
                    else:
                        assert out in pool, (f.sde_id, out)


# --------------------------------------------------- the clipped-span wrinkle


def test_a_span_clipped_at_a_unit_boundary_hashes_differently(tmp_path):
    """`driver.split()` rewrites `matched_text` when a finding crosses a unit
    boundary, so the clipped occurrence is a *different string* and therefore a
    different digest and a different token.

    That is not a defect to fix here — over-redacting one cell is recoverable
    where dropping the claim is not — but it does mean a hashed or encrypted
    column cannot be joined against a hashed or encrypted *cell* of the same
    value if one of them was clipped. Demonstrated on the values rather than
    inferred from the code.
    """
    whole = "123-45-6789"
    clipped = "123-45"
    assert digest(SALT, whole) != digest(SALT, clipped)
    assert encrypt(KEY, whole) != encrypt(KEY, clipped)
    # SURROGATE indexes an eight-entry pool, so a clipped value lands on a
    # different fake seven times in eight rather than always. The claim that
    # holds unconditionally is the one a caller relies on: whatever text
    # arrives, the same text always gets the same fake.
    from amex_pii_redactor.surrogates import surrogate

    assert surrogate(KEY, "SDE_11", whole) == surrogate(KEY, "SDE_11", whole)
    assert surrogate(KEY, "SDE_11", clipped) == surrogate(KEY, "SDE_11", clipped)


# ------------------------------------------------- the re-detection wrinkle


#: A carrier sentence per element, giving the context word each recognizer
#: needs. Measured, not assumed: which pools survive a second redaction pass is
#: a property of *how* each fake is invalid, and it splits cleanly in two.
CARRIERS = {
    "SDE_01": "Amex account number {v} on file.",
    "SDE_03": "Payment card number {v} was used.",
    "SDE_05": "Driver's license {v} shown.",
    "SDE_08": "Passport number {v} presented.",
    "SDE_11": "SSN {v} verified.",
    "SDE_35": "Card expiration date {v}.",
    "SDE_45": "Email {v} confirmed.",
    "SDE_57": "IP address {v} logged.",
    "SDE_80": "Mailing address {v}.",
    "SDE_81": "Tax ID {v} on the W-9.",
    "SDE_82": "Call the customer on {v} today.",
}

#: Pools every one of whose entries the pattern path re-flags. Their fakes are
#: invalid only in a *checksum*, or have no checksum to fail, and the
#: context-gated shape arms exist precisely to catch that.
RE_DETECTED = {"SDE_01", "SDE_03", "SDE_11", "SDE_45", "SDE_57", "SDE_80", "SDE_82"}

#: Pools no entry of which is re-flagged. Their fakes are invalid in the
#: *value guard the shape arm itself uses* — EIN campus prefix 07, expiry month
#: 13, a `ZZ` document series no issuer uses — so both arms reject them.
INVISIBLE = {"SDE_05", "SDE_08", "SDE_35", "SDE_81"}


@pytest.mark.parametrize("sde_id", sorted(CARRIERS))
def test_which_surrogate_pools_survive_a_second_redaction_pass(sde_id):
    """The wrinkle, measured per pool rather than asserted in general.

    A surrogate that is invalid only in its checksum is exactly what the shape
    arms were added to catch, so it comes back flagged. A surrogate whose
    invalidity sits in the shape arm's own value guard is invisible to both
    arms. Neither is a defect: excluding these values from detection would stop
    the SSN shape arm catching a real SSN mistyped into area 666, and would put
    a list of this library's fake values into the detection path.

    Pinned per pool so that a curated value quietly moving from one half of the
    table to the other is a failing test rather than a surprise in production.
    """
    carrier = CARRIERS[sde_id]
    pool = POOLS[sde_id]
    hits = 0
    with Redactor(RedactorConfig.pattern_only()) as r:
        for value in pool:
            for f in r.analyze(carrier.format(v=value)):
                if value in f.matched_text or f.matched_text in value:
                    hits += 1
                    break
    if sde_id in RE_DETECTED:
        assert hits == len(pool), f"{sde_id}: only {hits}/{len(pool)} re-detected"
    else:
        assert sde_id in INVISIBLE
        assert hits == 0, f"{sde_id}: {hits}/{len(pool)} unexpectedly re-detected"


def test_the_re_detection_split_covers_every_carrier():
    assert RE_DETECTED | INVISIBLE == set(CARRIERS)
    assert not (RE_DETECTED & INVISIBLE)


def test_person_name_surrogates_say_nothing_about_the_pattern_path():
    """SDE_55 has no pattern detector at all, so its absence from the tables
    above is not evidence that a fake name survives a second pass — only the
    model arm could answer that, and it is not asked here."""
    with Redactor(RedactorConfig.pattern_only()) as r:
        findings = r.analyze("Cardmember Alicia Moreno called in.")
    assert not [f for f in findings if f.sde_id == "SDE_55"]


def test_a_csv_file_redacts_through_every_mode(tmp_path):
    """The adapter path, where a mask that is not a `str` would surface."""
    path = tmp_path / "c.csv"
    path.write_text("name,ssn,email\nSarah,123-45-6789,jane@example.org\n")
    for name, policy in MODES.items():
        with Redactor(RedactorConfig.pattern_only(mask=policy)) as r:
            out = r.redact_file(path).redacted_text
        assert "123-45-6789" not in out, name
        assert out.startswith("name,ssn,email"), name
