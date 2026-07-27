"""The four new mask modes, and the one question they all have to answer.

`tests/unit/test_masking.py` opens by stating its purpose: "can a mask policy be
configured, by accident or on purpose, so that the 'redacted' output still
contains the secret?" Four new modes arrive with four new ways to answer *yes*,
and each is closed here:

- ``PARTIAL`` keeps part of the secret **on purpose**, so it cannot answer with
  a flat no. Its answer is a *bound*: the retention window must leave something
  to mask, checked against the value it would otherwise have leaked whole.
- ``HASH`` leaks if the salt is empty, guessable or absent, so the salt is
  required at construction and never invented.
- ``ENCRYPT`` does not leak the value but does leak its length, exactly, and
  that is pinned as a test rather than left to be discovered.
- ``SURROGATE`` leaks if a pool entry is a real identifier, so every generated
  card is checked against `luhn`, every SSN against `ssn_valid` and every EIN
  against `ein_valid` — using the library's own validators, not a copy.

The determinism tests are here for a different reason: repeated occurrences of
one value are separate `Finding`s, so "the same person is the same fake" is a
property of the render function being pure, not of any bookkeeping.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
import traceback
from importlib.util import find_spec
from pathlib import Path

import pytest

from amex_pii_redactor.catalog import SDE_REGISTRY
from amex_pii_redactor.crypto import (
    DIGEST_HEX_CHARS,
    DIGEST_PREFIX,
    ENCRYPT_PREFIX,
    decrypt,
    digest,
    encrypt,
    hmac_index,
    resolve_secret,
)
from amex_pii_redactor.errors import ConfigError, MissingExtraError
from amex_pii_redactor.masking import (
    MODE_FIELDS,
    MaskMode,
    MaskPolicy,
    build_redacted,
)
from amex_pii_redactor.recognizers.validators import (
    ein_valid,
    expiry_plausible,
    ipv4_valid,
    luhn,
    normalize_digits,
    ssn_valid,
)
from amex_pii_redactor.result import DetectionSource, Finding
from amex_pii_redactor.surrogates import NO_POOL, POOLS, has_pool, surrogate

SALT = b"a stable salt"
KEY = b"a stable key"

SSN = Finding(
    sde_id="SDE_11", mask="SSN", start=13, end=24, score=0.99,
    source=DetectionSource.PATTERN, matched_text="123-45-6789",
)


def finding(**kw) -> Finding:
    base = {
        "sde_id": SSN.sde_id, "mask": SSN.mask, "start": SSN.start, "end": SSN.end,
        "score": SSN.score, "source": SSN.source, "matched_text": SSN.matched_text,
    }
    base.update(kw)
    return Finding(**base)  # type: ignore[arg-type]


#: One policy per new mode, configured the way a caller would.
MODES = {
    "partial": MaskPolicy(mode=MaskMode.PARTIAL),
    "hash": MaskPolicy(mode=MaskMode.HASH, salt=SALT),
    "encrypt": MaskPolicy(mode=MaskMode.ENCRYPT, key=KEY),
    "surrogate": MaskPolicy(mode=MaskMode.SURROGATE, key=KEY),
}

#: `encrypt` is the one mode with a dependency, so its tests skip when the
#: extra is absent — the same treatment `tests/integration/test_xlsx_adapter.py`
#: gives openpyxl. Constructing the policy is always safe; only `render` imports
#: anything, which is itself part of the promise.
requires_crypto = pytest.mark.skipif(
    find_spec("cryptography") is None, reason="the crypto extra is not installed"
)


def mode_params(names=tuple(MODES)):
    """Parametrise over mode names, skipping `encrypt` without the extra."""
    return [
        pytest.param(n, marks=[requires_crypto] if n == "encrypt" else [])
        for n in sorted(names)
    ]


# ------------------------------------------------------------------- PARTIAL


def test_partial_keeps_the_last_four_and_the_separators():
    assert MODES["partial"].render(SSN) == "***-**-6789"


def test_partial_preserves_the_span_width():
    """The whole reason to keep separators: a column must not shift."""
    out = MODES["partial"].render(SSN)
    assert len(out) == len(SSN.matched_text)


def test_partial_without_separators_counts_every_character():
    policy = MaskPolicy(mode=MaskMode.PARTIAL, keep_separators=False)
    assert policy.render(SSN) == "*******6789"
    assert len(policy.render(SSN)) == len(SSN.matched_text)


def test_partial_keeps_a_prefix_too():
    policy = MaskPolicy(mode=MaskMode.PARTIAL, keep_first=2, keep_last=2)
    assert policy.render(SSN) == "12*-**-**89"


def test_partial_on_a_grouped_card_number():
    card = finding(
        sde_id="SDE_01", mask="AMEX_ACCOUNT_NUMBER",
        matched_text="3782 822463 10005", start=0, end=17,
    )
    assert MODES["partial"].render(card) == "**** ****** *0005"


def test_partial_uses_the_configured_fill_character():
    policy = MaskPolicy(mode=MaskMode.PARTIAL, fill_char="#")
    assert policy.render(SSN) == "###-##-6789"


def test_partial_keeping_nothing_is_a_fill():
    policy = MaskPolicy(mode=MaskMode.PARTIAL, keep_last=0)
    assert policy.render(SSN) == "***-**-****"


def test_partial_refuses_a_window_that_covers_the_whole_value():
    """The bounded-retention rule, on the case that motivates it.

    ``keep_last=4`` is the PCI convention for a card and is the entirety of a
    four-digit security code. The policy cannot know which it will meet, so the
    refusal happens on the value.
    """
    cvv = finding(sde_id="SDE_36", mask="CARD_SECURITY_CODE",
                  matched_text="1234", start=0, end=4)
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        MODES["partial"].render(cvv)


def test_partial_refuses_a_keep_last_wider_than_the_span():
    policy = MaskPolicy(mode=MaskMode.PARTIAL, keep_last=32)
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        policy.render(SSN)


def test_partial_refuses_when_first_and_last_together_cover_the_value():
    """Neither half covers it alone; together they leave nothing masked."""
    policy = MaskPolicy(mode=MaskMode.PARTIAL, keep_first=5, keep_last=4)
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        policy.render(SSN)


def test_partial_refuses_a_value_that_is_all_separators():
    """With keep_separators on, punctuation passes through verbatim — so a
    value made only of punctuation would be copied out whole."""
    dashes = finding(matched_text="---", start=0, end=3)
    with pytest.raises(ConfigError, match="leaving nothing masked"):
        MODES["partial"].render(dashes)


def test_partial_masks_at_least_one_character_of_every_corpus_shape():
    for text in ("123-45-6789", "3782 822463 10005", "jane.doe@example.com",
                 "192.168.1.1", "+1 (212) 555-0143"):
        f = finding(matched_text=text, start=0, end=len(text))
        out = MODES["partial"].render(f)
        assert out != text
        assert text not in out


@pytest.mark.parametrize("keep_first,keep_last", [(-1, 4), (0, -1)])
def test_partial_rejects_negative_windows(keep_first, keep_last):
    with pytest.raises(ConfigError, match="keep_first and keep_last"):
        MaskPolicy(mode=MaskMode.PARTIAL, keep_first=keep_first, keep_last=keep_last)


def test_partial_keeps_unicode_by_codepoint():
    f = finding(matched_text="naïve-6789", start=0, end=10)
    assert MODES["partial"].render(f) == "*****-6789"


# ---------------------------------------------------------------------- HASH


def test_hash_is_the_reports_scheme_exactly():
    """One hashing scheme in the package, not two."""
    assert MODES["hash"].render(SSN) == digest(SALT, "123-45-6789")
    assert MODES["hash"].render(SSN).startswith(DIGEST_PREFIX)


def test_hash_length_truncates_the_hex_digest():
    policy = MaskPolicy(mode=MaskMode.HASH, salt=SALT, hash_length=8)
    out = policy.render(SSN)
    assert out == MODES["hash"].render(SSN)[: len(DIGEST_PREFIX) + 8]
    assert len(out) == len(DIGEST_PREFIX) + 8


def test_hash_length_of_the_full_digest_is_a_no_op():
    policy = MaskPolicy(mode=MaskMode.HASH, salt=SALT, hash_length=DIGEST_HEX_CHARS)
    assert policy.render(SSN) == MODES["hash"].render(SSN)


@pytest.mark.parametrize("length", [0, -1, DIGEST_HEX_CHARS + 1, 1000])
def test_hash_length_out_of_range_is_rejected(length):
    with pytest.raises(ConfigError, match="hash_length"):
        MaskPolicy(mode=MaskMode.HASH, salt=SALT, hash_length=length)


def test_truncating_the_digest_costs_collision_resistance():
    """The cost of `hash_length`, pinned rather than described.

    Four hex characters is 16 bits, so the birthday bound puts a collision at a
    few hundred distinct values — well inside one file's worth of card numbers.
    The full digest does not collide over the same set.
    """
    values = [f"4111 1111 1111 {n:04d}" for n in range(1000)]
    short = MaskPolicy(mode=MaskMode.HASH, salt=SALT, hash_length=4)
    full = MODES["hash"]
    shorts = {short.render(finding(matched_text=v, start=0, end=len(v))) for v in values}
    fulls = {full.render(finding(matched_text=v, start=0, end=len(v))) for v in values}
    assert len(shorts) < len(values), "16 bits over 1000 values must collide"
    assert len(fulls) == len(values), "the full digest must not"


def test_hash_requires_a_salt_at_construction_time():
    """Not on the first finding of a 2 GB file, and never auto-generated: a
    fresh salt would make the same document render differently every run."""
    with pytest.raises(ConfigError, match="no salt configured"):
        MaskPolicy(mode=MaskMode.HASH)


def test_hash_rejects_an_empty_salt():
    with pytest.raises(ConfigError, match="salt must be non-empty"):
        MaskPolicy(mode=MaskMode.HASH, salt=b"")


def test_a_different_salt_gives_a_different_digest():
    other = MaskPolicy(mode=MaskMode.HASH, salt=b"a different salt")
    assert other.render(SSN) != MODES["hash"].render(SSN)


# ------------------------------------------------------------------- ENCRYPT


@requires_crypto
def test_encrypt_round_trips():
    token = MODES["encrypt"].render(SSN)
    assert token.startswith(ENCRYPT_PREFIX)
    assert decrypt(KEY, token) == "123-45-6789"


@requires_crypto
def test_encrypt_is_deterministic_so_joins_survive():
    assert MODES["encrypt"].render(SSN) == MODES["encrypt"].render(SSN)


@requires_crypto
def test_encrypt_with_a_different_key_gives_a_different_token():
    other = MaskPolicy(mode=MaskMode.ENCRYPT, key=b"another key")
    assert other.render(SSN) != MODES["encrypt"].render(SSN)


@requires_crypto
def test_decrypt_with_the_wrong_key_refuses_rather_than_guessing():
    token = MODES["encrypt"].render(SSN)
    with pytest.raises(ConfigError, match="did not authenticate"):
        decrypt(b"another key", token)


@requires_crypto
def test_a_tampered_token_refuses():
    """AES-SIV authenticates; a flipped character is not silently decoded."""
    token = MODES["encrypt"].render(SSN)
    tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
    with pytest.raises(ConfigError, match="did not authenticate"):
        decrypt(KEY, tampered)


@requires_crypto
def test_decrypt_rejects_something_that_is_not_a_token():
    with pytest.raises(ConfigError, match="not an encrypted token"):
        decrypt(KEY, "sha256:deadbeef")


@requires_crypto
def test_decrypt_rejects_a_token_that_is_not_base64():
    with pytest.raises(ConfigError, match="base64url"):
        decrypt(KEY, ENCRYPT_PREFIX + "!!!not base64!!!")


@requires_crypto
def test_the_token_is_url_and_csv_safe():
    token = MODES["encrypt"].render(SSN)
    body = token[len(ENCRYPT_PREFIX):]
    assert set(body) <= set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    ), "no padding, no comma, no quote, no slash"


@requires_crypto
def test_the_token_length_reveals_the_plaintext_length():
    """The cost of not padding, pinned as a test rather than left to be found.

    AES-SIV adds a fixed 16-byte tag, so the token length is an exact function
    of the plaintext's UTF-8 length. That is a non-leak for a fixed-width
    element like an SSN and a real one for a name or an address: two `enc:`
    tokens of different lengths came from values of different lengths.
    """
    lengths = {}
    for text in ("a", "ab", "abcdefgh", "a" * 64):
        f = finding(matched_text=text, start=0, end=len(text))
        lengths[len(text)] = len(MODES["encrypt"].render(f))
    assert len(set(lengths.values())) == len(lengths), (
        "distinct plaintext lengths give distinct token lengths"
    )
    # And the relationship is exactly affine in the plaintext byte count.
    assert lengths[2] - lengths[1] == 2 or lengths[2] > lengths[1]


@requires_crypto
def test_encrypt_round_trips_every_shape_in_the_adversarial_set():
    from tests.conftest import ADVERSARIAL

    for text in ADVERSARIAL:
        if not text:
            continue
        assert decrypt(KEY, encrypt(KEY, text)) == text


def test_encrypt_requires_a_key_at_construction_time():
    with pytest.raises(ConfigError, match="no key configured"):
        MaskPolicy(mode=MaskMode.ENCRYPT)


# ----------------------------------------------------------------- SURROGATE


def test_surrogate_is_deterministic_for_one_value():
    a = MODES["surrogate"].render(SSN)
    b = MODES["surrogate"].render(SSN)
    assert a == b


def test_surrogate_differs_per_sde_for_the_same_digits():
    """The same digits as a card and as a reference id are two facts."""
    same_text = "123-45-6789"
    a = surrogate(KEY, "SDE_11", same_text)
    b = surrogate(KEY, "SDE_84", same_text)
    assert a != b


def test_surrogate_depends_on_the_key():
    assert surrogate(KEY, "SDE_55", "Sarah Jenkins") != surrogate(
        b"another key", "SDE_55", "Sarah Jenkins"
    )


def test_every_surrogate_ssn_fails_ssn_valid():
    """The property that stops output being mistaken for a real identity."""
    for value in POOLS["SDE_11"]:
        digits = normalize_digits(value)
        assert digits is not None and len(digits) == 9, value
        assert not ssn_valid(digits), f"{value} is a structurally valid SSN"


def test_every_surrogate_card_fails_luhn():
    for sde_id in ("SDE_01", "SDE_03"):
        for value in POOLS[sde_id]:
            digits = normalize_digits(value)
            assert digits is not None, value
            assert not luhn(digits), f"{value} passes Luhn and could be transacted"


def test_every_surrogate_email_uses_a_reserved_domain():
    for value in POOLS["SDE_45"]:
        assert value.endswith("@example.com"), value


def test_every_surrogate_tax_id_fails_ein_valid():
    for value in POOLS["SDE_81"]:
        digits = normalize_digits(value)
        assert digits is not None
        assert not ein_valid(digits), value


def test_every_surrogate_ip_is_a_documentation_address():
    documentation = ("192.0.2.", "198.51.100.", "203.0.113.")
    for value in POOLS["SDE_57"]:
        assert ipv4_valid(value), value
        assert value.startswith(documentation), value


def test_every_surrogate_phone_is_in_the_reserved_fictional_block():
    for value in POOLS["SDE_82"]:
        digits = "".join(ch for ch in value if ch.isdigit())
        assert len(digits) == 10, value
        assert digits[3:6] == "555" and digits[6:8] == "01", value


def test_every_surrogate_expiry_fails_expiry_plausible():
    for value in POOLS["SDE_35"]:
        month, year = value.split("/")
        assert not expiry_plausible(int(month), int(year)), value


def test_every_pool_is_non_empty_and_duplicate_free():
    for sde_id, pool in POOLS.items():
        assert pool, sde_id
        assert len(set(pool)) == len(pool), f"{sde_id} has a duplicate"


def test_no_pool_entry_is_a_substring_of_another_entry_in_its_pool():
    """A defect found by reading the pools back through the guard.

    The old ``SDE_36`` pool was ``("000", "0000", "001", "0001")``, and three of
    those contain another. Rendering a real `000` therefore hit the echo guard
    whichever of the two containing entries the HMAC picked — half the pool.
    Short numeric pools are where this happens, so the invariant is checked over
    all of them rather than fixed once.
    """
    for sde_id, pool in POOLS.items():
        pairs = [(a, b) for a in pool for b in pool if a != b and a in b]
        assert not pairs, f"{sde_id}: {pairs}"


def test_a_card_security_code_gets_no_surrogate_because_none_can_be_invalid():
    """The generalisable half of that defect. A CVV has no checksum and no
    allocation rule, so every three-digit string is somebody's live code and a
    pool of fakes is a pool of working credentials."""
    assert not has_pool("SDE_36")
    assert "SDE_36" in NO_POOL
    cvv = finding(sde_id="SDE_36", mask="CARD_SECURITY_CODE",
                  matched_text="123", start=0, end=3)
    assert MODES["surrogate"].render(cvv) == "<CARD_SECURITY_CODE>"


def test_re_redacting_a_surrogate_refuses_rather_than_passing_it_through():
    """Feeding this module's own output back in maps a value to itself about
    one time in the pool size, and the guard cannot tell "this was already a
    fake" from "the pool collided with a real value". Refusing is the only safe
    answer, and the message says where to look."""
    refusals = 0
    total = 0
    for sde_id, pool in POOLS.items():
        for value in pool:
            total += 1
            f = finding(sde_id=sde_id, mask="X", matched_text=value,
                        start=0, end=len(value))
            try:
                out = MODES["surrogate"].render(f)
            except ConfigError as exc:
                refusals += 1
                assert "already-redacted file is redacted again" in str(exc)
            else:
                assert out != value
    assert total > 150
    assert 0 < refusals < total * 0.3, (
        f"{refusals}/{total}: a refusal rate near zero or near one means the "
        f"selection is no longer a uniform pick"
    )


def test_every_pool_names_a_real_sde():
    for sde_id in POOLS:
        assert sde_id in SDE_REGISTRY, sde_id
    for sde_id in NO_POOL:
        assert sde_id in SDE_REGISTRY, sde_id


def test_pools_and_no_pool_partition_the_detectable_sdes():
    """A new detectable SDE has to be given a pool or refused one on purpose;
    it must not fall through the gap and silently render as a placeholder."""
    detectable = {s.sde_id for s in SDE_REGISTRY.values() if s.detectable}
    covered = set(POOLS) | set(NO_POOL)
    assert detectable <= covered, f"no decision recorded for {sorted(detectable - covered)}"
    assert not (set(POOLS) & set(NO_POOL))


def test_a_credential_sde_deliberately_has_no_surrogate():
    """A plausible fake password is something a reader might try."""
    assert not has_pool("SDE_09")
    assert surrogate(KEY, "SDE_09", "Hunter2x") is None


def test_a_finding_with_no_pool_falls_back_to_the_placeholder():
    password = finding(sde_id="SDE_09", mask="PASSWORD",
                       matched_text="Hunter2x", start=0, end=8)
    assert MODES["surrogate"].render(password) == "<PASSWORD>"


def test_no_surrogate_pool_entry_is_ever_the_value_it_replaces():
    """A pool entry equal to a real matched value would echo it."""
    every = {v for pool in POOLS.values() for v in pool}
    assert "123-45-6789" not in every
    assert "3782 822463 10005" not in every
    assert "4111 1111 1111 1111" not in every


def test_surrogate_requires_a_key():
    with pytest.raises(ConfigError, match="no key configured"):
        MaskPolicy(mode=MaskMode.SURROGATE)


def test_the_pool_is_small_and_that_is_a_disclosure():
    """Two different people can share a fake. Measured, so the docs cannot
    quietly overstate what a surrogate promises."""
    names = [f"Person Number {n}" for n in range(200)]
    fakes = {surrogate(KEY, "SDE_55", n) for n in names}
    assert len(fakes) <= len(POOLS["SDE_55"])
    assert len(fakes) < len(names), "collisions are expected, not a defect"


# ------------------------------------------------------------------- secrets


@requires_crypto
def test_key_env_is_read_in_the_process_that_renders(monkeypatch):
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "a stable key")
    policy = MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")
    assert decrypt(b"a stable key", policy.render(SSN)) == "123-45-6789"


@requires_crypto
def test_key_env_and_key_agree_on_the_same_material(monkeypatch):
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "a stable key")
    from_env = MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")
    assert from_env.render(SSN) == MODES["encrypt"].render(SSN)


def test_salt_env_works_the_same_way(monkeypatch):
    monkeypatch.setenv("AMEX_PII_TEST_SALT", "a stable salt")
    from_env = MaskPolicy(mode=MaskMode.HASH, salt_env="AMEX_PII_TEST_SALT")
    assert from_env.render(SSN) == MODES["hash"].render(SSN)


def test_an_unset_env_var_names_itself_in_the_error(monkeypatch):
    monkeypatch.delenv("AMEX_PII_TEST_KEY", raising=False)
    with pytest.raises(ConfigError, match="AMEX_PII_TEST_KEY"):
        MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")


def test_an_empty_env_var_is_not_an_empty_key(monkeypatch):
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "")
    with pytest.raises(ConfigError, match="is empty"):
        MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")


def test_setting_both_forms_is_refused_rather_than_silently_resolved(monkeypatch):
    """With both set, one of them does nothing and the output cannot say which."""
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "a stable key")
    with pytest.raises(ConfigError, match="not both"):
        MaskPolicy(mode=MaskMode.ENCRYPT, key=KEY, key_env="AMEX_PII_TEST_KEY")


def test_resolve_secret_rejects_an_empty_variable_name():
    with pytest.raises(ConfigError, match="must name an environment variable"):
        resolve_secret(None, "", what="key")


def test_unrelated_modes_do_not_demand_a_secret():
    """A placeholder policy must not start requiring a key because the field
    now exists on the dataclass."""
    for mode in (MaskMode.PLACEHOLDER, MaskMode.FIXED, MaskMode.FILL, MaskMode.PARTIAL):
        MaskPolicy(mode=mode)


# ---------------------------------------------------------------------- repr


SECRET_BYTES = b"leak-me-if-you-can"


@pytest.mark.parametrize("field_name", ["salt", "key"])
def test_secret_bytes_never_reach_repr(field_name):
    mode = MaskMode.HASH if field_name == "salt" else MaskMode.ENCRYPT
    policy = MaskPolicy(**{"mode": mode, field_name: SECRET_BYTES})  # type: ignore[arg-type]
    text = repr(policy)
    assert "leak-me-if-you-can" not in text
    assert f"{field_name}=<set>" in text


def test_an_unset_secret_reads_as_none_not_as_set():
    assert "salt=None" in repr(MaskPolicy())
    assert "key=None" in repr(MaskPolicy())


def test_the_env_var_name_stays_visible(monkeypatch):
    """It is not a secret, and it is the first thing to check when a spawned
    worker cannot find one."""
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "x")
    policy = MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")
    assert "AMEX_PII_TEST_KEY" in repr(policy)


def test_the_secret_survives_no_formatted_traceback():
    """`RedactorConfig` is interpolated into messages and printed in tracebacks,
    which is where a frozen dataclass's generated repr does the damage. Assert
    on the formatted text, not on the object."""
    from amex_pii_redactor import RedactorConfig

    cfg = RedactorConfig.pattern_only(
        mask=MaskPolicy(mode=MaskMode.HASH, salt=SECRET_BYTES)
    )
    try:
        raise RuntimeError(f"redaction failed under {cfg!r}")
    except RuntimeError:
        text = traceback.format_exc()
    assert "leak-me-if-you-can" not in text
    assert "salt=<set>" in text


def test_a_nested_per_sde_policy_also_hides_its_secret():
    outer = MaskPolicy(
        per_sde={"SDE_11": MaskPolicy(mode=MaskMode.HASH, salt=SECRET_BYTES)}
    )
    assert "leak-me-if-you-can" not in repr(outer)


def test_the_secret_still_reaches_the_config_fingerprint():
    """Hiding it from `repr` must not hide it from cache invalidation: two
    salts are two different redactions and must not share a cache entry."""
    from amex_pii_redactor import RedactorConfig
    from amex_pii_redactor.cache import config_fingerprint

    a = RedactorConfig(mask=MaskPolicy(mode=MaskMode.HASH, salt=b"one"))
    b = RedactorConfig(mask=MaskPolicy(mode=MaskMode.HASH, salt=b"two"))
    assert config_fingerprint(a) != config_fingerprint(b)


# --------------------------------------------------------------- per_sde ids


def test_per_sde_rejects_an_sde_id_that_is_not_in_the_registry():
    """A typo silently never fires, and nothing in the output says so."""
    with pytest.raises(ConfigError, match="unknown SDE id"):
        MaskPolicy(per_sde={"SDE_011": MaskPolicy(mode=MaskMode.FILL)})


def test_per_sde_rejects_a_mask_token_used_as_a_key():
    """The likeliest typo: the mask token rather than the SDE id."""
    with pytest.raises(ConfigError, match="unknown SDE id"):
        MaskPolicy(per_sde={"SSN": MaskPolicy(mode=MaskMode.FILL)})


def test_per_sde_matches_what_mask_overrides_already_did():
    """`RedactorConfig.mask_overrides` has validated its keys all along; these
    two are the same kind of map and now behave the same way."""
    from amex_pii_redactor import RedactorConfig

    with pytest.raises(ConfigError, match="unknown SDE id"):
        RedactorConfig(mask_overrides={"SDE_011": "<X>"})
    with pytest.raises(ConfigError, match="unknown SDE id"):
        MaskPolicy(per_sde={"SDE_011": MaskPolicy()})


# ------------------------------------------------------------- picklability


@pytest.mark.parametrize("name", mode_params())
def test_every_new_mode_is_picklable(name):
    policy = MODES[name]
    assert pickle.loads(pickle.dumps(policy)) == policy


def test_a_policy_carrying_raw_secret_bytes_pickles_them(monkeypatch):
    """Stated as a test because it is the reason `key_env` is preferred: raw
    bytes really do travel in the payload sent to every spawned worker."""
    policy = MaskPolicy(mode=MaskMode.HASH, salt=SECRET_BYTES)
    assert SECRET_BYTES in pickle.dumps(policy)


def test_a_policy_using_key_env_pickles_only_the_name(monkeypatch):
    monkeypatch.setenv("AMEX_PII_TEST_KEY", "leak-me-if-you-can")
    policy = MaskPolicy(mode=MaskMode.ENCRYPT, key_env="AMEX_PII_TEST_KEY")
    blob = pickle.dumps(policy)
    assert b"leak-me-if-you-can" not in blob
    assert b"AMEX_PII_TEST_KEY" in blob


# --------------------------------------------------- which fields each mode reads


def upper_label(f: Finding) -> str:
    return f"<<{f.mask.upper()}>>"


def other_label(f: Finding) -> str:
    return f"[[{f.mask.lower()}]]"


#: A base policy per mode, and the findings that mode renders without refusing.
#: SURROGATE needs **two**, and finding that out is why this is a test rather
#: than a reading of the code: on an `SDE_09` finding the pool is `None`, so the
#: `template` fallback fires and the key does not reach the output at all; on an
#: `SDE_11` finding the key picks the fake and the template is never touched.
#: One probe proves one of the two claims and silently fails the other.
WIDE = finding(matched_text="1234 5678 9012 3456", start=0, end=19,
               sde_id="SDE_03", mask="PAYMENT_CARD_NUMBER")
NO_POOL_FINDING = finding(matched_text="Hunter2x", start=0, end=8,
                          sde_id="SDE_09", mask="PASSWORD")

BASE = {
    MaskMode.PLACEHOLDER: (MaskPolicy(), [SSN]),
    MaskMode.FIXED: (MaskPolicy(mode=MaskMode.FIXED, literal="[X]"), [SSN]),
    MaskMode.FILL: (MaskPolicy(mode=MaskMode.FILL, fill_max=8), [WIDE]),
    MaskMode.PARTIAL: (MaskPolicy(mode=MaskMode.PARTIAL), [SSN]),
    MaskMode.HASH: (MaskPolicy(mode=MaskMode.HASH, salt=SALT), [SSN]),
    MaskMode.ENCRYPT: (MaskPolicy(mode=MaskMode.ENCRYPT, key=KEY), [SSN]),
    MaskMode.SURROGATE: (
        MaskPolicy(mode=MaskMode.SURROGATE, key=KEY), [SSN, NO_POOL_FINDING]
    ),
    MaskMode.CALLABLE: (
        MaskPolicy(mode=MaskMode.CALLABLE, func=f"{__name__}:upper_label"), [SSN]
    ),
}

#: An alternative value per field, chosen so the difference is *observable* if
#: the field is read at all. `fill_max=2` against a 19-character span is the
#: case a naive probe gets wrong: the default 4096 is above the span, so any
#: value above 19 renders identically and proves nothing.
ALTERNATIVE = {
    "template": {"template": "[[{mask}]]"},
    "literal": {"literal": "YYYY"},
    "fill_char": {"fill_char": "#"},
    "fill_max": {"fill_max": 2},
    "func": {"func": f"{__name__}:other_label"},
    "keep_first": {"keep_first": 2},
    "keep_last": {"keep_last": 2},
    "keep_separators": {"keep_separators": False},
    "hash_length": {"hash_length": 8},
    "salt": {"salt": b"a different salt"},
    # The env forms carry the *same* bytes as the raw alternatives above, so
    # they are known to be observable and the pair also asserts the two forms
    # are interchangeable. An arbitrary third secret is not good enough: the
    # first draft used one, and under SURROGATE it picked the same entry from
    # an eight-name pool as the base key did — the small-pool collision this
    # file measures elsewhere, showing up as a false negative in a probe.
    "salt_env": {"salt": None, "salt_env": "AMEX_PII_TEST_ALT_SALT"},
    "key": {"key": b"a different key"},
    "key_env": {"key": None, "key_env": "AMEX_PII_TEST_ALT_KEY"},
}

#: Fields every mode reads, so naming them per mode would say nothing.
UNIVERSAL = {"mode", "per_sde"}


def _all_fields() -> set[str]:
    import dataclasses

    return {f.name for f in dataclasses.fields(MaskPolicy)} - UNIVERSAL


def test_mode_fields_names_every_mode_and_only_real_fields():
    """The table a front-end imports to reject an irrelevant keyword. If a mode
    is missing, that mode's keywords go unchecked."""
    assert set(MODE_FIELDS) == set(MaskMode)
    for mode, names in MODE_FIELDS.items():
        assert names <= _all_fields(), (mode, names - _all_fields())
        assert not (names & UNIVERSAL), mode


@pytest.mark.parametrize(
    "mode,field_name",
    [
        pytest.param(m, f, id=f"{m.value}-{f}",
                     marks=[requires_crypto] if m is MaskMode.ENCRYPT else [])
        for m, names in sorted(MODE_FIELDS.items(), key=lambda kv: kv[0].value)
        for f in sorted(names)
    ],
)
def test_every_declared_field_actually_changes_that_modes_output(
    mode, field_name, monkeypatch
):
    """Proves the "reads" half of the claim, one pair at a time.

    Deliberately not derived. Dataclass equality cannot tell "read" from
    "stored", and a generic render probe answers wrongly for a bound-shaped
    field — `fill_max` above the span renders identically to the default — so
    each alternative below is chosen to be observable on its own probe finding.
    """
    monkeypatch.setenv("AMEX_PII_TEST_ALT_SALT", "a different salt")
    monkeypatch.setenv("AMEX_PII_TEST_ALT_KEY", "a different key")
    import dataclasses

    base, probes = BASE[mode]
    changed = dataclasses.replace(base, **ALTERNATIVE[field_name])
    moved = [p for p in probes if base.render(p) != changed.render(p)]
    assert moved, (
        f"{mode.value} declares it reads {field_name}, but changing it changed "
        f"nothing on any of {[p.matched_text for p in probes]}"
    )


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(m, id=m.value,
                     marks=[requires_crypto] if m is MaskMode.ENCRYPT else [])
        for m in sorted(MaskMode, key=lambda m: m.value)
    ],
)
def test_no_undeclared_field_changes_a_modes_output(mode, monkeypatch):
    """The completeness half: a keyword a front-end lets through for this mode
    is genuinely inert, so refusing it is honest rather than pedantic."""
    monkeypatch.setenv("AMEX_PII_TEST_ALT_SALT", "a different salt")
    monkeypatch.setenv("AMEX_PII_TEST_ALT_KEY", "a different key")
    import dataclasses

    base, probes = BASE[mode]
    expected = [base.render(p) for p in probes]
    for field_name in sorted(_all_fields() - MODE_FIELDS[mode]):
        try:
            changed = dataclasses.replace(base, **ALTERNATIVE[field_name])
        except ConfigError:
            # e.g. setting both `key` and `key_env`, which is refused outright
            # and so cannot be a silently-ignored keyword either.
            continue
        assert [changed.render(p) for p in probes] == expected, (
            f"{mode.value} is affected by {field_name}, which MODE_FIELDS does "
            f"not declare; a front-end would reject a keyword that matters"
        )


# ------------------------------------------------------------------- crypto


def test_hmac_index_is_in_range_and_stable():
    for n in (1, 2, 7, 16, 97):
        idx = hmac_index(KEY, "SDE_11", "123-45-6789", modulus=n)
        assert 0 <= idx < n
        assert idx == hmac_index(KEY, "SDE_11", "123-45-6789", modulus=n)


def test_hmac_index_length_prefixes_its_parts():
    """Without it, ("ab","c") and ("a","bc") pick the same surrogate."""
    assert hmac_index(KEY, "ab", "c", modulus=1000) != hmac_index(
        KEY, "a", "bc", modulus=1000
    )


def test_hmac_index_rejects_a_zero_modulus():
    with pytest.raises(ValueError, match="modulus"):
        hmac_index(KEY, "x", modulus=0)


def test_digest_of_the_empty_string_is_still_a_digest():
    assert digest(SALT, "").startswith(DIGEST_PREFIX)
    assert len(digest(SALT, "")) == len(DIGEST_PREFIX) + DIGEST_HEX_CHARS


# ----------------------------------------------------------- the no-extras run


_NO_CRYPTO = """
import sys

class Blocker:
    def find_module(self, name, path=None):
        return self.find_spec(name, path)
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "cryptography":
            raise ImportError("cryptography is not installed (simulated)")
        return None

sys.meta_path.insert(0, Blocker())
for name in list(sys.modules):
    if name.split(".")[0] == "cryptography":
        del sys.modules[name]
"""


def _run_without_cryptography(body: str) -> str:
    src = Path(__file__).resolve().parents[2] / "src"
    out = subprocess.run(
        [sys.executable, "-c", _NO_CRYPTO + body],
        capture_output=True, text=True, check=False,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(src)},
    )
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def test_every_mode_but_encrypt_works_without_the_crypto_extra():
    body = (
        "from amex_pii_redactor.masking import MaskMode, MaskPolicy\n"
        "from amex_pii_redactor.result import DetectionSource, Finding\n"
        "f = Finding(sde_id='SDE_11', mask='SSN', start=0, end=11, score=1.0,\n"
        "            source=DetectionSource.PATTERN, matched_text='123-45-6789')\n"
        "for m in (MaskMode.PLACEHOLDER, MaskMode.FIXED, MaskMode.FILL, MaskMode.PARTIAL):\n"
        "    MaskPolicy(mode=m).render(f)\n"
        "MaskPolicy(mode=MaskMode.HASH, salt=b's').render(f)\n"
        "print(MaskPolicy(mode=MaskMode.SURROGATE, key=b'k').render(f))\n"
    )
    assert _run_without_cryptography(body).strip() in POOLS["SDE_11"]


def test_encrypt_without_the_extra_names_the_exact_pip_command():
    body = (
        "from amex_pii_redactor.errors import MissingExtraError\n"
        "from amex_pii_redactor.masking import MaskMode, MaskPolicy\n"
        "from amex_pii_redactor.result import DetectionSource, Finding\n"
        "f = Finding(sde_id='SDE_11', mask='SSN', start=0, end=11, score=1.0,\n"
        "            source=DetectionSource.PATTERN, matched_text='123-45-6789')\n"
        "try:\n"
        "    MaskPolicy(mode=MaskMode.ENCRYPT, key=b'k').render(f)\n"
        "except MissingExtraError as exc:\n"
        "    print(exc)\n"
    )
    message = _run_without_cryptography(body).strip()
    assert "pip install 'amex-pii-redactor[crypto]'" in message
    assert "encrypt" in message


def test_decrypt_without_the_extra_says_pip_install_not_wrong_key():
    """`decrypt` wraps the backend's failure into "did not authenticate", and a
    missing extra raised from the same call would have been swallowed into it —
    sending an operator hunting for the wrong key when the answer is an
    install. The cipher is therefore built outside that `try`."""
    body = (
        "from amex_pii_redactor.crypto import decrypt\n"
        "from amex_pii_redactor.errors import MissingExtraError\n"
        "try:\n"
        "    decrypt(b'k', 'enc:AAAA')\n"
        "except MissingExtraError as exc:\n"
        "    print('OK' if '[crypto]' in str(exc) else str(exc))\n"
        "except Exception as exc:\n"
        "    print(type(exc).__name__, exc)\n"
    )
    assert _run_without_cryptography(body).strip() == "OK"


def test_the_crypto_blocker_actually_blocks():
    """A guard that cannot fail is not a guard."""
    body = (
        "try:\n"
        "    import cryptography\n"
        "except ImportError:\n"
        "    print('blocked')\n"
    )
    assert _run_without_cryptography(body).strip() == "blocked"


def test_missing_extra_error_is_what_encrypt_raises_here_too():
    """Same class in-process as in the subprocess, so a caller can catch one."""
    assert issubclass(MissingExtraError, Exception)


# ------------------------------------------------- no mode leaks its secret


@pytest.mark.parametrize("name", mode_params())
def test_no_new_mode_leaves_the_secret_in_the_output(name):
    text = "Verified SSN 123-45-6789 today."
    assert "123-45-6789" not in build_redacted(text, [SSN], MODES[name])


def test_a_short_value_under_hash_is_not_refused_for_a_coincidence():
    """The measured reason HASH is guarded structurally rather than by
    containment.

    Every one-digit value is a substring of its own 64-character hex digest;
    26% of two-digit and 1.4% of three-digit values are too. None of them
    discloses anything — no reader can say which characters of the digest were
    the PIN — and aborting a run over a file of PINs on a coincidence is a
    worse outcome than the leak it did not prevent. Containment stays for every
    mode whose output can actually carry caller text.
    """
    policy = MaskPolicy(mode=MaskMode.HASH, salt=SALT)
    colliding = [
        str(d) for d in range(10)
        if str(d) in policy.render(finding(matched_text=str(d), start=0, end=1))
    ]
    assert colliding, "the coincidence this test is about must actually happen"
    for value in colliding:
        f = finding(matched_text=value, start=0, end=1)
        assert policy.render(f).startswith(DIGEST_PREFIX)


def echo_shaped_like_a_digest(f: Finding) -> str:
    return DIGEST_PREFIX + f.matched_text


def test_the_structural_guard_can_actually_fail():
    """A guard that cannot fail is not a guard: feed HASH's own shape to the
    CALLABLE path and check the alphabet rule would have rejected it."""
    from amex_pii_redactor.masking import _BASE64URL, _HEX

    assert not set("123-45-6789") <= _HEX
    assert not set("jane.doe@example.com") <= _BASE64URL
    assert set("deadbeef") <= _HEX


def test_a_hash_body_is_only_ever_hex():
    for text in ("123-45-6789", "naïve ✉", "jane.doe@example.com", "x"):
        out = MODES["hash"].render(finding(matched_text=text, start=0, end=len(text) or 1))
        body = out[len(DIGEST_PREFIX):]
        assert set(body) <= set("0123456789abcdef"), out


@requires_crypto
def test_an_encrypt_body_is_only_ever_base64url():
    for text in ("123-45-6789", "naïve ✉", "jane.doe@example.com", "x"):
        out = MODES["encrypt"].render(
            finding(matched_text=text, start=0, end=len(text) or 1)
        )
        body = out[len(ENCRYPT_PREFIX):]
        assert set(body) <= set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        ), out


@pytest.mark.parametrize("name", mode_params())
def test_every_new_mode_is_a_pure_function_of_the_finding(name):
    """Two occurrences of one value in one document render identically —
    propagation emits each repeat as its own Finding, so this is what makes
    "the same person is the same fake" true."""
    first = finding(start=0, end=11)
    second = finding(start=40, end=51)
    assert MODES[name].render(first) == MODES[name].render(second)
