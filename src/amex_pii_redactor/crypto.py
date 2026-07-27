"""One hashing scheme, one encryption scheme, one way to reach a secret.

Three primitives live here, and they live *together* on purpose. Before this
module the package hashed a value in exactly one place — the findings report —
and adding a `hash` mask mode would have made two. Two hashing schemes in one
package is the failure where a report digest and a mask digest of the same SSN
disagree, and an auditor cannot join them; :func:`digest` is the single scheme
both call.

What each primitive gives up:

- :func:`digest` is **one-way**. Nobody can reverse it, including you. It is
  also only as strong as its salt: an SSN has 10^9 possible values, so an
  unsalted or published-salt digest of one is a formality to invert.
- :func:`encrypt` is **reversible and deterministic**. Deterministic is the
  point — equal inputs give equal tokens, so a join on a redacted column still
  works — and it is also the whole cost: the token is a stable pseudonym, so
  frequency analysis over a corpus survives redaction. AES-SIV
  (RFC 5297) is the mode that makes deterministic encryption a *defined*
  operation rather than a nonce-reuse bug. The ciphertext is 16 bytes longer
  than the plaintext and nothing pads it, so **the token's length reveals the
  plaintext's byte length exactly**. That is a real leak for a variable-length
  element (a name, an address) and a non-leak for a fixed-width one (an SSN).
- :func:`hmac_index` is a **deterministic choice**, not a cipher. It is how a
  surrogate pool is indexed; it does not hide anything by itself, because the
  pool is public and small. What it buys is that the mapping from value to fake
  cannot be reproduced without the key.

Secrets are reached one way only, through :func:`resolve_secret`, which prefers
an environment variable *name* over raw bytes. The name is what travels in the
pickled ``RedactorConfig`` sent to a spawned pool worker; the bytes are
resolved inside each process, so the secret is never serialised.

``cryptography`` is an optional extra and is imported inside
:func:`_cipher`, never at module scope — ``import amex_pii_redactor`` must keep
working on the three core dependencies.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
from typing import Any

from .errors import ConfigError

#: Digest prefix, so a consumer can tell a hash from a value at a glance.
DIGEST_PREFIX = "sha256:"

#: Ciphertext prefix, likewise, and it also tells a reader the value is
#: recoverable — which a digest is not.
ENCRYPT_PREFIX = "enc:"

#: The hex digest is 64 characters. ``hash_length`` truncates it.
DIGEST_HEX_CHARS = 64

#: Personalisation for the SIV key derivation, so the same secret used as a
#: report salt and as an encryption key does not produce related material.
_SIV_PERSON = b"amex-pii-siv"

#: Domain separator for :func:`hmac_index`, same reasoning.
_INDEX_INFO = b"amex-pii-surrogate"

#: Derived AES-SIV objects, keyed by the caller's raw key. Bounded: the key set
#: in one process is one or two, and an unbounded dict keyed by secret material
#: is not something to leave growing.
_CIPHERS: dict[bytes, Any] = {}
_CIPHER_CACHE_MAX = 8


def digest(salt: bytes, text: str, *, length: int | None = None) -> str:
    """``sha256:`` + the hex SHA-256 of ``salt || utf8(text)``.

    The one hashing scheme in the package. ``length`` truncates the hex digest
    for readability, and truncation is a real cost rather than a display
    choice: at *n* hex characters the digest carries 4*n bits, so a collision
    appears among roughly ``2 ** (2 * n)`` distinct values. Eight characters
    is 32 bits and collides at about 77 000 distinct values — well inside one
    file's worth of card numbers — while the full 64 does not collide.

    The salt is not optional and not generated here. A per-call random salt
    would make the same document render differently on every run, which is
    exactly the property a redacted artifact is supposed to have.
    """
    hexed = hashlib.sha256(salt + text.encode("utf-8")).hexdigest()
    if length is not None:
        hexed = hexed[:length]
    return DIGEST_PREFIX + hexed


def hmac_index(key: bytes, *parts: str, modulus: int) -> int:
    """A deterministic index in ``[0, modulus)`` from ``key`` and ``parts``.

    Parts are length-prefixed before hashing, so ``("ab", "c")`` and
    ``("a", "bc")`` cannot select the same surrogate — the same reason
    ``cache._feed`` length-prefixes its components.
    """
    if modulus < 1:
        raise ValueError(f"modulus must be >= 1, got {modulus}")
    mac = hmac.new(key, _INDEX_INFO, hashlib.sha256)
    for part in parts:
        blob = part.encode("utf-8")
        mac.update(len(blob).to_bytes(8, "big"))
        mac.update(blob)
    return int.from_bytes(mac.digest(), "big") % modulus


def resolve_secret(raw: bytes | None, env: str | None, *, what: str) -> bytes:
    """The secret bytes for ``what``, from an env var name or from raw bytes.

    ``env`` holds the *name* of an environment variable, read in the process
    that renders — so the secret does not enter the pickled config that reaches
    a spawned worker, and does not enter a traceback that prints one.

    Setting both forms is refused rather than resolved by precedence. A caller
    who set both has one of them doing nothing, and which one is dead is not
    something to leave to a rule nobody reads.
    """
    if raw is not None and env is not None:
        raise ConfigError(
            f"set {what} or {what}_env, not both; with both set one of them is "
            f"silently unused and there is no way to tell which from the output"
        )
    if env is not None:
        if not env:
            raise ConfigError(f"{what}_env must name an environment variable, got ''")
        value = os.environ.get(env)
        if value is None:
            raise ConfigError(
                f"{what}_env names {env!r}, which is not set in this process; "
                f"the variable is read where the mask is rendered, so it must "
                f"also be set in pool workers and in any subprocess"
            )
        if not value:
            raise ConfigError(f"environment variable {env!r} is empty")
        return value.encode("utf-8")
    if raw is not None:
        if not raw:
            raise ConfigError(f"{what} must be non-empty bytes")
        return raw
    raise ConfigError(
        f"no {what} configured: pass {what}_env='SOME_VAR' (preferred, keeps the "
        f"secret out of the pickled config) or {what}=b'...'"
    )


def encrypt(key: bytes, text: str) -> str:
    """``enc:`` + base64url of the deterministic AES-SIV ciphertext of ``text``.

    Deterministic: the same key and the same text always give the same token,
    which is what lets two redacted extracts join on a redacted column. The
    padding ``=`` is stripped so the token is safe in a CSV, a URL and a
    filename without quoting.
    """
    blob = _cipher(key).encrypt(text.encode("utf-8"), None)
    return ENCRYPT_PREFIX + base64.urlsafe_b64encode(blob).decode("ascii").rstrip("=")


def decrypt(key: bytes, token: str) -> str:
    """Recover the plaintext from a token :func:`encrypt` produced.

    A reversible mode nobody can reverse is not reversible, so this ships
    beside it rather than being left to the caller to reimplement. AES-SIV
    authenticates, so a token altered by one character does not decrypt to
    something plausible — it refuses.
    """
    if not token.startswith(ENCRYPT_PREFIX):
        raise ConfigError(
            f"not an encrypted token: expected a {ENCRYPT_PREFIX!r} prefix, got {token[:16]!r}"
        )
    body = token[len(ENCRYPT_PREFIX):]
    try:
        blob = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
    except (binascii.Error, ValueError) as exc:
        raise ConfigError(f"encrypted token is not valid base64url: {exc}") from exc
    # Built outside the try on purpose: a missing extra raises MissingExtraError
    # from here, and swallowing that into "did not authenticate" would send an
    # operator hunting for the wrong key when the answer is a pip install.
    cipher = _cipher(key)
    try:
        plain = cipher.decrypt(blob, None)
    except Exception as exc:  # InvalidTag, and anything the backend raises
        raise ConfigError(
            "encrypted token did not authenticate under this key: either the key "
            "is not the one that produced it or the token has been altered"
        ) from exc
    return plain.decode("utf-8")


def _cipher(key: bytes) -> Any:
    """An ``AESSIV`` for ``key``, built once per process per key."""
    hit = _CIPHERS.get(key)
    if hit is not None:
        return hit
    # Lazy: the extra must not be imported by `import amex_pii_redactor`.
    from .adapters.extras import require

    aead = require(
        "cryptography.hazmat.primitives.ciphers.aead",
        extra="crypto",
        fmt="the 'encrypt' mask mode",
    )
    cipher = aead.AESSIV(_siv_key(key))
    if len(_CIPHERS) >= _CIPHER_CACHE_MAX:
        _CIPHERS.clear()
    _CIPHERS[key] = cipher
    return cipher


def _siv_key(key: bytes) -> bytes:
    """A 64-byte AES-SIV key from arbitrary caller key material.

    AES-SIV accepts 32, 48 or 64 bytes and a caller's key is a passphrase, an
    environment variable or 16 bytes from a vault. Deriving rather than
    requiring an exact length means no caller has to pad, and personalising the
    derivation means the same secret used as a report salt does not also become
    the cipher key.
    """
    return hashlib.blake2b(key, digest_size=64, person=_SIV_PERSON).digest()
