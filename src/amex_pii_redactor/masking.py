"""Rendering findings into redacted text.

The mask a reader sees is a *policy* decision, separate from the SDE a detector
identified. `Finding.mask` stays the semantic token (``SSN``) so the audit trail
keeps its meaning; :class:`MaskPolicy` decides how that token is rendered:

    input                 SSN 123-45-6789
    placeholder (default) SSN <SSN>
    fixed "****"          SSN ****                 text gets shorter
    fill  "*"             SSN ***********          length preserved
    partial               SSN ***-**-6789          length preserved, suffix kept
    hash                  SSN sha256:9f2a…c41b     one-way, joinable
    encrypt               SSN enc:kR9dMvQx7TnAa2Lp reversible, joinable
    surrogate             SSN 666-14-2837          readable, deliberately invalid
    callable              whatever you return

Length preservation matters for fixed-width and column-aligned data, where a
shorter mask shifts every column after it. It is **format-preserving, not
privacy-maximising**: an 11-character fill is recognisably an SSN and a
16-character fill a card number, so the shape of the secret survives even
though its value does not.

The four modes below FILL each buy something back and each pay for it, and
what they pay is the thing to read before choosing one — `docs/redaction-types.md`
is the long version:

- ``PARTIAL`` deliberately keeps part of the secret. It is the only mode that
  does, which is why it is the only one with a *bounded retention* rule rather
  than the flat "must not contain the match" rule the others get: a
  ``keep_last`` that covers the whole span is refused, at render time, on the
  value it would have leaked.
- ``HASH`` is one-way and only as strong as its salt, so the salt is required
  and never generated for you — a fresh salt per run would make the same
  document render differently every time.
- ``ENCRYPT`` is reversible on purpose, which means the secret still exists;
  it has moved into the key. The token's length also reveals the plaintext's
  byte length, because nothing pads it.
- ``SURROGATE`` is the only mode whose output is meant to read as data. The
  fakes are deliberately invalid so nothing downstream can transact one, and
  they are drawn from a small pool, so two different people can share a fake.

Every mode except ``PLACEHOLDER``, ``FIXED`` and ``FILL`` needs secret
material. It is reached through ``salt`` / ``salt_env`` / ``key`` / ``key_env``
and never appears in ``repr``: this dataclass overrides the generated one for
that single reason.
"""
from __future__ import annotations

import enum
import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields

from .catalog import SDE_REGISTRY
from .crypto import (
    DIGEST_HEX_CHARS,
    DIGEST_PREFIX,
    ENCRYPT_PREFIX,
    digest,
    encrypt,
    resolve_secret,
)
from .errors import ConfigError
from .result import Finding
from .surrogates import surrogate


class MaskMode(str, enum.Enum):
    """How a finding's mask text is produced."""

    PLACEHOLDER = "placeholder"
    """``template`` filled with the SDE's mask token — ``<SSN>``."""
    FIXED = "fixed"
    """A constant string, regardless of what was matched or how long it was."""
    FILL = "fill"
    """``fill_char`` repeated to the width of the original span."""
    PARTIAL = "partial"
    """``keep_first``/``keep_last`` characters kept, the rest filled —
    ``***-**-6789``. The only mode that retains part of the secret."""
    HASH = "hash"
    """``sha256:`` + a salted digest. One-way; equal values stay equal."""
    ENCRYPT = "encrypt"
    """``enc:`` + a deterministic AES-SIV token. Reversible with the key."""
    SURROGATE = "surrogate"
    """A deliberately invalid stand-in drawn from a per-SDE pool."""
    CALLABLE = "callable"
    """A user function resolved from ``"module:qualname"``."""


#: What a mode cannot be *constructed* without, as opposed to
#: :data:`MODE_FIELDS`, which is what it *reads*. Every mode appears, most with
#: nothing, and a guard test asserts the exhaustiveness — so a new mode is a
#: deliberate entry here rather than a silent omission.
#:
#: The distinction is not cosmetic. ``PLACEHOLDER`` reads ``template`` and has
#: a usable default; ``HASH`` reads ``salt`` and has none, because a default
#: salt is a published salt and an unsalted SHA-256 of an SSN is reversible by
#: brute force in seconds — the space is only 10^9.
#:
#: Each entry names the field a caller supplies directly. Where an ``_env``
#: twin exists, either satisfies the requirement; ``__post_init__`` enforces
#: that through :func:`crypto.resolve_secret`, which is also where the
#: "set both" case is refused rather than resolved by precedence.
#:
#: This exists because a test parametrized over ``MaskMode`` has to know what
#: each mode needs in order to build one, and hardcoding that list is how it
#: goes stale: the version that hardcoded ``CALLABLE`` — correct when four
#: modes existed and all but one needed nothing — broke the day ``HASH``
#: landed, in a merge where neither author could see the other's tree.
MODE_REQUIRES: dict[MaskMode, frozenset[str]] = {
    MaskMode.PLACEHOLDER: frozenset(),
    MaskMode.FIXED: frozenset(),
    MaskMode.FILL: frozenset(),
    MaskMode.PARTIAL: frozenset(),
    MaskMode.HASH: frozenset({"salt"}),
    MaskMode.ENCRYPT: frozenset({"key"}),
    MaskMode.SURROGATE: frozenset({"key"}),
    MaskMode.CALLABLE: frozenset({"func"}),
}

#: Modes whose secret material is a hashing salt.
_SALTED = frozenset(m for m, req in MODE_REQUIRES.items() if "salt" in req)

#: Modes whose secret material is a key.
_KEYED = frozenset(m for m, req in MODE_REQUIRES.items() if "key" in req)

#: The two modes whose output is an *encoding*, and the alphabet each body must
#: be drawn from. See ``MaskPolicy._refuse_echo`` for why these are guarded
#: structurally rather than by substring containment.
_HEX = frozenset("0123456789abcdef")
_BASE64URL = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)
_ENCODED_BODY = {MaskMode.HASH: _HEX, MaskMode.ENCRYPT: _BASE64URL}
_MODE_PREFIX = {MaskMode.HASH: DIGEST_PREFIX, MaskMode.ENCRYPT: ENCRYPT_PREFIX}

#: The :class:`MaskPolicy` fields each mode's ``render`` actually reads.
#:
#: Declared here rather than derived, because it cannot be derived: dataclass
#: equality cannot tell "read" from "stored", and probing by render gives false
#: answers for bound-shaped fields like ``fill_max``, where a value below the
#: bound produces the same output as the default. It lives beside ``render``
#: because that is the only function it describes, and a caller front-end that
#: wants to reject an irrelevant keyword — ``mask="partial", fill_char="#"`` is
#: relevant, ``mask="partial", fill_max=8`` is not — should import this rather
#: than keep a second copy in step.
#:
#: ``mode`` and ``per_sde`` are excluded: every mode reads both, so naming them
#: per mode says nothing. ``tests/unit/test_redaction_types.py`` proves each
#: declared field changes that mode's output and that no undeclared one does.
MODE_FIELDS: dict[MaskMode, frozenset[str]] = {
    MaskMode.PLACEHOLDER: frozenset({"template"}),
    MaskMode.FIXED: frozenset({"literal"}),
    MaskMode.FILL: frozenset({"fill_char", "fill_max"}),
    # PARTIAL fills with `fill_char` but has no width cap of its own: its output
    # is always exactly as wide as the value, so `fill_max` would have nothing
    # to bound.
    MaskMode.PARTIAL: frozenset(
        {"keep_first", "keep_last", "keep_separators", "fill_char"}
    ),
    MaskMode.HASH: frozenset({"hash_length", "salt", "salt_env"}),
    MaskMode.ENCRYPT: frozenset({"key", "key_env"}),
    # `template` is not a copy-paste slip: the six SDEs in `surrogates.NO_POOL`
    # have no pool on purpose and fall back to rendering the placeholder.
    MaskMode.SURROGATE: frozenset({"key", "key_env", "template"}),
    MaskMode.CALLABLE: frozenset({"func"}),
}


_FUNC_CACHE: dict[str, Callable[[Finding], str]] = {}


def _resolve_func(spec: str) -> Callable[[Finding], str]:
    """Import ``"package.module:name"`` and return the callable."""
    fn = _FUNC_CACHE.get(spec)
    if fn is not None:
        return fn
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ConfigError(
            f"mask func must be 'module:qualname', got {spec!r}"
        )
    try:
        module = importlib.import_module(module_name)
        obj = module
        for part in attr.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"cannot resolve mask func {spec!r}: {exc}") from exc
    if not callable(obj):
        raise ConfigError(f"mask func {spec!r} is not callable")
    _FUNC_CACHE[spec] = obj
    return obj


@dataclass(frozen=True)
class MaskPolicy:
    """How findings are rendered into redacted output.

    Frozen and picklable — it travels to process-pool workers inside
    ``RedactorConfig``, which is why ``func`` is an import string rather than a
    live callable. A lambda or closure cannot be pickled, so accepting one here
    would silently break the batch API at spawn time.
    """

    mode: MaskMode = MaskMode.PLACEHOLDER
    template: str = "<{mask}>"
    literal: str = "[REDACTED]"
    fill_char: str = "*"
    fill_max: int = 4096
    """Upper bound on a FILL mask, so a pathological span cannot emit megabytes."""
    func: str | None = None
    per_sde: Mapping[str, MaskPolicy] = field(default_factory=dict)
    """Per-SDE overrides; the nested policy is used whole for those findings."""

    # ------------------------------------------------------------- PARTIAL
    keep_last: int = 4
    """Trailing characters PARTIAL keeps. Four is the PCI convention for a card
    number and a debatable choice for an SSN — ``per_sde`` is how a stricter
    element gets a stricter rule."""
    keep_first: int = 0
    keep_separators: bool = True
    """Count positions over alphanumerics only and pass punctuation through, so
    ``123-45-6789`` becomes ``***-**-6789`` and a column does not shift. With
    this off, positions are counted over every character and everything not
    kept is filled: ``*******6789``."""

    # ---------------------------------------------------------------- HASH
    hash_length: int | None = None
    """Truncate the hex digest to this many characters. ``None`` keeps all 64.
    Truncation costs collision resistance — see :func:`crypto.digest`."""

    # ------------------------------------------------------------- secrets
    salt: bytes | None = None
    """HASH salt, as raw bytes. Prefer ``salt_env``: raw bytes are pickled into
    every spawned pool worker."""
    salt_env: str | None = None
    """The *name* of an environment variable holding the HASH salt, read in the
    process that renders. Preferred over ``salt``."""
    key: bytes | None = None
    """ENCRYPT/SURROGATE key, as raw bytes. Prefer ``key_env``."""
    key_env: str | None = None
    """The *name* of an environment variable holding the key. Preferred."""

    def __post_init__(self) -> None:
        if "{mask}" not in self.template:
            raise ConfigError("mask template must contain '{mask}'")
        if len(self.fill_char) != 1:
            raise ConfigError(f"fill_char must be one character, got {self.fill_char!r}")
        if self.fill_max < 1:
            raise ConfigError(f"fill_max must be >= 1, got {self.fill_max}")
        if self.mode is MaskMode.CALLABLE and not self.func:
            raise ConfigError("mode='callable' requires func='module:qualname'")
        if self.mode is MaskMode.FIXED and not self.literal:
            raise ConfigError("mode='fixed' requires a non-empty literal")
        if self.keep_first < 0 or self.keep_last < 0:
            raise ConfigError(
                f"keep_first and keep_last must be >= 0, got "
                f"keep_first={self.keep_first}, keep_last={self.keep_last}"
            )
        if self.hash_length is not None and not 1 <= self.hash_length <= DIGEST_HEX_CHARS:
            raise ConfigError(
                f"hash_length must be between 1 and {DIGEST_HEX_CHARS}, "
                f"got {self.hash_length}"
            )
        # Fail at configuration time, not on the first finding in a 2 GB file.
        if self.mode in _SALTED:
            resolve_secret(self.salt, self.salt_env, what="salt")
        if self.mode in _KEYED:
            resolve_secret(self.key, self.key_env, what="key")
        for sde_id, policy in self.per_sde.items():
            if sde_id not in SDE_REGISTRY:
                raise ConfigError(
                    f"per_sde contains unknown SDE id {sde_id!r}; a typo here "
                    f"never fires and the element is masked by the outer policy "
                    f"instead, with nothing in the output to say so"
                )
            if not isinstance(policy, MaskPolicy):
                raise ConfigError(f"per_sde[{sde_id!r}] must be a MaskPolicy")

    def __repr__(self) -> str:
        """The generated ``repr``, with secret bytes replaced by ``<set>``.

        ``RedactorConfig`` holds a policy and is interpolated into error
        messages and printed in tracebacks, so a frozen dataclass's generated
        ``repr`` is the one place this package actively does not want. The
        environment-variable *names* stay visible: they are not secrets and
        they are the first thing to check when a worker cannot find one.
        """
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("salt", "key"):
                parts.append(f"{f.name}={'<set>' if value is not None else 'None'}")
            else:
                parts.append(f"{f.name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def render(self, finding: Finding) -> str:
        """The text that replaces ``finding``'s span."""
        policy = self.per_sde.get(finding.sde_id, self)
        if policy is not self:
            return policy.render(finding)

        if self.mode is MaskMode.PLACEHOLDER:
            out = self.template.format(mask=finding.mask)
        elif self.mode is MaskMode.FIXED:
            out = self.literal
        elif self.mode is MaskMode.FILL:
            out = self.fill_char * min(finding.end - finding.start, self.fill_max)
        elif self.mode is MaskMode.PARTIAL:
            out = self._partial(finding)
        elif self.mode is MaskMode.HASH:
            out = digest(
                resolve_secret(self.salt, self.salt_env, what="salt"),
                finding.matched_text,
                length=self.hash_length,
            )
        elif self.mode is MaskMode.ENCRYPT:
            out = encrypt(
                resolve_secret(self.key, self.key_env, what="key"),
                finding.matched_text,
            )
        elif self.mode is MaskMode.SURROGATE:
            fake = surrogate(
                resolve_secret(self.key, self.key_env, what="key"),
                finding.sde_id,
                finding.matched_text,
            )
            # No pool for this SDE: a credential or a clinical statement, where
            # a plausible fake is worse than a label. See surrogates/_pools.py.
            out = fake if fake is not None else self.template.format(mask=finding.mask)
        else:
            out = _resolve_func(self.func or "")(finding)
            if not isinstance(out, str):
                raise ConfigError(
                    f"mask func {self.func!r} returned {type(out).__name__}, expected str"
                )
        self._refuse_echo(finding, out)
        return out

    # ------------------------------------------------------------- internals

    def _refuse_echo(self, finding: Finding, out: str) -> str:
        """Refuse output that still contains the whole matched value.

        The question this module's test file opens with is whether a policy can
        be configured, by accident or on purpose, so the redacted output still
        contains the secret. Before this it was asked of ``CALLABLE`` alone;
        every mode has to answer it, because a ``PARTIAL`` whose retention
        window covers the span, a ``fixed`` literal that happens to contain the
        match and a ``surrogate`` pool entry that collides with a real value are
        the same failure wearing three hats.

        ``HASH`` and ``ENCRYPT`` answer it a different way, and the reason is
        measured rather than asserted. Their output is a fixed alphabet — hex,
        or base64url — so a short plaintext turns up inside one *by
        coincidence*, disclosing nothing, since no reader can say which three of
        sixty-four hex characters were the CVV. Over 50 salts and all 2340
        pattern-path findings in the twelve corpora — 117 000 renders — a value
        appears inside its own digest **11 times**, 0.0094%, and inside its own
        ciphertext never. Eleven in fifty salts means roughly one salt in five
        would abort a full-corpus run; the offender is `615`, a three-digit
        security code, and a three-digit value is brute-forceable from any
        digest whose salt is known anyway. Synthetically the rate is 100% at one
        digit, 26% at two, 1.4% at three, 0.12% at four and 0% from six.

        So those two get a *structural* guard instead — prefix present, body
        drawn only from the encoding's alphabet — which cannot false-positive
        and still fails loudly if the transform ever stops transforming. The
        measurement is a regression lock in
        ``tests/adversarial/test_mask_echo.py``.
        """
        alphabet = _ENCODED_BODY.get(self.mode)
        if alphabet is not None:
            return self._refuse_unencoded(out, alphabet)
        if finding.matched_text and finding.matched_text in out:
            where = f"mask func {self.func!r}" if self.mode is MaskMode.CALLABLE else (
                f"mode={self.mode.value!r}"
            )
            hint = ""
            if self.mode is MaskMode.SURROGATE:
                # By far the likeliest cause, and not obvious from the message
                # alone: the pool picked the value it was handed, which happens
                # when the input is already this module's own output.
                hint = (
                    "; the pool selected the value it was given, which is what "
                    "happens when an already-redacted file is redacted again — "
                    "see docs/redaction-types.md, 'some surrogates are re-detected'"
                )
            raise ConfigError(
                f"{where} echoed the matched text back into the output, which "
                f"would defeat redaction{hint}"
            )
        return out

    def _refuse_unencoded(self, out: str, alphabet: frozenset[str]) -> str:
        """The HASH/ENCRYPT guard: the body must be nothing but the encoding.

        A digest that is pure hex and a token that is pure base64url cannot
        carry the plaintext, whatever the plaintext was — which is a stronger
        statement than "this particular value is not a substring", and one that
        does not depend on how long the value happened to be.
        """
        prefix = _MODE_PREFIX[self.mode]
        body = out[len(prefix):] if out.startswith(prefix) else None
        if not body or not set(body) <= alphabet:
            raise ConfigError(
                f"mode={self.mode.value!r} produced {out[:32]!r}, which is not a "
                f"{prefix!r}-prefixed {'hex digest' if prefix == DIGEST_PREFIX else 'base64url token'}; "
                f"refusing to emit it because only the encoding proves the value is gone"
            )
        return out

    def _partial(self, finding: Finding) -> str:
        """``123-45-6789`` -> ``***-**-6789``, refusing to keep the whole value.

        ``PARTIAL`` is the one mode that retains part of the secret by design,
        so it gets a *bounded* retention rule instead of an absolute one: the
        window has to leave something to mask. The check has to happen here and
        not in ``__post_init__`` because it depends on the value — ``keep_last=4``
        is a reasonable rule for a sixteen-digit card and is the whole of a
        four-digit security code, and the policy does not know which it will
        meet until it meets it.
        """
        value = finding.matched_text
        keep_first, keep_last = self.keep_first, self.keep_last
        maskable = [
            i for i, ch in enumerate(value)
            if ch.isalnum() or not self.keep_separators
        ]
        if keep_first + keep_last >= len(maskable):
            raise ConfigError(
                f"mode='partial' would keep {keep_first}+{keep_last} of the "
                f"{len(maskable)} maskable characters in a {len(value)}-character "
                f"{finding.mask} span, leaving nothing masked. Use per_sde to give "
                f"this element a narrower window or a different mode"
            )
        hidden = set(maskable[keep_first:len(maskable) - keep_last])
        return "".join(
            self.fill_char if i in hidden else ch for i, ch in enumerate(value)
        )


#: The default policy: ``<SSN>``-style placeholders.
DEFAULT_MASK_POLICY = MaskPolicy()


def build_redacted(
    original: str,
    findings: Sequence[Finding],
    policy: MaskPolicy | str = DEFAULT_MASK_POLICY,
) -> str:
    """Replace each finding's span with its rendered mask.

    ``findings`` must be start-sorted and non-overlapping — the contract
    :func:`resolution.resolve_overlaps` guarantees. A bare string is accepted
    for ``policy`` and treated as a placeholder template, so existing callers
    passing ``"<{mask}>"`` keep working.

    Single-pass segment join: never repeated ``str.replace``.
    """
    if isinstance(policy, str):
        policy = MaskPolicy(template=policy)
    if not findings:
        return original
    parts: list[str] = []
    cursor = 0
    for f in findings:
        if f.start < cursor:
            raise ValueError("findings must be non-overlapping and start-sorted")
        parts.append(original[cursor:f.start])
        parts.append(policy.render(f))
        cursor = f.end
    parts.append(original[cursor:])
    return "".join(parts)
