"""Rendering findings into redacted text.

The mask a reader sees is a *policy* decision, separate from the SDE a detector
identified. `Finding.mask` stays the semantic token (``SSN``) so the audit trail
keeps its meaning; :class:`MaskPolicy` decides how that token is rendered:

    input                 SSN 123-45-6789
    placeholder (default) SSN <SSN>
    fixed "****"          SSN ****            text gets shorter
    fill  "*"             SSN ***********     length preserved
    callable              whatever you return

Length preservation matters for fixed-width and column-aligned data, where a
shorter mask shifts every column after it. It is **format-preserving, not
privacy-maximising**: an 11-character fill is recognisably an SSN and a
16-character fill a card number, so the shape of the secret survives even
though its value does not.
"""
from __future__ import annotations

import enum
import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .errors import ConfigError
from .result import Finding


class MaskMode(str, enum.Enum):
    """How a finding's mask text is produced."""

    PLACEHOLDER = "placeholder"
    """``template`` filled with the SDE's mask token — ``<SSN>``."""
    FIXED = "fixed"
    """A constant string, regardless of what was matched or how long it was."""
    FILL = "fill"
    """``fill_char`` repeated to the width of the original span."""
    CALLABLE = "callable"
    """A user function resolved from ``"module:qualname"``."""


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
        for sde_id, policy in self.per_sde.items():
            if not isinstance(policy, MaskPolicy):
                raise ConfigError(f"per_sde[{sde_id!r}] must be a MaskPolicy")

    def render(self, finding: Finding) -> str:
        """The text that replaces ``finding``'s span."""
        policy = self.per_sde.get(finding.sde_id, self)
        if policy is not self:
            return policy.render(finding)

        if self.mode is MaskMode.PLACEHOLDER:
            return self.template.format(mask=finding.mask)
        if self.mode is MaskMode.FIXED:
            return self.literal
        if self.mode is MaskMode.FILL:
            return self.fill_char * min(finding.end - finding.start, self.fill_max)
        out = _resolve_func(self.func or "")(finding)
        if not isinstance(out, str):
            raise ConfigError(
                f"mask func {self.func!r} returned {type(out).__name__}, expected str"
            )
        if finding.matched_text and finding.matched_text in out:
            raise ConfigError(
                f"mask func {self.func!r} echoed the matched text back into the "
                f"output, which would defeat redaction"
            )
        return out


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
