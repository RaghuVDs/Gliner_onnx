"""RedactOptions: everything about *one call*, in one object.

Kept separate from :class:`RedactorConfig` on purpose. That object configures
detection and is shipped to process-pool workers; this one configures a single
operation and has no business travelling with a Redactor.

## Why the mask policy is here too

Until 0.3 this object was "everything about *reading and writing a file*", and
``mask`` was on :class:`RedactorConfig` only. That made choosing a redaction
style a *construction* step — build a config, build a Redactor, then call —
and there was no way to redact the same document two ways without loading the
model twice.

The split that survives is not file-vs-rendering, it is **per-Redactor vs
per-call**. A mask policy is per-call: it decides nothing about detection, it
never reaches a pool worker, and two calls on one Redactor may legitimately
want different ones. So it lives with the other per-call settings, and the
config's ``mask`` becomes the default for calls that do not state one.

There is exactly one reader — :func:`driver.drive` — and it prefers this field
over ``redactor.config.mask_policy``. ``None`` means "no per-call policy", so
every call written before 0.3 renders through the config policy byte for byte.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..errors import ConfigError
from ..masking import MaskPolicy
from .dataframe import TypedWriteBack
from .io.limits import Limits
from .io.newline import NewlinePolicy

#: Default HTML elements whose text is markup or code, not prose.
DEFAULT_SKIP_TAGS = frozenset({"script", "style"})

#: Default HTML attributes that carry human-visible values.
DEFAULT_HTML_ATTRIBUTES = frozenset(
    {"alt", "content", "label", "placeholder", "title", "value"}
)


@dataclass(frozen=True)
class ReportOptions:
    """What the findings report is allowed to contain.

    The default is a salted digest of every matched value, never the value.
    An audit file listing one line per SSN in the input is a *higher* severity
    asset than the file that was just redacted, and it is the file most likely
    to be mailed around, checked into a ticket, or left on a share.
    """

    include_units: bool = True
    """Record a per-unit entry for every unit that had a finding."""
    include_plaintext_values: bool = False
    """Put the matched secrets in the report in the clear. The parameter is
    named for what it does so that no one enables it by accident."""
    salt: bytes | None = None
    """Digest salt. ``None`` generates a fresh one per report and does not
    record it: an unsalted or salt-published SHA-256 of an SSN is reversible
    by brute force in seconds — the space is only 10^9. Pass a salt only when
    digests must be comparable across runs, and treat it as a secret."""
    max_units: int | None = 100_000
    """Cap on per-unit entries, so a 1M-row file with a finding in every row
    cannot turn a bounded-memory run into an unbounded one."""

    def __post_init__(self) -> None:
        if self.max_units is not None and self.max_units < 1:
            raise ConfigError(f"report max_units must be >= 1, got {self.max_units}")
        if self.salt is not None and not isinstance(self.salt, bytes):
            raise ConfigError("report salt must be bytes")


@dataclass(frozen=True)
class RedactOptions:
    """One file operation's settings."""

    format: str | None = None
    """Force an adapter by name, skipping extension and magic dispatch."""
    encoding: str | None = None
    errors: str = "strict"
    newline: NewlinePolicy = NewlinePolicy.PRESERVE
    trust_extension: bool = False
    """Accept the extension when the content's magic bytes disagree with it.
    Off by default: reading an xlsx as CSV is a silent whole-file leak."""
    warn_on_zero_findings: bool = True
    """A non-empty file with no findings is usually a clean file and
    occasionally a parse that quietly produced nothing. Say so either way."""
    collect_output: bool | None = None
    """Return the redacted document in the result. ``None`` collects only when
    no output path was given — collecting a streamed file defeats the point."""
    convert_to: str | None = None
    """Write the redacted document in a *different* format.

    Only meaningful for an input format that has no writer (`xls`: xlrd 2.x
    reads only). There the choice is convert or analyze, and it has to be the
    caller's, because writing something that is not an `.xls` where an `.xls`
    was asked for is a broken pipeline discovered downstream."""
    limits: Limits = field(default_factory=Limits)
    report: ReportOptions = field(default_factory=ReportOptions)

    batch_units: int = 20_000
    batch_chars: int = 262_144
    """Batch bounds. Both are memory knobs, not accuracy knobs: a group is
    never split across batches, so no unit's neighbours depend on where a
    batch boundary happens to land."""

    csv_delimiter: str | None = None
    """``None`` sniffs the dialect from the head of the file."""
    csv_quotechar: str = '"'
    csv_has_header: bool | None = None
    """``None`` sniffs. Getting this wrong costs the header row's context for
    every value below it, so it is worth overriding when you know."""

    html_skip_tags: frozenset[str] = DEFAULT_SKIP_TAGS
    html_attributes: frozenset[str] = DEFAULT_HTML_ATTRIBUTES
    xml_scan_attributes: bool = True

    frame_typed_writeback: TypedWriteBack = TypedWriteBack.RETYPE
    """What to do when a finding lands in a dataframe column whose dtype
    cannot hold a mask. See :mod:`adapters.dataframe` for why ``retype`` is
    the default and what the other two cost. Never "skip": leaving the value
    in place while the report says it was found is the one answer that is
    wrong in both directions at once."""
    frame_scan_index: bool | None = None
    """Scan the dataframe's index. ``None`` scans any index the caller
    supplied and skips a generated ``RangeIndex``, which cannot hold data."""

    allow_empty_input: bool = False
    """Accept an input with nothing in it. Off by default in
    :func:`redact_any`: a zero-byte file, an empty frame and a stream at EOF
    all produce a flawless zero-finding run, which is indistinguishable from a
    clean pass over real data and is usually a pipeline that lost its input."""

    mask: MaskPolicy | None = None
    """How this one call renders its findings. ``None`` — the default — uses
    the redactor's ``config.mask_policy``, which is what every call written
    before this field existed keeps doing.

    A :class:`MaskPolicy` and nothing else. :func:`route.redact_any` accepts a
    mode string, a ``"module:qualname"`` and mode-specific keywords and turns
    them into one of these; a string reaching *here* would have to be resolved
    somewhere with no view of which parameters the caller also passed, which
    is where a mask parameter goes quietly missing."""

    def __post_init__(self) -> None:
        if self.batch_units < 1:
            raise ConfigError(f"batch_units must be >= 1, got {self.batch_units}")
        if self.batch_chars < 1:
            raise ConfigError(f"batch_chars must be >= 1, got {self.batch_chars}")
        if self.csv_delimiter is not None and len(self.csv_delimiter) != 1:
            raise ConfigError(
                f"csv_delimiter must be one character, got {self.csv_delimiter!r}"
            )
        if len(self.csv_quotechar) != 1:
            raise ConfigError(
                f"csv_quotechar must be one character, got {self.csv_quotechar!r}"
            )
        if not isinstance(self.newline, NewlinePolicy):
            object.__setattr__(self, "newline", NewlinePolicy(self.newline))
        if not isinstance(self.frame_typed_writeback, TypedWriteBack):
            try:
                object.__setattr__(
                    self,
                    "frame_typed_writeback",
                    TypedWriteBack(self.frame_typed_writeback),
                )
            except ValueError as exc:
                raise ConfigError(
                    f"frame_typed_writeback must be one of "
                    f"{[p.value for p in TypedWriteBack]}, got "
                    f"{self.frame_typed_writeback!r}"
                ) from exc
        for name in ("html_skip_tags", "html_attributes"):
            value = getattr(self, name)
            if not isinstance(value, frozenset):
                object.__setattr__(self, name, frozenset(value))
        if self.mask is not None and not isinstance(self.mask, MaskPolicy):
            raise ConfigError(
                f"mask must be a MaskPolicy, got {type(self.mask).__name__}. "
                f"redact_any(source, mask='fill', ...) accepts a mode name and "
                f"its parameters and builds one; this field is the built policy."
            )


#: Used whenever a caller does not pass options.
DEFAULT_OPTIONS = RedactOptions()
