"""`redact_any` — one front door, and the refusal that makes it safe.

A caller with a file uses :func:`redact_path`; one with a document in memory
uses :func:`redact_bytes`; one with text uses ``Redactor.redact``; one with a
dataframe uses :func:`redact_frame`. That is four functions to know before you
can redact anything, and the cost of knowing the wrong one is not a
``TypeError`` — hand a CSV *path* to the text API and it redacts twenty-one
characters, reports zero findings, returns cleanly, and the file it names is
untouched. This module exists so there is one function that cannot be called
wrongly in that direction.

## Detection

``Path`` is a file. ``bytes`` is a document. An object with ``read`` is a
stream. An object with ``columns``/``shape``/``index`` is a dataframe. None of
those four is ambiguous, and each routes to the machinery that already exists.

``str`` is the whole problem.

## The ambiguous `str`

``redact_any(r, "customer_data.csv")`` and ``redact_any(r, "Call Sarah on
555-0100")`` are the same type. The two wrong answers are not the same size:

* **Filename read as text.** Twenty-one characters are scanned, no finding is
  possible, the report says zero, the run is green — and the file is still
  sitting there in the clear. Nothing downstream can tell this apart from a
  file that was genuinely clean. This is the *undetectable* failure, and it is
  the same one :func:`registry.resolve` refuses a wrong-magic file over.
* **Text read as a filename.** ``FileNotFoundError``. Loud, immediate,
  attributable, and fixed by one keyword.

So the rule is asymmetric on purpose:

1. ``kind=`` wins outright. Two words from the caller settle it forever.
2. A `str` that **names an existing file** is that file. Checked *first*,
   before any judgement about shape: a string that reads as prose and also
   names a real file is rare enough to warn about and too dangerous to read
   as prose. Asking about shape first looks like the same rule and is not —
   it routes ``"cvv"`` as text with a file called ``cvv`` sitting right
   there, which is the leak this module exists to close.
3. A `str` that is **shaped like a path and names nothing** is
   :class:`AmbiguousInputError`. Not text — because the overwhelmingly likely
   reading of ``"report.csv"`` is a file, and the overwhelmingly likely reason
   it is missing is a bug in the caller's path handling, which redacting the
   string would hide behind a clean report.
4. Everything else is text.

"Shaped like a path" is deliberately narrow, because rule 3 is a refusal and a
refusal that fires on ordinary prose is a broken function: a single line, no
surrounding whitespace, under 1024 characters, and *either* a suffix that some
adapter claims *or* no whitespace at all plus a directory separator. ``"the
ratio was 1.5"`` has a suffix (``.5``) that no adapter claims. ``"See
/var/tmp/x.csv for details"`` has whitespace and no adapter-claimed suffix at
its end. Both are text, and no keyword is needed to say so.

## The empty inputs

A zero-byte file, an empty frame, a stream at EOF and a directory each get
their own refusal, because each of the first three otherwise produces a
*flawless* run: no findings, no warnings, a result that reads as success. That
is the signature this module is arranged to prevent, so it is refused at the
door rather than reported at the end. ``RedactOptions(allow_empty_input=True)``
accepts it for a caller who really does expect empty batches.

Note that :func:`redact_path` itself keeps its old behaviour on a zero-byte
file — it returns an empty redaction. The stricter bar belongs to the door
that had to *guess* what it was given: it has less information about the
caller's intent than a function that was handed a ``Path`` and asked to read
it, and the extra strictness is what buys back the guess.

## The mask, and the parameters that must not go quietly missing

``mask=`` picks how findings are rendered *for this call*: a mode name
(``"partial"``), a ``"module:qualname"`` callable, or a whole
:class:`masking.MaskPolicy`. Mode-specific keywords — ``keep_last=4`` — are
collected into that policy.

Two rules, and both exist for the same failure. A mask parameter that is
accepted and then ignored produces a run that completes, reports success, and
renders the document the way somebody else chose; nothing downstream can tell
that from the redaction the caller asked for.

1. **A keyword that is not a field of `MaskPolicy` is a `ConfigError`**, read
   off the dataclass rather than listed here, so a mode added later brings its
   parameters with it and this module needs no change. ``keeplast=4`` is
   refused by name.
2. **A keyword the chosen mode does not read is a `ConfigError`**, where this
   module knows what the mode reads — see :data:`MODE_PARAMETERS`, which is a
   declaration and therefore an open world. A mode this module has never heard
   of takes its keywords unchecked rather than being refused: refusing would
   make every new mode unusable from the front door until someone edited this
   file, and the keyword still reaches the policy either way.

Nothing about a mode is spelled out in this module's control flow: a string
becomes a mode through ``MaskMode(value)``, so ``mask="whatever-lands-next"``
works the day the mode does.

## The redactor argument

``redactor`` is optional. Omitted, a process-wide cached default is used, so
``redact_any("call John, SSN 123-45-6789")`` is the whole program. Passing your
own is still how you control cores, reuse a loaded model, or run two configs at
once — see :func:`default_redactor` for what the cache costs and when it is
rebuilt.

Both spellings are accepted positionally: ``redact_any(source)`` and the older
``redact_any(redactor, source)``. They are told apart by *type*, not by
position count alone, and a ``Redactor`` is not one of the five things this
function redacts, so the two can never collide.
"""
from __future__ import annotations

import dataclasses
import enum
import os
import threading
import warnings
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from ..catalog.registry import SDE_REGISTRY
from ..errors import (
    AmbiguousInputError,
    ConfigError,
    EmptyInputError,
    UnsupportedInputError,
)
from ..masking import MODE_FIELDS, MaskMode, MaskPolicy
from . import registry
from .dataframe import describe_frame, is_frame, is_pandas_frame
from .options import DEFAULT_OPTIONS, RedactOptions
from .redact import redact_bytes, redact_frame, redact_path

if TYPE_CHECKING:
    from ..engine import Redactor
    from .driver import FileRedactionResult

#: Longest `str` that will even be considered as a path. Every filesystem in
#: use caps a path far below this; a longer string is prose by construction.
MAX_PATH_CHARS = 1024


class InputKind(str, enum.Enum):
    """What :func:`redact_any` was given, or what it was told it was given."""

    AUTO = "auto"
    PATH = "path"
    TEXT = "text"
    BYTES = "bytes"
    STREAM = "stream"
    FRAME = "frame"


class AmbiguousInputWarning(UserWarning):
    """A `str` was routed as a file on the strength of the file existing.

    Warned rather than refused: the string did not look like a path, so the
    caller may well have meant the text — but a file of that exact name is
    there, and reading it is the answer that cannot leak. The result names the
    file it read, so the mistake is visible; this makes it visible sooner.
    """


#: Sentinel for "this argument was not supplied". ``None`` cannot serve: it is
#: a legal ``filename`` and would be a legal ``source`` for a caller who meant
#: to pass one and computed it wrong — which must reach :func:`classify` and
#: be refused by name, not be mistaken for an omission.
_UNSET: Any = object()


# ---------------------------------------------------------------- the mask


#: Which :class:`masking.MaskPolicy` fields each mode reads, keyed by mode
#: *value* so the lookup is a string miss rather than an ``AttributeError``
#: when a mode this module predates comes past.
#:
#: A **declaration, not a derivation.** Which fields a mode reads is decided
#: inside ``MaskPolicy.render``, and there is no sound way to ask a frozen
#: dataclass that question from out here: every field is stored whatever the
#: mode, so equality cannot tell, and rendering a probe finding to see whether
#: the value mattered gives a false refusal for any bound-shaped parameter
#: (a ``fill_max`` above the probe's width renders identically to the default
#: and would be reported as ignored).
#:
#: So a mode absent from this table gets **no relevance check** — its keywords
#: are still collected into the policy, and the mode itself still decides what
#: to do with them. Adding a mode without adding a line here costs the check,
#: not the feature. Rule 1 (the keyword must be a real ``MaskPolicy`` field)
#: is derived and applies to every mode, known or not.
#:
#: Sourced from :data:`masking.MODE_FIELDS` rather than restated here. The
#: declaration belongs beside the ``render`` branch that reads the fields, and a
#: second hand-maintained copy is how the two drift: two of the rows are
#: counter-intuitive from this side of the boundary — ``partial`` reads
#: ``fill_char`` but *not* ``fill_max`` (its output is always the value's own
#: width, so there is nothing to bound), and ``surrogate`` reads ``template``
#: (the fallback for an SDE with no pool). Both are pinned by tests in
#: ``masking``'s suite.
MODE_PARAMETERS: Mapping[str, frozenset[str]] = {
    mode.value: fields for mode, fields in MODE_FIELDS.items()
}

#: Read by every mode, because ``render`` consults it before it looks at the
#: mode at all.
UNIVERSAL_PARAMETERS = frozenset({"per_sde"})


def mask_parameters() -> frozenset[str]:
    """Every keyword :func:`redact_any` will fold into a mask policy.

    Derived from ``MaskPolicy``'s fields, minus ``mode`` — which is what
    ``mask=`` itself says, and accepting both spellings would leave two
    settings for one thing and no rule for which wins.
    """
    return frozenset(f.name for f in dataclasses.fields(MaskPolicy)) - {"mode"}


def build_mask_policy(
    mask: MaskPolicy | MaskMode | str | None,
    params: Mapping[str, Any] | None = None,
) -> MaskPolicy | None:
    """Turn ``mask`` plus its mode-specific keywords into one policy.

    Returns ``None`` for the one case that means "say nothing about
    rendering": ``mask=None`` with no keywords. Everything else either
    produces a policy or raises :class:`ConfigError` naming the parameter that
    was wrong — never a policy that quietly drops what it was given.
    """
    given = dict(params or {})
    if mask is not None and not isinstance(mask, (MaskPolicy, MaskMode, str)):
        raise ConfigError(
            f"mask must be a mode name, a 'module:qualname' string or a "
            f"MaskPolicy, got {type(mask).__name__}."
        )
    if isinstance(mask, MaskPolicy):
        if given:
            raise ConfigError(
                f"mask=MaskPolicy(...) is already a complete policy, and "
                f"{_listed(given)} {_were(given)} passed alongside it. Which "
                f"one wins would be invisible at the call site, so neither "
                f"does: set {_them(given)} on the MaskPolicy, or pass a mode "
                f"name instead of a policy."
            )
        return mask
    accepted = mask_parameters()
    unknown = sorted(k for k in given if k not in accepted)
    if mask is None:
        if not given:
            return None
        if unknown:
            # Neither a keyword of the function that was called nor a field of
            # the policy. Overwhelmingly a misspelling, and swallowing it into
            # a policy that then ignores it is how `output_paths=` writes no
            # file and reports success.
            raise ConfigError(
                f"{_listed(unknown)} {_were(unknown)} neither a redact_any "
                f"keyword nor a mask parameter. Mask parameters: "
                f"{', '.join(sorted(accepted))}."
            )
        raise ConfigError(
            f"{_listed(given)} {_were(given)} given without mask=, so nothing "
            f"would read {_them(given)} and the document would render in "
            f"whatever style the redactor's config already had — a run that "
            f"succeeds and is masked the way you did not ask for. Name the "
            f"mode too: mask='<mode>'."
        )

    if unknown:
        hint = " (mode is what mask= says)" if "mode" in unknown else ""
        raise ConfigError(
            f"{_listed(unknown)} {_were(unknown)} not a mask "
            f"parameter{hint}. redact_any folds these into the policy: "
            f"{', '.join(sorted(accepted))}."
        )

    mode, implied = _mode_of(mask)
    if implied and "func" in given:
        raise ConfigError(
            f"mask={mask!r} already names the function to call, and func="
            f"{given['func']!r} names another one. Pass one of the two."
        )
    merged = {**implied, **given}
    _refuse_parameters_the_mode_ignores(mode, merged)
    if "per_sde" in merged:
        merged["per_sde"] = _coerce_per_sde(merged["per_sde"])
    return MaskPolicy(mode=mode, **merged)


def _mode_of(mask: MaskMode | str) -> tuple[Any, dict[str, Any]]:
    """``(mode, fields the spelling implies)`` for a mode name or a func spec.

    ``MaskMode(value)`` is the whole mode lookup, so every mode the enum has
    ever gained or will gain resolves here without a line being written. The
    colon is what separates the two spellings, and no mode name contains one.
    """
    if isinstance(mask, MaskMode):
        return mask, {}
    text = str(mask)
    try:
        return MaskMode(text), {}
    except ValueError:
        pass
    if ":" in text:
        module_name, _, attr = text.partition(":")
        if not module_name.strip() or not attr.strip():
            # `MaskPolicy` accepts this and `render` refuses it, which means a
            # document with no findings would run green on a spec that can
            # never work. The shape is free to check here, so it is.
            half = "module" if not module_name.strip() else "name"
            raise ConfigError(
                f"mask={text!r} is not a 'module:qualname' spec — the {half} "
                f"half is empty. Nothing would resolve it, and a document "
                f"that happened to have no findings would not notice."
            )
        return MaskMode.CALLABLE, {"func": text}
    raise ConfigError(
        f"unknown mask mode {text!r}. Modes: "
        f"{', '.join(m.value for m in MaskMode)}. A callable mask is written "
        f"'module:qualname' — the colon is what tells the two apart."
    )


def _refuse_parameters_the_mode_ignores(mode: Any, given: Mapping[str, Any]) -> None:
    declared = MODE_PARAMETERS.get(getattr(mode, "value", mode))
    if declared is None:
        # A mode newer than this module. See MODE_PARAMETERS: unchecked, not
        # dropped — the keyword is still folded into the policy below.
        return
    ignored = sorted(set(given) - declared - UNIVERSAL_PARAMETERS)
    if not ignored:
        return
    reads = sorted(declared | UNIVERSAL_PARAMETERS)
    raise ConfigError(
        f"mask={getattr(mode, 'value', mode)!r} does not read "
        f"{_listed(ignored)}, so passing "
        f"{_them(ignored)} would configure nothing and the document would "
        f"render as if {_they(ignored)} had never been written. This mode "
        f"reads: {', '.join(reads)}."
    )


def _coerce_per_sde(per_sde: Any) -> dict[str, MaskPolicy]:
    """Accept ``{"SDE_03": "fill"}`` as well as ``{"SDE_03": MaskPolicy(...)}``.

    The SDE ids are checked against the registry, because a per-SDE override
    on an id that does not exist never fires and never says so — the same
    silent no-op the mode-parameter rules above exist for. Only policies built
    *here* are checked; a ``MaskPolicy`` constructed directly is the sibling
    validation in :mod:`masking`, not this module's business.
    """
    if not isinstance(per_sde, Mapping):
        raise ConfigError(
            f"per_sde must be a mapping of SDE id to policy, got "
            f"{type(per_sde).__name__}"
        )
    out: dict[str, MaskPolicy] = {}
    for sde_id, value in per_sde.items():
        if sde_id not in SDE_REGISTRY:
            raise ConfigError(
                f"per_sde names unknown SDE id {sde_id!r}, which no finding "
                f"can ever carry — the override would never fire and nothing "
                f"would report that it had not."
            )
        if value is None:
            raise ConfigError(
                f"per_sde[{sde_id!r}] is None. Drop the entry to leave that "
                f"SDE on the outer policy."
            )
        built = build_mask_policy(value)
        assert built is not None  # only mask=None returns None
        out[sde_id] = built
    return out


def _listed(names) -> str:
    quoted = [f"{name}=" for name in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted)


def _were(names) -> str:
    return "was" if len(names) == 1 else "were"


def _them(names) -> str:
    return "it" if len(names) == 1 else "them"


def _they(names) -> str:
    return "it" if len(names) == 1 else "they"


# ------------------------------------------------------- the cached redactor


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_REDACTOR: Redactor | None = None
_DEFAULT_PID: int | None = None


def default_redactor() -> Redactor:
    """The ``Redactor`` :func:`redact_any` uses when it is not given one.

    **Cached for the life of the process, and never closed on its own.** It
    owns an ONNX session and a one-thread executor, both of which take real
    time to build, and the whole point of the argument being optional is that
    a one-liner does not pay that twice. Nothing here can know when the caller
    has finished, so nothing here guesses: :func:`close_default_redactor`
    releases it, and a process that never calls it releases everything at
    exit, the way it would for any other module-level object.

    Built under a lock, so two threads racing the first call get one session
    rather than two — the second would load the model again and then be
    dropped on the floor.

    **Rebuilt after a fork.** An ONNX session inherited across ``fork`` is the
    deadlock :mod:`parallel` spawns to avoid, and a child that redacts through
    the front door would otherwise be using the parent's. The pid is checked,
    and a stale instance is abandoned rather than closed: the handles it names
    belong to the parent.

    It is a plain ``Redactor()`` on default config. A caller who needs anything
    else — fewer cores, a different threshold, ML off — passes their own, which
    is also the only way to hold one open across calls deliberately.
    """
    global _DEFAULT_REDACTOR, _DEFAULT_PID
    from ..engine import Redactor as _Redactor

    pid = os.getpid()
    with _DEFAULT_LOCK:
        if _DEFAULT_REDACTOR is None or _DEFAULT_PID != pid:
            _DEFAULT_REDACTOR = _Redactor()
            _DEFAULT_PID = pid
        return _DEFAULT_REDACTOR


def close_default_redactor() -> None:
    """Release the cached default. Safe at any time; a no-op when unused.

    The next :func:`redact_any` without a ``redactor`` builds a fresh one.
    """
    global _DEFAULT_REDACTOR, _DEFAULT_PID

    with _DEFAULT_LOCK:
        stale, _DEFAULT_REDACTOR, _DEFAULT_PID = _DEFAULT_REDACTOR, None, None
    if stale is not None:
        stale.close()


def redact_any(
    source_or_redactor: Any = _UNSET,
    legacy_source: Any = _UNSET,
    /,
    *,
    redactor: Redactor | None = None,
    source: Any = _UNSET,
    kind: InputKind | str = InputKind.AUTO,
    filename: str | Path | None = None,
    output_path: str | Path | None = None,
    options: RedactOptions = DEFAULT_OPTIONS,
    media_type: str | None = None,
    mask: MaskPolicy | MaskMode | str | None = None,
    **mask_params: Any,
) -> FileRedactionResult:
    """Redact anything this library can read, and refuse anything it cannot.

    Accepts a filesystem path, raw ``bytes``, a file-like object, a pandas
    ``DataFrame``, and plain text. Always returns a
    :class:`driver.FileRedactionResult` carrying the same
    :class:`report.FindingsReport` every file adapter produces — the redacted
    document is in ``redacted_text``, ``redacted_bytes`` or ``redacted_frame``
    according to what went in.

    ::

        redact_any(source)                                # cached default
        redact_any(source, redactor=r)                    # your own
        redact_any(r, source)                             # the pre-0.3 order
        redact_any(source, mask="fill", fill_char="#")
        redact_any(source, mask=MaskPolicy(...))          # full control
        redact_any(source, mask="mypkg.masks:render")     # a callable

    ``kind=`` forces the interpretation and is the documented way past the
    ambiguity in both directions: ``kind="text"`` scans a string that looks
    like a filename, ``kind="path"`` opens one that does not.

    ``mask=`` renders this call and beats the redactor's ``config.mask``.
    Omitted, nothing about rendering changes — which is what makes an existing
    call byte-identical. A keyword that is not a mask parameter, or one the
    chosen mode does not read, is a :class:`ConfigError` naming it; see this
    module's docstring for why that is worth a refusal.
    """
    # The mask is settled first: it is pure argument checking, and resolving
    # the target may *build* a Redactor. A misspelled parameter should not
    # cost an ONNX session before it is refused.
    policy = build_mask_policy(mask, mask_params)
    engine, document = _resolve_target(
        source_or_redactor, legacy_source, redactor, source
    )
    if policy is not None:
        if options.mask is not None and options.mask is not policy:
            raise ConfigError(
                "mask= and RedactOptions(mask=...) both name a policy for this "
                "call. Whichever lost would be a mask somebody configured and "
                "nothing applied, so neither wins: pass one of the two."
            )
        options = dataclasses.replace(options, mask=policy)
    declared = InputKind(kind)
    resolved = classify(document) if declared is InputKind.AUTO else declared
    return _dispatch(
        engine,
        document,
        resolved,
        # A caller who wrote kind="path" has already answered the question the
        # ambiguity warning asks. Warning them anyway is how a warning stops
        # being read, which costs the one case it exists for.
        declared=declared is not InputKind.AUTO,
        filename=filename,
        output_path=output_path,
        options=options,
        media_type=media_type,
    )


def _resolve_target(
    first: Any, second: Any, redactor: Redactor | None, source: Any
) -> tuple[Redactor, Any]:
    """Sort the two accepted spellings into ``(redactor, source)``.

    Told apart by **type**, not by how many arguments arrived: a ``Redactor``
    is not a path, bytes, a stream, a frame or text, so it can never be the
    document, and a document can never be mistaken for the engine. Every
    ambiguity is therefore a duplicate rather than a guess, and each one
    raises naming both spellings — the alternative is a silently preferred
    argument, and the one that lost would be a redactor whose config, cores
    and loaded model the run did not use.
    """
    from ..engine import Redactor as _Redactor

    if second is not _UNSET:
        if not isinstance(first, _Redactor):
            raise TypeError(
                f"redact_any(a, b) is the pre-0.3 order and means "
                f"redact_any(redactor, source), but the first argument is a "
                f"{type(first).__name__}, not a Redactor. Pass the source "
                f"alone — redact_any(source) — or name the keyword you meant."
            )
        _refuse_duplicate(redactor, source)
        return first, second
    if first is not _UNSET:
        if isinstance(first, _Redactor):
            if source is _UNSET:
                raise TypeError(
                    "redact_any(redactor) was given a Redactor and nothing to "
                    "redact. Pass the document too: redact_any(redactor, "
                    "source), or redact_any(source) to use the cached default."
                )
            if redactor is not None:
                raise TypeError("redactor= was given twice")
            return first, source
        if source is not _UNSET:
            raise TypeError(
                "redact_any got a source positionally and source= as well; "
                "pass one of the two."
            )
        return redactor if redactor is not None else default_redactor(), first
    if source is _UNSET:
        raise TypeError(
            "redact_any needs something to redact: a path, bytes, a file-like "
            "object, a pandas DataFrame or text."
        )
    return redactor if redactor is not None else default_redactor(), source


def _refuse_duplicate(redactor: Redactor | None, source: Any) -> None:
    if redactor is not None:
        raise TypeError("redactor= was given twice")
    if source is not _UNSET:
        raise TypeError(
            "redact_any got a source positionally and source= as well; pass "
            "one of the two."
        )


def classify(source: Any) -> InputKind:
    """What kind of input this is, or :class:`AmbiguousInputError`.

    Separated from the dispatch so the decision can be tested on its own —
    every branch here is a security decision, and one tested only through a
    redaction is one tested through a lot of machinery that could mask it.
    """
    if isinstance(source, PurePath):
        return InputKind.PATH
    if isinstance(source, (bytes, bytearray, memoryview)):
        return InputKind.BYTES
    if isinstance(source, str):
        return _classify_str(source)
    if hasattr(source, "read"):
        return InputKind.STREAM
    if is_frame(source):
        return InputKind.FRAME
    raise UnsupportedInputError(
        f"redact_any cannot tell what a {type(source).__name__} is. It accepts a "
        f"path (str or Path), raw bytes, a file-like object with .read(), a "
        f"pandas DataFrame, or text. Pass kind= to say which of those this is."
    )


def _classify_str(text: str) -> InputKind:
    """Path or text — the one call in this library that is a genuine guess.

    The order is the whole design, and it is *existence first*. Asking "does
    this look like a path?" first and only then "is it there?" reads as the
    same rule and is not: it routes `"cvv"` as text even when a file called
    `cvv` is sitting in the working directory, which is the leak this module
    exists to close. A file that is there is the strongest evidence available
    and it is checked before any judgement about shape.
    """
    if _could_be_a_name(text) and _is_existing_file(text):
        return InputKind.PATH
    if not looks_like_path(text):
        # Prose. Note that a directory named by prose lands here and is
        # scanned as text, deliberately: this library has no directory input,
        # so "meant a directory" cannot be a leak the way "meant a file" is,
        # and refusing every string that happens to match a folder name would
        # be a refusal on ordinary text for nothing.
        return InputKind.TEXT
    if _is_directory(text):
        raise AmbiguousInputError(
            f"{text!r} is a directory. redact_any redacts one document; a "
            f"directory is a traversal policy — which files, how deep, what to "
            f"do about symlinks — and guessing one would silently skip files "
            f"nobody would notice were skipped. Iterate it yourself and pass "
            f"each path."
        )
    raise AmbiguousInputError(
        f"{text!r} is shaped like a filename but nothing of that name exists. "
        f"Refusing to guess: reading it as text scans {len(text)} characters, "
        f"reports zero findings and returns cleanly, which is exactly what a "
        f"successful redaction of a clean file looks like — so if it really was "
        f"a path, the file ships unredacted and nothing downstream can tell. "
        f"Pass kind='text' to scan the string itself, or kind='path' to get a "
        f"FileNotFoundError naming it."
    )


def _could_be_a_name(text: str) -> bool:
    """Whether it is worth asking the filesystem about this string at all.

    A cheap gate in front of one ``stat``. Multi-line and very long strings
    are excluded because no filesystem holds such a name, and because
    ``Path(...).is_file()`` on a 40 KB string raises ``OSError`` on most
    platforms rather than answering.
    """
    return bool(
        text
        and len(text) <= MAX_PATH_CHARS
        and "\n" not in text
        and "\r" not in text
        and "\x00" not in text
    )


def looks_like_path(text: str) -> bool:
    """Whether a `str` is shaped like a filename rather than like prose.

    Narrow by design: a false positive here becomes a refusal on ordinary
    text, which would make the front door unusable for its commonest input.
    Two shapes qualify, and both are ones prose does not take —

    * an extension **some adapter claims**: `.csv`, `.json`, `.xlsx`. A
      sentence ending "1.5" has a suffix too, and no adapter claims `.5`.
    * a directory separator with **no whitespace anywhere**: `/var/data/x`.
      Prose that mentions a path has spaces around it; a path does not have
      spaces in the middle of it often enough to matter, and when it does the
      caller has `kind="path"`.
    """
    if not _could_be_a_name(text) or text != text.strip():
        return False
    if registry.claims_extension(PurePath(text).suffix):
        return True
    separators = {"/", os.sep, os.altsep or "/"}
    return any(sep in text for sep in separators) and not any(
        ch.isspace() for ch in text
    )


def _is_existing_file(text: str) -> bool:
    try:
        return Path(text).is_file()
    except OSError:  # pragma: no cover - platform-dependent name limits
        return False


def _is_directory(text: str) -> bool:
    try:
        return Path(text).is_dir()
    except OSError:  # pragma: no cover - platform-dependent name limits
        return False


# ------------------------------------------------------------------ routing


def _dispatch(
    redactor: Redactor,
    source: Any,
    kind: InputKind,
    *,
    declared: bool,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    if kind is InputKind.PATH:
        return _route_path(
            redactor, source, declared=declared, output_path=output_path,
            options=options, media_type=media_type,
        )
    if kind is InputKind.FRAME:
        if not is_pandas_frame(source):
            raise UnsupportedInputError(
                f"{describe_frame(source)} presents as a dataframe but this "
                f"library implements and tests only pandas. Convert it "
                f"explicitly — polars and pyarrow both offer .to_pandas() — so "
                f"that the conversion, and what it does to each column's type, "
                f"is a decision you made."
            )
        if output_path is not None:
            # Refused rather than ignored. A frame has no serialization this
            # library owns — csv, parquet and feather are all defensible and
            # all lossy in different places — so writing one would be choosing
            # a format on the caller's behalf. Ignoring the argument is worse
            # still: the call returns cleanly, the report looks right, and no
            # file appears where the pipeline's next step expects one.
            raise UnsupportedInputError(
                f"output_path={output_path!r} was given for a dataframe, which "
                f"has no on-disk form this library picks for you: to_csv, "
                f"to_parquet and to_feather lose different things. Take "
                f"result.redacted_frame and write it yourself, so the format "
                f"and its trade-offs are yours."
            )
        return redact_frame(redactor, source, options=options)
    if kind is InputKind.BYTES:
        return _route_bytes(
            redactor, bytes(source), filename=filename, output_path=output_path,
            options=options, media_type=media_type,
        )
    if kind is InputKind.STREAM:
        return _route_stream(
            redactor, source, filename=filename, output_path=output_path,
            options=options, media_type=media_type,
        )
    return _route_text(
        redactor, source, filename=filename, output_path=output_path,
        options=options, media_type=media_type,
    )


def _route_path(
    redactor: Redactor,
    source: Any,
    *,
    declared: bool = False,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: no such file. redact_any will not fall back to scanning "
            f"the path as text — that reports zero findings and returns "
            f"cleanly, so a mistyped path would look exactly like a clean file."
        )
    if path.is_dir():
        raise AmbiguousInputError(
            f"{path} is a directory, not a document. Iterate it and pass each "
            f"file: which files, how deep and what to do about symlinks are "
            f"decisions this function must not make on your behalf."
        )
    if not options.allow_empty_input and path.stat().st_size == 0:
        raise EmptyInputError(
            f"{path} is zero bytes. Redacting it reports zero findings and "
            f"returns cleanly, which is indistinguishable from a clean pass "
            f"over a real document — and an empty file usually means the step "
            f"that was supposed to write it did not. Pass "
            f"RedactOptions(allow_empty_input=True) if empty is expected."
        )
    if not declared and isinstance(source, str) and not looks_like_path(source):
        warnings.warn(
            f"{source!r} does not look like a filename, but a file of that "
            f"exact name exists and it was redacted as a file. Pass "
            f"kind='text' if you meant the string itself.",
            AmbiguousInputWarning,
            stacklevel=4,
        )
    return redact_path(
        redactor, path, output_path=output_path, options=options,
        media_type=media_type,
    )


def _route_bytes(
    redactor: Redactor,
    data: bytes,
    *,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    if not options.allow_empty_input and not data:
        raise EmptyInputError(
            "zero bytes were passed. There is nothing to scan, and reporting "
            "zero findings over nothing is indistinguishable from reporting "
            "zero findings over a clean document. Pass "
            "RedactOptions(allow_empty_input=True) if empty is expected."
        )
    return redact_bytes(
        redactor, data, filename=filename, output_path=output_path,
        options=options, media_type=media_type,
    )


def _route_stream(
    redactor: Redactor,
    stream: Any,
    *,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    """Read a file-like object, then treat it as the document it holds.

    A stream is **materialized**, and that is stated rather than discovered: a
    file-like object need not be seekable, need not be a file, and offers no
    way to size itself in advance, so none of the streaming adapters' bounded
    reads are available over one. A caller who needs the streaming guarantee
    has a path, and :func:`redact_path` is where the guarantee lives.

    The name comes from ``stream.name`` when there is one, because a
    ``open("customers.csv")`` carries its extension and an extension is the
    only thing separating a `.csv` from a `.tsv`. It is still checked against
    the content, exactly as a real file's would be.
    """
    hint = filename if filename is not None else _stream_name(stream)
    data = stream.read()
    if isinstance(data, str):
        # Already decoded, by whatever the caller opened it with. Encoding it
        # to UTF-8 loses nothing (UTF-8 is total over `str`) and lets the byte
        # path do format dispatch unchanged; `encoding=` is overridden rather
        # than honoured because there is no longer a byte stream for it to
        # describe, and applying it here would re-decode text that is already
        # text.
        options = _already_decoded(options)
        data = data.encode("utf-8")
    elif isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    elif not isinstance(data, bytes):
        raise UnsupportedInputError(
            f"{type(stream).__name__}.read() returned "
            f"{type(data).__name__}; a stream must yield str or bytes."
        )
    if not options.allow_empty_input and not data:
        raise EmptyInputError(
            f"{_origin(hint, stream)}: read() returned nothing — the stream is "
            f"empty or already at EOF. Scanning nothing reports zero findings "
            f"and returns cleanly, which is exactly what a clean document "
            f"reports, so a stream someone forgot to seek(0) would ship "
            f"unredacted. Pass RedactOptions(allow_empty_input=True) if an "
            f"empty stream is expected."
        )
    return redact_bytes(
        redactor, data, filename=hint, output_path=output_path, options=options,
        media_type=media_type,
    )


def _route_text(
    redactor: Redactor,
    text: str,
    *,
    filename: str | Path | None,
    output_path: str | Path | None,
    options: RedactOptions,
    media_type: str | None,
) -> FileRedactionResult:
    """Scan a string as a document.

    Routed through the byte path rather than through ``Redactor.redact`` so
    that one input type does not get a different result shape, a different
    report, or a different set of format rules from every other one.

    **A bare string is prose, not a document of unknown format.** With no
    ``filename`` and no explicit ``format=``, the `text` adapter is forced
    rather than letting the content sniff run. The sniff fires on a leading
    ``{`` or ``[``, and the strings that start that way are at least as often
    a log line as they are JSON::

        [2024-01-01 10:00:00] INFO ssn 123-45-6789

    which sniffs as JSON, fails to parse, and raises MalformedDocumentError on
    input that was never malformed. Bytes keep the sniff, because bytes came
    from a file or a socket and their format really is unknown; a `str` came
    from a variable. A caller who does have a JSON string says so in one
    keyword — ``filename="x.json"`` or ``format="json"`` — and gets the key
    paths as field context, which is worth having and worth asking for.
    """
    if not options.allow_empty_input and not text:
        raise EmptyInputError(
            "the string is empty. Scanning nothing reports zero findings and "
            "returns cleanly, which is what a clean document also reports. "
            "Pass RedactOptions(allow_empty_input=True) if empty is expected."
        )
    options = _already_decoded(options)
    if filename is None and options.format is None and media_type is None:
        import dataclasses

        options = dataclasses.replace(options, format="text")
    return redact_bytes(
        redactor, text.encode("utf-8"), filename=filename,
        output_path=output_path, options=options, media_type=media_type,
    )


def _already_decoded(options: RedactOptions) -> RedactOptions:
    """Options for input that arrived as `str` and was encoded here.

    The bytes handed to the byte path are UTF-8 because this module just made
    them UTF-8, so the encoding is known rather than detected. A caller's own
    ``encoding=`` described bytes that no longer exist and is left in place
    only because silently discarding a setting is worse than a stated one
    being redundant — the probe honours an explicit encoding, and a caller who
    wrote ``encoding="latin-1"`` next to a `str` has a mistake worth seeing.
    """
    if options.encoding is not None:
        return options
    import dataclasses

    return dataclasses.replace(options, encoding="utf-8")


def _stream_name(stream: Any) -> str | None:
    name = getattr(stream, "name", None)
    return name if isinstance(name, str) and not name.startswith("<") else None


def _origin(hint: str | Path | None, stream: Any) -> str:
    return str(hint) if hint is not None else f"<{type(stream).__name__}>"
