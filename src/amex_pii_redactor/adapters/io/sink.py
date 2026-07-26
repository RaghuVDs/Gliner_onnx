"""Where redacted output goes.

Writing in place, or writing straight to the destination path, means a crash
mid-file leaves a *partially redacted* file that still looks like output. The
sink writes to a sibling temporary file and `os.replace`s it into position
only after the last unit is written, so the destination is either the previous
content or the complete redaction — never a truncated mixture of the two.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Protocol, TextIO


class Sink(Protocol):
    """Somewhere an adapter can write its redacted document.

    Text or bytes: a spreadsheet has no `str` form, so the same temp-then-
    replace guarantee has to be available in both widths.
    """

    def __enter__(self) -> IO[Any]: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


class CollectingSink:
    """Buffers the whole output in memory; ``text`` holds it afterwards.

    Used when the caller wants the redacted document back rather than written
    to a path. It is the one sink that is *not* streaming-safe, which is why
    the driver only selects it when no output path was given.
    """

    def __init__(self) -> None:
        self._buf = io.StringIO()
        self.text: str | None = None

    def __enter__(self) -> TextIO:
        return self._buf

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.text = self._buf.getvalue()
        self._buf.close()


class AtomicTextSink:
    """Temp file beside the destination, then :func:`os.replace`.

    ``newline=""`` unconditionally: line endings are the newline policy's job,
    and letting the io layer translate them as well would apply the policy
    twice on Windows.
    """

    def __init__(self, path: str | Path, *, encoding: str = "utf-8") -> None:
        self.path = Path(path)
        self.encoding = encoding
        self._tmp: Path | None = None
        self._fh: TextIO | None = None

    def __enter__(self) -> TextIO:
        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True)
        # Same directory, so os.replace is a rename within one filesystem and
        # therefore atomic. /tmp may well be a different mount.
        self._tmp = directory / f".{self.path.name}.amexpii.{os.getpid()}.tmp"
        self._fh = open(self._tmp, "w", encoding=self.encoding, newline="")
        return self._fh

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._tmp is not None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if exc_type is None:
            os.replace(self._tmp, self.path)
        else:
            self._tmp.unlink(missing_ok=True)
        self._tmp = None


class CollectingBytesSink:
    """:class:`CollectingSink` for a format whose output is not text.

    A spreadsheet or a Parquet file has no `str` form, so the caller gets
    ``data`` and ``FileRedactionResult.redacted_bytes`` rather than
    ``redacted_text``. Keeping them separate attributes is deliberate: a
    caller that reaches for ``redacted_text`` on a binary format gets ``None``,
    not a mojibake string that looks like it worked.
    """

    def __init__(self) -> None:
        self._buf = io.BytesIO()
        self.data: bytes | None = None

    def __enter__(self) -> IO[bytes]:
        return self._buf

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.data = self._buf.getvalue()
        self._buf.close()


class AtomicBinarySink:
    """:class:`AtomicTextSink` for bytes. Same temp-then-replace guarantee.

    Binary formats need it more, not less: half a zip is not a spreadsheet
    that lost some rows, it is a file no reader will open at all.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._tmp: Path | None = None
        self._fh: IO[bytes] | None = None

    def __enter__(self) -> IO[bytes]:
        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True)
        self._tmp = directory / f".{self.path.name}.amexpii.{os.getpid()}.tmp"
        self._fh = open(self._tmp, "wb")
        return self._fh

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._tmp is not None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if exc_type is None:
            os.replace(self._tmp, self.path)
        else:
            self._tmp.unlink(missing_ok=True)
        self._tmp = None
