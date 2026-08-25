"""Spec § 7.11 / criterion 11 — strict read-bound on the preview locator.

The spec states: ``locate_preview_jpeg(path, head_read_bytes=N)`` must
not touch the rest of the file. Calling the locator must read at most N
bytes off disk.

The existing ``test_preview_locator.py::test_locate_is_read_bounded``
reads ``f.read(head_cap)`` itself and calls ``_from_bytes`` — that
proves the byte-array entry point is bounded by its caller, not that
the file-path entry point is bounded by its parameter. This test
closes that gap by instrumenting the actual byte-source the file-path
entry point uses.

Strategy: wrap ``builtins.open`` with a file-wrapper whose ``read`` /
``readinto`` / ``read1`` methods record their effective return size.
Call ``locate_preview_jpeg(real_cr3_path, head_read_bytes=N)`` and
sum every byte the wrapper handed out. The locator must request at
most N bytes — regardless of how many bytes the underlying file
contains. A future regression that "scans the whole file looking for
SOI markers" would silently pass the existing test but trip this one.
"""

from __future__ import annotations

import builtins
import io
from pathlib import Path

import pytest

from birdeye.io.preview_locator import locate_preview_jpeg

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_fixtures() -> bool:
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


pytestmark = pytest.mark.skipif(
    not _has_real_fixtures(),
    reason="example CR3s not available",
)


class _CountingFile(io.RawIOBase):
    """File-like wrapper that delegates to an underlying file object and
    records every byte the locator pulls.

    Only the methods Python's BufferedReader / RawIO contract requires
    are implemented; the locator code path only needs ``read`` plus
    context-manager close.
    """

    def __init__(self, underlying: io.IOBase, sink: list[int]) -> None:
        super().__init__()
        self._u = underlying
        self._sink = sink

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        data = self._u.read(n)
        self._sink.append(len(data))
        return data

    def read1(self, n: int = -1) -> bytes:
        data = self._u.read1(n) if hasattr(self._u, "read1") else self._u.read(n)
        self._sink.append(len(data))
        return data

    def readinto(self, b) -> int:  # noqa: ANN001
        data = self._u.read(len(b))
        n = len(data)
        b[:n] = data
        self._sink.append(n)
        return n

    def seek(self, *a, **k):  # noqa: ANN002, ANN003
        return self._u.seek(*a, **k)

    def tell(self) -> int:
        return self._u.tell()

    def close(self) -> None:
        try:
            self._u.close()
        finally:
            super().close()


def test_locate_preview_jpeg_reads_at_most_head_read_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``locate_preview_jpeg(path, head_read_bytes=N)`` reads ≤ N bytes
    off disk from *path*.

    The locator never pread()s the preview itself (that's the reader's
    job); the only bytes it touches are the head region.
    """
    target = sorted(_EXAMPLES_DIR.glob("*.CR3"))[0]

    head_cap = 262144  # 256 KB
    sink: list[int] = []

    real_open = builtins.open
    target_str = str(target)
    target_resolved = str(target.resolve())

    def _wrapping_open(file, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        # Only wrap when the locator opens the file we care about.
        file_str = str(file)
        if file_str in (target_str, target_resolved):
            mode = kwargs.get("mode", args[0] if args else "r")
            assert "b" in mode, (
                f"locator opened {target} in text mode {mode!r}"
            )
            underlying = real_open(file, *args, **kwargs)
            # Strip any BufferedReader wrapper PyPI may have added so the
            # _CountingFile sees the actual user-requested reads, not the
            # default 8 KB pre-reads of BufferedReader. We attach the
            # counter to the raw file.
            if isinstance(underlying, io.BufferedReader):
                raw = underlying.raw
                underlying.detach()
            else:
                raw = underlying
            return _CountingFile(raw, sink)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _wrapping_open)

    loc = locate_preview_jpeg(target, head_read_bytes=head_cap)
    assert loc is not None, "locator must succeed on the canonical fixture"

    total = sum(sink)
    assert total <= head_cap, (
        f"locator read {total} bytes off disk for {target.name}, "
        f"exceeding the head_read_bytes cap of {head_cap}. "
        f"per-call sizes: {sink!r}"
    )
    # Sanity: the locator did read *something* — a zero-read result would
    # mean our wrapper is silently swallowing reads and the test is a
    # no-op.
    assert total > 0, (
        "wrapper recorded zero bytes; the locator may have bypassed "
        "builtins.open. Sink: " + repr(sink)
    )


def test_locate_preview_jpeg_smaller_head_cap_is_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A smaller ``head_read_bytes`` value bounds the read accordingly.

    Belt-and-suspenders: catches a regression where the locator
    hardcodes ``DEFAULT_HEAD_READ_BYTES`` and ignores the parameter.
    Here the locator may legitimately fail (smaller head may not
    contain the entire moov atom) — we don't require success, only
    that no extra bytes are read.
    """
    target = sorted(_EXAMPLES_DIR.glob("*.CR3"))[0]

    head_cap = 65536  # 64 KB — smaller than default, still ≥ the 4L3A0006 moov.
    sink: list[int] = []

    real_open = builtins.open
    target_str = str(target)
    target_resolved = str(target.resolve())

    def _wrapping_open(file, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        file_str = str(file)
        if file_str in (target_str, target_resolved):
            underlying = real_open(file, *args, **kwargs)
            if isinstance(underlying, io.BufferedReader):
                raw = underlying.raw
                underlying.detach()
            else:
                raw = underlying
            return _CountingFile(raw, sink)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _wrapping_open)

    # Result may be None or a PreviewLocation depending on whether moov
    # fits in 64 KB on the chosen fixture. Either is acceptable for the
    # bound assertion.
    _ = locate_preview_jpeg(target, head_read_bytes=head_cap)

    total = sum(sink)
    assert total <= head_cap, (
        f"locator read {total} bytes off disk for {target.name} with "
        f"head_read_bytes={head_cap}. per-call sizes: {sink!r}"
    )
