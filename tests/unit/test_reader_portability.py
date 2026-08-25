"""Cross-platform guards in the reader / io_hints layer.

The reader is the only module that touches raw file descriptors, and the
calls it wants are not uniformly available:

  ``os.pread`` and ``os.O_CLOEXEC``  — absent on Windows
  ``os.posix_fadvise``               — absent on macOS *and* Windows
  ``os.major`` / ``os.minor``        — absent on Windows

A missing attribute raises ``AttributeError``, which the ``except OSError``
handlers around those calls do NOT catch — so on the target platform the
failure is a crashed reader thread, not a degraded one. These tests
simulate each absence on Linux so the fallbacks stay exercised in CI.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import birdeye.pipeline.io_hints as io_hints
import birdeye.pipeline.reader as reader_mod


@pytest.fixture
def sample_file(tmp_path: Path) -> Path:
    p = tmp_path / "payload.bin"
    # Include 0x1a (DOS EOF) and CRLF pairs — the bytes a text-mode open on
    # Windows would mangle. If _OPEN_FLAGS ever loses O_BINARY, a real
    # Windows run corrupts here first.
    p.write_bytes(bytes(range(256)) * 40 + b"\r\n\x1a\r\n")
    return p


def test_open_flags_are_binary_and_readonly() -> None:
    # O_RDONLY is 0, so the meaningful check is that no write mode crept in.
    assert reader_mod._OPEN_FLAGS & (os.O_WRONLY | os.O_RDWR) == 0
    # O_BINARY exists only on Windows; where it exists it must be set.
    o_binary = getattr(os, "O_BINARY", None)
    if o_binary is not None:
        assert reader_mod._OPEN_FLAGS & o_binary


def test_pread_fallback_matches_os_pread(sample_file: Path) -> None:
    """The seek+read fallback returns byte-identical results to os.pread."""
    if reader_mod._PREAD is None:
        pytest.skip("os.pread unavailable — the fallback is the only path")
    data = sample_file.read_bytes()
    fd = os.open(sample_file, reader_mod._OPEN_FLAGS)
    try:
        for offset, n in ((0, 16), (1, 4096), (len(data) // 2, 1000), (7, 1)):
            native = reader_mod._pread(fd, n, offset)
            assert native == data[offset:offset + n]
    finally:
        os.close(fd)


def test_pread_fallback_used_when_os_pread_absent(
    sample_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With os.pread hidden (the Windows case), reads still land correctly."""
    monkeypatch.setattr(reader_mod, "_PREAD", None)
    data = sample_file.read_bytes()
    fd = os.open(sample_file, reader_mod._OPEN_FLAGS)
    try:
        assert reader_mod._pread(fd, 16, 0) == data[:16]
        assert reader_mod._pread(fd, 1000, 4096) == data[4096:5096]
        # Repeated reads at the same offset must be stable: the fallback
        # seeks every time rather than relying on the fd's cursor.
        assert reader_mod._pread(fd, 32, 100) == data[100:132]
        assert reader_mod._pread(fd, 32, 100) == data[100:132]
        # Short read past EOF returns what exists, not an exception.
        tail = reader_mod._pread(fd, 4096, len(data) - 10)
        assert tail == data[-10:]
        assert reader_mod._pread(fd, 16, len(data)) == b""
    finally:
        os.close(fd)


def test_read_preview_into_shm_works_without_os_pread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mode B's reader path is fd-based; it must survive os.pread's absence."""
    monkeypatch.setattr(reader_mod, "_PREAD", None)

    head = b"HEADHEAD" * 8
    preview = b"\xff\xd8\xff" + b"J" * 500
    blob = head + b"x" * 100 + preview
    src = tmp_path / "fake.CR3"
    src.write_bytes(blob)

    class _Loc:
        offset = len(head) + 100
        size = len(preview)
        container = "cr3"

    monkeypatch.setattr(
        "birdeye.io.preview_locator.locate_preview_jpeg_from_bytes",
        lambda _head, _size: _Loc(),
    )
    buf = memoryview(bytearray(4096))
    head_n, preview_n, err, _sub, loc = reader_mod._read_preview_into_shm(
        src, buf, max_head_bytes=64, max_preview_bytes=1 << 20,
    )
    assert err is None
    assert loc is not None
    assert head_n == 64
    assert preview_n == len(preview)
    assert bytes(buf[:head_n]) == blob[:64]
    assert bytes(buf[head_n:head_n + preview_n]) == preview


def test_willneed_is_a_noop_without_posix_fadvise(
    sample_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS / Windows have no posix_fadvise — _willneed must not raise."""
    monkeypatch.setattr(reader_mod, "_FADVISE", None)
    reader_mod._willneed(sample_file)  # must not raise

    monkeypatch.setattr(reader_mod, "_FADV_WILLNEED", None)
    reader_mod._willneed(sample_file)


def test_willneed_survives_missing_file(tmp_path: Path) -> None:
    reader_mod._willneed(tmp_path / "does-not-exist.CR3")  # must not raise


def test_is_rotational_returns_none_without_device_macros(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no os.major/os.minor; is_rotational must answer 'unknown'
    rather than raising AttributeError into run_batch's dispatch."""
    monkeypatch.delattr(os, "major", raising=False)
    monkeypatch.delattr(os, "minor", raising=False)
    assert io_hints.is_rotational(tmp_path) is None


def test_prefetch_file_is_a_noop_without_posix_fadvise(
    sample_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    io_hints.prefetch_file(sample_file)  # must not raise
