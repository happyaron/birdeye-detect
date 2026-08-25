"""Sequential I/O reader thread for HDD-friendly batch processing.

The default ``_run_pooled`` pipeline has each decode worker open its own
file. On a spinning HDD that means N concurrent read streams competing
for the head — typical throughput collapses from ~150 MB/s sequential
to ~40 MB/s seek-bound.

This module replaces the worker-driven reads with a single reader
thread on the main process. The reader walks the file list in cursor
order, reads each file fully into a pre-allocated shared-memory slot,
and posts a (cursor, path, shm_name, n_bytes) record onto a bounded
queue. Decode workers then attach to the SHM region, ``BytesIO`` the
bytes into libraw, and write the decoded RGB into a separate rgb_shm
region as before.

Sequential reads on the spinning disk; concurrent CPU decode across
all workers. Memory cost: ``raw_shm_pool.size_bytes * n_regions`` —
defaults to 80 MB * (workers + 2) ≈ 800 MB for the default 8-worker
config.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .shm_pool import ShmPool

log = logging.getLogger(__name__)


# Sentinel posted on the ready queue when the reader exits — main loop
# pulls until it sees this value.
READER_SENTINEL: dict[str, Any] = {"_sentinel": True}


# Sentinel returned by _read_into_shm for files too large for the SHM slot.
# Reader posts a special "fallback" record so the main process can dispatch
# to the direct-path worker (which opens the file itself).
OVERSIZED_SENTINEL = "__OVERSIZED__"


# Platform-portability shims. The reader is the only module that talks to
# raw file descriptors, and three of the calls it wants are Unix-only:
#
#   os.O_CLOEXEC     — Unix only (harmless to drop; we close every fd in a
#                      finally block and never exec).
#   os.O_BINARY      — Windows only, and MANDATORY there: without it the CRT
#                      opens in text mode and silently mangles 0x1A / CRLF
#                      inside RAW bytes.
#   os.posix_fadvise — Linux only (absent on macOS *and* Windows).
#   os.pread         — Unix only.
#
# Missing attributes raise AttributeError, which the surrounding
# ``except OSError`` handlers do not catch, so probe up front rather than
# guarding at each call site.
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
_FADVISE = getattr(os, "posix_fadvise", None)
_FADV_WILLNEED = getattr(os, "POSIX_FADV_WILLNEED", None)
_PREAD = getattr(os, "pread", None)


def _pread(fd: int, n: int, offset: int) -> bytes:
    """Read *n* bytes at *offset* without disturbing the shared file offset.

    Uses ``os.pread`` where available. The Windows fallback seeks and
    reads on a private fd — equivalent here because each call site owns
    its fd and no other thread shares it. Both paths may return short at
    EOF; the caller checks the length.
    """
    if _PREAD is not None:
        return _PREAD(fd, n, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:  # EOF — caller treats a short read as an error.
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _willneed(path: Path) -> None:
    """Tell the kernel to begin loading *path* into the page cache.

    Issued for the next file while the current one is still being read.
    On HDD this lets the I/O scheduler interleave the seek-to-next-file
    with the tail of the current read instead of running them serially.
    Best-effort: any OSError is swallowed — the worst case is "no hint,
    falls back to default readahead".

    No-op where ``posix_fadvise`` doesn't exist (macOS, Windows): there is
    no hint to give, and opening the file just to close it again would be
    pure cost.
    """
    if _FADVISE is None or _FADV_WILLNEED is None:
        return
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError:
        return
    try:
        try:
            _FADVISE(fd, 0, 0, _FADV_WILLNEED)
        except OSError:
            pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _read_into_shm(
    path: Path, shm_buf: memoryview, max_size: int
) -> tuple[int, str | None, dict[str, float]]:
    """Read *path* into the SHM region at *shm_buf*.

    Returns ``(n_bytes_read, error_or_None, sub_stamps)``. ``sub_stamps``
    carries optional ``t_open_done`` and ``t_data_buffered`` perf_counter
    readings for fine-grained reader-side profiling; empty on the early
    error paths. The special error value :data:`OVERSIZED_SENTINEL`
    signals the caller to dispatch via the direct-path worker fallback
    (never skip the file).
    """
    sub: dict[str, float] = {}
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return 0, f"stat failed: {exc}", sub
    if size == 0:
        return 0, "empty file", sub
    if size > max_size:
        # Don't even read it — let the fallback path handle it.
        return 0, OVERSIZED_SENTINEL, sub

    try:
        # Open + read in one shot. Linux's sequential-access detection
        # heuristic already widens the readahead window on full-file
        # reads — explicit POSIX_FADV_SEQUENTIAL on this fd only doubles
        # the per-fd window (128 KB → 256 KB) and gave 0% measurable
        # gain over the auto-detect path. The real per-file readahead
        # ceiling is device-level (/sys/block/<dev>/queue/read_ahead_kb).
        f = open(path, "rb")
        sub["t_open_done"] = time.perf_counter()
        try:
            data = f.read()
        finally:
            f.close()
        sub["t_data_buffered"] = time.perf_counter()
    except OSError as exc:
        return 0, f"read failed: {exc}", sub

    n = len(data)
    if n == 0:
        return 0, "empty file", sub
    if n > max_size:
        # Defensive — getsize may have lied (special file races).
        return 0, OVERSIZED_SENTINEL, sub

    shm_buf[:n] = data
    return n, None, sub


def _read_preview_into_shm(
    path: Path,
    shm_buf: memoryview,
    max_head_bytes: int,
    max_preview_bytes: int,
) -> tuple[int, int, str | None, dict[str, float], object]:
    """Mode B reader: locate the embedded JPEG preview, read head + preview
    bytes into the SHM region.

    Returns ``(head_n, preview_n, error_or_None, sub_stamps, location)``.

    SHM layout on success: ``head_bytes`` at offset 0,
    ``preview_bytes`` at offset ``head_n``. Total bytes written =
    ``head_n + preview_n`` ≤ ``max_head_bytes + max_preview_bytes``.

    Errors are SOFT — the caller treats any error string as a
    fall-through signal (re-dispatch the file via the full reader). The
    locator returning None becomes the special error ``"mode_b_locator_failed"``,
    which counts in a separate bucket from real I/O errors.
    """
    from ..io.preview_locator import locate_preview_jpeg_from_bytes

    sub: dict[str, float] = {}
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return 0, 0, f"stat failed: {exc}", sub, None
    if size == 0:
        return 0, 0, "empty file", sub, None

    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError as exc:
        return 0, 0, f"open failed: {exc}", sub, None
    sub["t_open_done"] = time.perf_counter()
    try:
        try:
            head = _pread(fd, max_head_bytes, 0)
        except OSError as exc:
            return 0, 0, f"head read failed: {exc}", sub, None
        if not head:
            return 0, 0, "empty file", sub, None
        sub["t_head_read_done"] = time.perf_counter()

        loc = locate_preview_jpeg_from_bytes(head, size)
        sub["t_locate_done"] = time.perf_counter()
        if loc is None:
            return 0, 0, "mode_b_locator_failed", sub, None
        if loc.size > max_preview_bytes:
            return 0, 0, "mode_b_preview_too_large", sub, None
        if loc.offset < 0 or loc.offset + loc.size > size:
            return 0, 0, "mode_b_locator_failed", sub, None

        # SHM capacity check.
        head_n = len(head)
        if head_n + loc.size > len(shm_buf):
            return 0, 0, "shm slot too small for head+preview", sub, None

        try:
            preview = _pread(fd, loc.size, loc.offset)
        except OSError as exc:
            return 0, 0, f"preview read failed: {exc}", sub, None
        if len(preview) != loc.size:
            return 0, 0, "preview read short", sub, None
        sub["t_preview_read_done"] = time.perf_counter()

        shm_buf[:head_n] = head
        shm_buf[head_n:head_n + loc.size] = preview
        return head_n, loc.size, None, sub, loc
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def reader_thread_preview(
    todo: Sequence[Path],
    ready_queue: queue.Queue,
    raw_shm_pool: ShmPool,
    stop_event: threading.Event,
    max_head_bytes: int,
    max_preview_bytes: int,
) -> None:
    """Mode B reader thread: head + selective preview read per file.

    Mirrors :func:`reader_thread`'s record shape but with mode-tagged
    keys so the dispatch loop can hand the record straight to
    :func:`worker_preview.worker_preview_decode_from_shm`. Records with
    ``error`` set (locator failed, too large, I/O failure) carry no
    SHM slot — the main process re-dispatches those files through the
    legacy full-mode reader+worker chain (the safety net).
    """
    lookahead = int(os.environ.get("BIRDEYE_READER_LOOKAHEAD", "2"))
    try:
        for j in range(min(lookahead, len(todo))):
            _willneed(todo[j])
        for cursor, path in enumerate(todo):
            if stop_event.is_set():
                break
            next_idx = cursor + lookahead
            if next_idx < len(todo):
                _willneed(todo[next_idx])
            raw_shm_name = raw_shm_pool.acquire()
            buf = raw_shm_pool.buffer(raw_shm_name)
            t_read_start = time.perf_counter()
            head_n, preview_n, err, sub, loc = _read_preview_into_shm(
                path, buf, max_head_bytes, max_preview_bytes,
            )
            t_read_done = time.perf_counter()
            if err is not None:
                # Hold no SHM — the fall-back path will read the file
                # again from scratch through the legacy reader.
                raw_shm_pool.release(raw_shm_name)
                ready_queue.put({
                    "cursor": cursor,
                    "path": path,
                    "shm_name": None,
                    "head_n_bytes": 0,
                    "preview_n_bytes": 0,
                    "preview_offset_in_file": 0,
                    "container": None,
                    "mode": "fast",
                    "error": err,
                    "t_read_start": t_read_start,
                    "t_read_done": t_read_done,
                    **sub,
                })
                continue
            ready_queue.put({
                "cursor": cursor,
                "path": path,
                "shm_name": raw_shm_name,
                "head_n_bytes": head_n,
                "preview_n_bytes": preview_n,
                "preview_offset_in_file": int(loc.offset) if loc else 0,
                "container": loc.container if loc else None,
                "mode": "fast",
                "error": None,
                "t_read_start": t_read_start,
                "t_read_done": t_read_done,
                **sub,
            })
    except Exception as exc:  # noqa: BLE001
        log.warning("preview reader thread crashed: %s", exc)
    finally:
        ready_queue.put(READER_SENTINEL)


def reader_thread(
    todo: Sequence[Path],
    ready_queue: queue.Queue,
    raw_shm_pool: ShmPool,
    stop_event: threading.Event,
) -> None:
    """Sequentially read each file into a raw_shm slot.

    Backpressure: ``raw_shm_pool.acquire()`` blocks when all SHM regions
    are in use, naturally pacing the reader behind the decoders.

    Stop semantics: if ``stop_event`` is set, the reader exits at the
    next iteration boundary. A ``READER_SENTINEL`` is always posted on
    exit so the main loop's ``ready_queue.get()`` can unblock cleanly.

    Per-file records on ``ready_queue``::

        {
          "cursor":    int,
          "path":      Path,
          "shm_name":  str | None,   # None if read failed
          "n_bytes":   int,
          "error":     str | None,
        }
    """
    lookahead = int(os.environ.get("BIRDEYE_READER_LOOKAHEAD", "2"))
    try:
        # Seed prefetch: issue WILLNEED for the first `lookahead` files
        # so the kernel can start them before we even hit the loop.
        for j in range(min(lookahead, len(todo))):
            _willneed(todo[j])

        for cursor, path in enumerate(todo):
            if stop_event.is_set():
                break
            # Hint the kernel about the file `lookahead` ahead of this
            # one so the I/O scheduler can overlap upcoming seeks with
            # the tail of the current read. Small but consistent
            # micro-win on ipc_overhead (~−8% p50); raw throughput
            # change is within noise.
            next_idx = cursor + lookahead
            if next_idx < len(todo):
                _willneed(todo[next_idx])
            raw_shm_name = raw_shm_pool.acquire()
            buf = raw_shm_pool.buffer(raw_shm_name)
            t_read_start = time.perf_counter()
            n, err, sub = _read_into_shm(path, buf, raw_shm_pool.size_bytes)
            t_read_done = time.perf_counter()
            if err is not None:
                # Free the slot — nothing in it the decoder can use.
                raw_shm_pool.release(raw_shm_name)
                ready_queue.put({
                    "cursor": cursor,
                    "path": path,
                    "shm_name": None,
                    "n_bytes": 0,
                    "error": err,
                    "t_read_start": t_read_start,
                    "t_read_done": t_read_done,
                    **sub,
                })
                continue
            ready_queue.put({
                "cursor": cursor,
                "path": path,
                "shm_name": raw_shm_name,
                "n_bytes": n,
                "error": None,
                "t_read_start": t_read_start,
                "t_read_done": t_read_done,
                **sub,
            })
    except Exception as exc:  # noqa: BLE001
        log.warning("reader thread crashed: %s", exc)
    finally:
        # Always post the sentinel so main doesn't block forever.
        ready_queue.put(READER_SENTINEL)
