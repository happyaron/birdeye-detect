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


def _read_into_shm(
    path: Path, shm_buf: memoryview, max_size: int
) -> tuple[int, str | None]:
    """Read *path* into the SHM region at *shm_buf*.

    Returns ``(n_bytes_read, error_or_None)``. The special error value
    :data:`OVERSIZED_SENTINEL` signals the caller to dispatch via the
    direct-path worker fallback (never skip the file).
    """
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return 0, f"stat failed: {exc}"
    if size == 0:
        return 0, "empty file"
    if size > max_size:
        # Don't even read it — let the fallback path handle it.
        return 0, OVERSIZED_SENTINEL

    try:
        # Open + read in one shot. The OS readahead with the prior
        # posix_fadvise SEQUENTIAL hint will collapse to a single big
        # sequential read on HDD — exactly what we want.
        with open(path, "rb") as f:
            data = f.read()
    except OSError as exc:
        return 0, f"read failed: {exc}"

    n = len(data)
    if n == 0:
        return 0, "empty file"
    if n > max_size:
        # Defensive — getsize may have lied (special file races).
        return 0, OVERSIZED_SENTINEL

    shm_buf[:n] = data
    return n, None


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
    try:
        for cursor, path in enumerate(todo):
            if stop_event.is_set():
                break
            raw_shm_name = raw_shm_pool.acquire()
            buf = raw_shm_pool.buffer(raw_shm_name)
            n, err = _read_into_shm(path, buf, raw_shm_pool.size_bytes)
            if err is not None:
                # Free the slot — nothing in it the decoder can use.
                raw_shm_pool.release(raw_shm_name)
                ready_queue.put({
                    "cursor": cursor,
                    "path": path,
                    "shm_name": None,
                    "n_bytes": 0,
                    "error": err,
                })
                continue
            ready_queue.put({
                "cursor": cursor,
                "path": path,
                "shm_name": raw_shm_name,
                "n_bytes": n,
                "error": None,
            })
    except Exception as exc:  # noqa: BLE001
        log.warning("reader thread crashed: %s", exc)
    finally:
        # Always post the sentinel so main doesn't block forever.
        ready_queue.put(READER_SENTINEL)
