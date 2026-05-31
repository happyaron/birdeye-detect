"""Pool of pre-allocated POSIX shared-memory regions for zero-copy IPC.

The main batch process allocates N regions at startup. Workers receive a
region name with each submitted task, write their decoded RGB into it,
and return only the metadata (``shm_name``, ``rgb_shape``, ``rgb_dtype``).
Main constructs an ``np.ndarray`` view into the region's buffer — no
pickle, no copy.

Each region is reused across many decode calls. The pool blocks
``acquire()`` until a region is free, so the batch's existing
``workers + 2`` in-flight cap also bounds the number of regions we
need (one per in-flight payload, plus a couple for the main→sharpness
queue overlap).

Lifetime: regions are unlinked on ``close()``, and silently re-claimed by
the OS on process exit. Failures during unlink (e.g. POSIX returning
ENOENT after a manual cleanup) are logged but never raised.
"""

from __future__ import annotations

import logging
import queue
from multiprocessing import shared_memory

log = logging.getLogger(__name__)


class ShmPool:
    """Pool of named, persistent SharedMemory regions.

    Sized once at construction; main keeps each region mapped for the life
    of the batch. Workers ``shared_memory.SharedMemory(name=..., create=False)``
    to attach, write, and detach.
    """

    def __init__(self, n_regions: int, size_bytes: int) -> None:
        if n_regions <= 0:
            raise ValueError("n_regions must be > 0")
        if size_bytes <= 0:
            raise ValueError("size_bytes must be > 0")
        self._regions: list[shared_memory.SharedMemory] = []
        self._by_name: dict[str, shared_memory.SharedMemory] = {}
        self._available: queue.Queue[str] = queue.Queue()
        for _ in range(n_regions):
            shm = shared_memory.SharedMemory(create=True, size=size_bytes)
            self._regions.append(shm)
            self._by_name[shm.name] = shm
            self._available.put(shm.name)
        self.size_bytes = size_bytes

    def acquire(self, timeout: float | None = None) -> str:
        """Block until a region is free; return its name."""
        return self._available.get(timeout=timeout)

    def release(self, name: str) -> None:
        """Return a region to the pool."""
        self._available.put(name)

    def buffer(self, name: str) -> memoryview:
        """Return the memoryview for a region (main-process side)."""
        return self._by_name[name].buf

    def close(self) -> None:
        """Detach + unlink all regions. Safe to call from a finally block."""
        for shm in self._regions:
            try:
                shm.close()
            except Exception as exc:  # noqa: BLE001
                log.debug("shm close failed for %s: %s", shm.name, exc)
            try:
                shm.unlink()
            except FileNotFoundError:
                pass  # already cleaned up
            except Exception as exc:  # noqa: BLE001
                log.debug("shm unlink failed for %s: %s", shm.name, exc)
        self._regions.clear()
        self._by_name.clear()
