"""Worker entry point for the batch ``ProcessPoolExecutor``.

This module is intentionally minimal. ``spawn``-mode workers re-import the
module of any function they execute; keeping the worker function in a slim
module avoids dragging ``ultralytics`` / ``torch`` / ``PIL`` / ``sqlite3`` into
worker memory just because they happen to live in ``batch.py``.

Imports here MUST stay limited to ``birdeye.io.raw`` and ``birdeye.io.exif``
(and their transitive deps). Adding anything else risks bloating worker startup
and breaking the "workers do not import ultralytics" contract (criterion 13).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ExifToolMissingError, RawDecodeError


def worker_decode(file_str: str, shm_name: str | None = None) -> dict[str, Any]:
    """Decode RAW + read EXIF in a subprocess. Pure I/O.

    When *shm_name* is provided, the decoded RGB is copied into the named
    POSIX SharedMemory region (main owns the region; worker just attaches,
    writes, detaches). The returned dict carries only the metadata
    (``shm_name``, ``rgb_shape``, ``rgb_dtype``) — the ~134 MB RGB array is
    no longer pickled across the queue.

    When *shm_name* is None the legacy behaviour applies: the ``rgb``
    ndarray is returned in the dict (used by the inline / no-pool path
    and by tests).

    Returns ``{file, mtime, size, exif, preview_jpeg_bytes,
    rgb|shm_name+rgb_shape+rgb_dtype, error}``. On any per-file error the
    ``error`` key carries the message and the heavy fields are absent.
    """
    # Lazy imports keep the worker module's import graph small; criterion 13
    # asserts ultralytics is never pulled in by a worker.
    from ..io.exif import read_exif
    from ..io.raw import decode_raw

    file_path = Path(file_str)
    try:
        st = file_path.stat()
        mtime = int(st.st_mtime)
        size = int(st.st_size)
    except OSError as exc:
        return {"file": file_str, "error": f"stat failed: {exc}", "error_kind": "stat"}

    try:
        exif = read_exif(file_path)
    except ExifToolMissingError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": str(exc),
            "error_kind": "exiftool",
        }
    except Exception as exc:  # noqa: BLE001 - third-party can raise anything
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": f"exif read failed: {exc}",
            "error_kind": "exif",
        }

    try:
        decoded = decode_raw(file_path)
    except RawDecodeError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": str(exc),
            "error_kind": "raw_decode",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": f"raw decode failed: {exc}",
            "error_kind": "raw_decode",
        }

    rgb = decoded.rgb
    base: dict[str, Any] = {
        "file": file_str,
        "mtime": mtime,
        "size": size,
        "preview_jpeg_bytes": decoded.preview_jpeg_bytes,
        "exif": exif,
    }

    if shm_name is not None:
        # Zero-copy IPC: write rgb directly into main's shared-memory
        # region instead of pickling the ~134 MB ndarray through the queue.
        from multiprocessing import shared_memory

        nbytes = int(rgb.nbytes)
        try:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
        except (FileNotFoundError, OSError) as exc:
            return {
                **base,
                "error": f"shm attach failed: {exc}",
                "error_kind": "shm",
            }
        try:
            if nbytes > shm.size:
                return {
                    **base,
                    "error": (
                        f"rgb size {nbytes} exceeds shm region size {shm.size}"
                    ),
                    "error_kind": "shm",
                }
            target = np.ndarray(rgb.shape, dtype=rgb.dtype, buffer=shm.buf)
            target[:] = rgb
        finally:
            try:
                shm.close()
            except Exception:  # noqa: BLE001
                pass
        return {
            **base,
            "shm_name": shm_name,
            "rgb_shape": tuple(int(x) for x in rgb.shape),
            "rgb_dtype": str(rgb.dtype),
            "rgb_nbytes": nbytes,
        }

    return {**base, "rgb": rgb}


def worker_decode_from_shm(
    file_str: str,
    raw_shm_name: str,
    raw_size: int,
    rgb_shm_name: str,
) -> dict[str, Any]:
    """Decode RAW bytes from *raw_shm_name* into *rgb_shm_name*.

    The reader thread (main process) already read the file into
    *raw_shm_name* — this worker does NO disk I/O for the RAW bytes,
    only the EXIF subprocess. That keeps the spinning HDD doing one
    sequential read per file (in the reader) instead of N concurrent
    seeky reads (one per worker).

    Returns the same metadata dict shape as ``worker_decode`` with a
    SHM-backed rgb, so the main pipeline doesn't need a separate handler.
    """
    from io import BytesIO
    from multiprocessing import shared_memory

    import numpy as np

    from ..io.exif import read_exif
    from ..io.raw import decode_raw_from_bytes

    file_path = Path(file_str)
    try:
        st = file_path.stat()
        mtime = int(st.st_mtime)
        size = int(st.st_size)
    except OSError as exc:
        return {"file": file_str, "error": f"stat failed: {exc}", "error_kind": "stat"}

    # EXIF still reads from the path (exiftool subprocess); the file
    # should be hot in the kernel page cache because the reader thread
    # just sequentially read it.
    try:
        exif = read_exif(file_path)
    except ExifToolMissingError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": str(exc),
            "error_kind": "exiftool",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": f"exif read failed: {exc}",
            "error_kind": "exif",
        }

    # Attach the raw bytes SHM region and snapshot the bytes. We must
    # copy out because BytesIO/libraw want a contiguous bytes object —
    # but this is a single ~30-80 MB memcpy at memory bandwidth (~5 ms)
    # and frees the SHM region to be refilled by the reader for the
    # next file as soon as we return.
    try:
        raw_shm = shared_memory.SharedMemory(name=raw_shm_name, create=False)
    except (FileNotFoundError, OSError) as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": f"raw_shm attach failed: {exc}",
            "error_kind": "shm",
        }
    try:
        if raw_size > raw_shm.size:
            return {
                "file": file_str,
                "mtime": mtime,
                "size": size,
                "exif": exif,
                "error": (
                    f"raw_size {raw_size} exceeds raw_shm size {raw_shm.size}"
                ),
                "error_kind": "shm",
            }
        raw_bytes = bytes(raw_shm.buf[:raw_size])
    finally:
        try:
            raw_shm.close()
        except Exception:  # noqa: BLE001
            pass

    try:
        decoded = decode_raw_from_bytes(raw_bytes)
    except RawDecodeError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": str(exc),
            "error_kind": "raw_decode",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": f"raw decode failed: {exc}",
            "error_kind": "raw_decode",
        }

    # Free the in-worker bytes buffer before we allocate more.
    del raw_bytes
    rgb = decoded.rgb

    # Write into the rgb SHM region the main process pre-allocated for us.
    try:
        rgb_shm = shared_memory.SharedMemory(name=rgb_shm_name, create=False)
    except (FileNotFoundError, OSError) as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": f"rgb_shm attach failed: {exc}",
            "error_kind": "shm",
        }
    try:
        nbytes = int(rgb.nbytes)
        if nbytes > rgb_shm.size:
            return {
                "file": file_str,
                "mtime": mtime,
                "size": size,
                "exif": exif,
                "error": (
                    f"rgb size {nbytes} exceeds rgb_shm region size {rgb_shm.size}"
                ),
                "error_kind": "shm",
            }
        target = np.ndarray(rgb.shape, dtype=rgb.dtype, buffer=rgb_shm.buf)
        target[:] = rgb
    finally:
        try:
            rgb_shm.close()
        except Exception:  # noqa: BLE001
            pass

    return {
        "file": file_str,
        "mtime": mtime,
        "size": size,
        "preview_jpeg_bytes": decoded.preview_jpeg_bytes,
        "exif": exif,
        "shm_name": rgb_shm_name,
        "rgb_shape": tuple(int(x) for x in rgb.shape),
        "rgb_dtype": str(rgb.dtype),
        "rgb_nbytes": nbytes,
    }
