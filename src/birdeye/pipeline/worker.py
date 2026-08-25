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

import time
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

    t_decode_start = time.perf_counter()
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
    decode_proc_s = time.perf_counter() - t_decode_start

    rgb = decoded.rgb
    base: dict[str, Any] = {
        "file": file_str,
        "mtime": mtime,
        "size": size,
        "preview_jpeg_bytes": decoded.preview_jpeg_bytes,
        "exif": exif,
        "decode_proc_s": decode_proc_s,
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


def _extract_thumb_bytes(raw_obj: Any) -> tuple[bytes | None, str | None]:
    """Try to grab the embedded JPEG preview as raw bytes.

    Returns ``(jpeg_bytes, None)`` on success, ``(None, reason)`` on any
    failure. The reason string is for the audit log; the caller treats
    any failure identically (fall through to the full demosaic path).

    Bare ``bytes`` only — no PIL, no decode. The main process owns image
    libraries; the worker stays slim (criterion 13 / spec § 6).
    """
    try:
        import rawpy  # noqa: F401
    except ImportError:
        return None, "rawpy unavailable"
    try:
        thumb = raw_obj.extract_thumb()
    except Exception as exc:  # noqa: BLE001 — rawpy raises broad errors
        return None, f"extract_thumb raised: {exc}"
    if thumb is None:
        return None, "thumb is None"
    fmt = getattr(thumb, "format", None)
    fmt_name = getattr(fmt, "name", str(fmt)).upper() if fmt is not None else ""
    data = getattr(thumb, "data", None)
    if data is None:
        return None, "thumb.data is None"
    if "JPEG" not in fmt_name:
        return None, f"thumb format not JPEG (got {fmt_name!r})"
    if not isinstance(data, (bytes, bytearray)):
        return None, f"thumb.data not bytes (got {type(data).__name__})"
    return bytes(data), None


def worker_decode_from_shm(
    file_str: str,
    raw_shm_name: str,
    raw_size: int,
    rgb_shm_name: str | None,
    *,
    triage_first: bool = False,
) -> dict[str, Any]:
    """Decode RAW bytes from *raw_shm_name* into *rgb_shm_name*.

    The reader thread (main process) already read the file into
    *raw_shm_name* — this worker does NO disk I/O for the RAW bytes,
    only the EXIF subprocess. That keeps the spinning HDD doing one
    sequential read per file (in the reader) instead of N concurrent
    seeky reads (one per worker).

    When *triage_first* is True, the worker attempts the embedded-JPEG
    extraction path (extract_thumb -> raw bytes) and returns early
    without running libraw postprocess. Main process then decodes the
    JPEG + runs the triage YOLO + decides whether to re-dispatch this
    file for full demosaic. On extract failure (no thumb, non-JPEG,
    rawpy raised), the worker falls through to the full demosaic so
    no file is ever silently dropped.

    Returns the same metadata dict shape as ``worker_decode`` with a
    SHM-backed rgb, so the main pipeline doesn't need a separate handler.
    """
    from multiprocessing import shared_memory

    import numpy as np

    from ..io.exif_from_raw import ExifFromRawError, build_exif_from_raw
    from ..io.raw import _open_raw_from_bytes, _postprocess_and_preview

    file_path = Path(file_str)
    try:
        st = file_path.stat()
        mtime = int(st.st_mtime)
        size = int(st.st_size)
    except OSError as exc:
        return {"file": file_str, "error": f"stat failed: {exc}", "error_kind": "stat"}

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
            "error": f"raw_shm attach failed: {exc}",
            "error_kind": "shm",
        }
    try:
        if raw_size > raw_shm.size:
            return {
                "file": file_str,
                "mtime": mtime,
                "size": size,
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

    t_decode_start = time.perf_counter()
    try:
        raw_obj = _open_raw_from_bytes(raw_bytes)
    except RawDecodeError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": str(exc),
            "error_kind": "raw_decode",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": f"raw decode failed: {exc}",
            "error_kind": "raw_decode",
        }

    # EXIF/MakerNote: pure-Python byte parse + libraw fields. No subprocess.
    # Must happen while raw_obj is still open — postprocess + close
    # invalidates the .other/.lens/.sizes accessors.
    try:
        exif = build_exif_from_raw(raw_obj, raw_bytes)
    except ExifFromRawError as exc:
        try:
            raw_obj.close()
        except Exception:  # noqa: BLE001
            pass
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": str(exc),
            "error_kind": "exif",
        }
    except Exception as exc:  # noqa: BLE001
        try:
            raw_obj.close()
        except Exception:  # noqa: BLE001
            pass
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "error": f"exif read failed: {exc}",
            "error_kind": "exif",
        }

    # Triage-first path: attempt embedded JPEG extraction, then bail
    # before demosaic. Falls through to the full path on any failure.
    if triage_first:
        t_thumb_start = time.perf_counter()
        jpeg_bytes, fail_reason = _extract_thumb_bytes(raw_obj)
        triage_extract_s = time.perf_counter() - t_thumb_start
        if jpeg_bytes is not None:
            try:
                raw_obj.close()
            except Exception:  # noqa: BLE001
                pass
            del raw_bytes
            return {
                "file": file_str,
                "mtime": mtime,
                "size": size,
                "exif": exif,
                "triage_jpeg_bytes": jpeg_bytes,
                "triage_extract_failed": False,
                "triage_extract_s": triage_extract_s,
            }
        # Extract failed — fall through to full demosaic so the file is
        # never dropped. The main process notices triage_extract_failed=True
        # and treats this as a normal full-path payload.
        triage_failed_marker = {
            "triage_extract_failed": True,
            "triage_extract_failure_reason": fail_reason,
            "triage_extract_s": triage_extract_s,
        }
    else:
        triage_failed_marker = {}

    try:
        decoded = _postprocess_and_preview(raw_obj, "<bytes>")
    except RawDecodeError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": str(exc),
            "error_kind": "raw_decode",
            **triage_failed_marker,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "exif": exif,
            "error": f"raw decode failed: {exc}",
            "error_kind": "raw_decode",
            **triage_failed_marker,
        }
    decode_proc_s = time.perf_counter() - t_decode_start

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
        "decode_proc_s": decode_proc_s,
        **triage_failed_marker,
    }
