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

from ..errors import ExifToolMissingError, RawDecodeError


def worker_decode(file_str: str) -> dict[str, Any]:
    """Decode RAW + read EXIF in a subprocess. Pure I/O.

    Returns ``{file, mtime, size, rgb, preview_jpeg_bytes, exif, error}``.
    On any per-file error the ``error`` key carries the message and the heavy
    fields (``rgb``, ``preview_jpeg_bytes``, ``exif``) are absent.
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

    return {
        "file": file_str,
        "mtime": mtime,
        "size": size,
        "rgb": decoded.rgb,
        "preview_jpeg_bytes": decoded.preview_jpeg_bytes,
        "exif": exif,
    }
