"""Mode B worker: decode an embedded JPEG preview into RGB.

Slim worker by design — no ``ultralytics``, no ``torch``, no ``rawpy``
(criterion 9 / spec § 6.5). The Mode B reader has already located the
preview JPEG inside the RAW container and copied (head_bytes ||
preview_bytes) into a shared-memory slot. This worker attaches to that
slot, decodes the JPEG with PIL into RGB, copies the RGB into the
caller-provided rgb_shm slot, and parses Camera/Lens/EXIF/AF from the
head bytes via the existing pure-Python parsers.

On any failure (PIL raises, EXIF parse raises, dimensions implausible)
the worker returns a record with ``mode_b_fallback=True`` so the main
dispatch loop can re-dispatch the file via the legacy full-mode path.
No file is ever silently dropped.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np


def worker_preview_decode_from_shm(
    file_str: str,
    raw_shm_name: str,
    head_n_bytes: int,
    preview_n_bytes: int,
    rgb_shm_name: str,
) -> dict[str, Any]:
    """Decode the preview JPEG and parse EXIF from the head region.

    Parameters
    ----------
    file_str
        Path string (forwarded into the returned record so the main
        dispatch loop can re-emit it on fall-through).
    raw_shm_name
        SHM region the Mode B reader filled with ``[head_bytes ||
        preview_bytes]``.
    head_n_bytes
        Length of the head region inside the slot.
    preview_n_bytes
        Length of the preview JPEG inside the slot.
    rgb_shm_name
        Destination SHM region for the decoded RGB ndarray.

    Returns
    -------
    dict
        On success: ``file, mtime, size, exif, shm_name, rgb_shape,
        rgb_dtype, rgb_nbytes, score_substrate="preview", decode_proc_s,
        preview_jpeg_bytes`` (last for HTML thumbnail rendering).

        On any failure: ``mode_b_fallback=True`` with an ``error``
        message and ``error_kind`` ∈ ``{shm, decode, exif}``. The main
        dispatch loop catches this and re-dispatches the file through
        the full-mode reader+worker chain.
    """
    from io import BytesIO
    from multiprocessing import shared_memory

    from PIL import Image

    from ..io.exif_from_head import ExifFromHeadError, build_exif_from_head

    file_path = Path(file_str)
    try:
        st = file_path.stat()
        mtime = int(st.st_mtime)
        size = int(st.st_size)
    except OSError as exc:
        return {
            "file": file_str,
            "mode_b_fallback": True,
            "error": f"stat failed: {exc}",
            "error_kind": "stat",
        }

    # Attach raw_shm and snapshot head + preview bytes. We copy out of
    # SHM so the slot can be released the moment we return — a single
    # ~5 MB memcpy at memory bandwidth (well under 5 ms).
    try:
        raw_shm = shared_memory.SharedMemory(name=raw_shm_name, create=False)
    except (FileNotFoundError, OSError) as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": f"raw_shm attach failed: {exc}",
            "error_kind": "shm",
        }
    try:
        total = head_n_bytes + preview_n_bytes
        if total > raw_shm.size:
            return {
                "file": file_str,
                "mtime": mtime,
                "size": size,
                "mode_b_fallback": True,
                "error": (
                    f"head+preview {total} exceeds raw_shm size {raw_shm.size}"
                ),
                "error_kind": "shm",
            }
        head_bytes = bytes(raw_shm.buf[:head_n_bytes])
        preview_bytes = bytes(
            raw_shm.buf[head_n_bytes:head_n_bytes + preview_n_bytes]
        )
    finally:
        try:
            raw_shm.close()
        except Exception:  # noqa: BLE001
            pass

    # JPEG SOI sniff — defensive check the locator already passes on
    # every fixture. If the bytes don't start with SOI we fall through
    # (something between locator and pread mismatched).
    if not preview_bytes.startswith(b"\xff\xd8\xff"):
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": "preview bytes missing JPEG SOI",
            "error_kind": "decode",
        }

    t_decode_start = time.perf_counter()
    try:
        img = Image.open(BytesIO(preview_bytes))
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001 — PIL surfaces multiple types
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": f"jpeg decode failed: {exc}",
            "error_kind": "decode",
        }
    decode_proc_s = time.perf_counter() - t_decode_start

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": f"unexpected decoded shape {rgb.shape}",
            "error_kind": "decode",
        }
    if rgb.shape[0] < 512 or rgb.shape[1] < 512:
        # Tiny preview won't carry useful sharpness — fall through to
        # full mode where the full-res RGB is available.
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": (
                f"preview too small ({rgb.shape[1]}x{rgb.shape[0]}); "
                "falling through to full mode"
            ),
            "error_kind": "decode",
        }

    try:
        exif = build_exif_from_head(head_bytes)
    except ExifFromHeadError as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": str(exc),
            "error_kind": "exif",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
            "error": f"exif build failed: {exc}",
            "error_kind": "exif",
        }

    # Copy RGB into the rgb_shm slot.
    try:
        rgb_shm = shared_memory.SharedMemory(name=rgb_shm_name, create=False)
    except (FileNotFoundError, OSError) as exc:
        return {
            "file": file_str,
            "mtime": mtime,
            "size": size,
            "mode_b_fallback": True,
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
                "mode_b_fallback": True,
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
        "exif": exif,
        # Hand the preview JPEG bytes to the main process so the HTML
        # thumbnail writer can reuse them (avoids re-encoding from RGB).
        "preview_jpeg_bytes": preview_bytes,
        "shm_name": rgb_shm_name,
        "rgb_shape": tuple(int(x) for x in rgb.shape),
        "rgb_dtype": str(rgb.dtype),
        "rgb_nbytes": nbytes,
        "decode_proc_s": decode_proc_s,
        # Spec § 6.7 reviewer rule: exactly two assignment sites for
        # score_substrate. This one (Mode B success), and the
        # FocusResult default ("libraw"). Don't add more.
        "score_substrate": "preview",
    }


__all__ = ["worker_preview_decode_from_shm"]
