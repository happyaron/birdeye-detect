"""RAW decoding via `rawpy`.

Returns an `RGB uint8` ndarray of shape `(H, W, 3)` plus an optional embedded
preview decoded the same way. All errors collapse to `RawDecodeError` so the
CLI can map them to exit code 3.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np

from ..errors import RawDecodeError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawDecoded:
    """Decoded RAW payload.

    Attributes
    ----------
    rgb
        Full-resolution image, `uint8`, shape `(H, W, 3)`, RGB channel order.
    preview_jpeg_bytes
        Embedded preview as raw JPEG bytes (e.g. the camera-generated full-
        size preview every Canon CR3 contains), or ``None`` if the RAW had no
        preview. The HTML thumbnail writer can decode this lazily with PIL's
        JPEG draft mode — no full-resolution intermediate ndarray is needed.
    """

    rgb: np.ndarray
    preview_jpeg_bytes: bytes | None


def _check_path(path: Path) -> None:
    if not path.exists():
        raise RawDecodeError(f"file does not exist: {path}")
    if not path.is_file():
        raise RawDecodeError(f"not a regular file: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise RawDecodeError(f"could not stat {path}: {exc}") from exc
    if size == 0:
        raise RawDecodeError(f"could not decode RAW: empty file: {path}")


def _extract_preview(raw_obj: object) -> bytes | None:
    """Best-effort preview extraction. Returns JPEG bytes or None.

    For cameras whose embedded preview is JPEG (Canon CR3, most Sony ARW)
    this is a near-free byte copy — no decode happens here. For the rare
    BITMAP-format case (older or non-Canon/Sony bodies) we encode the
    bitmap to a JPEG inside the worker so the downstream pipeline only
    has to handle one type.
    """
    try:
        import rawpy  # noqa: F401  (only imported to access exception class)
    except ImportError:
        return None
    try:
        thumb = raw_obj.extract_thumb()  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 — rawpy raises broad errors
        log.debug("preview extraction failed: %s", exc)
        return None
    if thumb is None:
        return None
    fmt = getattr(thumb, "format", None)
    data = getattr(thumb, "data", None)
    if data is None:
        return None
    fmt_name = getattr(fmt, "name", str(fmt)).upper() if fmt is not None else ""
    # JPEG: hand back the raw bytes; the thumbnail writer will use PIL
    # draft mode to do a cheap DCT-domain downsample.
    if "JPEG" in fmt_name or isinstance(data, (bytes, bytearray)):
        return bytes(data)
    # BITMAP: encode to JPEG in the worker so the rest of the pipeline
    # only has to handle one type. Quality 90 matches the typical embedded
    # camera JPEG quality.
    if isinstance(data, np.ndarray):
        arr = data
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8, copy=False)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            try:
                from PIL import Image
            except ImportError:
                return None
            try:
                img = Image.fromarray(arr[..., :3])
                buf = BytesIO()
                img.save(buf, "JPEG", quality=90)
                return buf.getvalue()
            except Exception as exc:  # noqa: BLE001
                log.debug("bitmap-preview encode failed: %s", exc)
                return None
    return None


def _postprocess_and_preview(raw_obj: object, identifier: str) -> RawDecoded:
    """Shared postprocess + preview extraction. ``identifier`` is just used
    in error messages ('path/to/file' or '<bytes>')."""
    import rawpy

    libraw_error = getattr(rawpy, "LibRawError", Exception)
    try:
        try:
            rgb = raw_obj.postprocess(  # type: ignore[attr-defined]
                output_bps=8, no_auto_bright=True, use_camera_wb=True
            )
        except libraw_error as exc:
            raise RawDecodeError(
                f"could not decode RAW {identifier}: {exc}"
            ) from exc
        except (OSError, ValueError) as exc:
            raise RawDecodeError(
                f"could not decode RAW {identifier}: {exc}"
            ) from exc

        if not isinstance(rgb, np.ndarray):
            raise RawDecodeError(
                f"unexpected RAW postprocess result type: {type(rgb).__name__}"
            )
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise RawDecodeError(
                f"unexpected RAW image shape {rgb.shape}; expected (H, W, 3)"
            )
        if rgb.dtype != np.uint8:
            rgb = rgb.astype(np.uint8, copy=False)

        preview = _extract_preview(raw_obj)
    finally:
        close = getattr(raw_obj, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass

    return RawDecoded(rgb=rgb, preview_jpeg_bytes=preview)


def decode_raw(path: Path) -> RawDecoded:
    """Decode a RAW file to an RGB uint8 ndarray plus optional preview.

    Raises
    ------
    RawDecodeError
        For any failure (missing file, empty file, libraw error, unexpected
        decoder output).
    """
    path = Path(path)
    _check_path(path)

    try:
        import rawpy
    except ImportError as exc:
        raise RawDecodeError(
            "rawpy is not installed; cannot decode RAW files"
        ) from exc

    libraw_error = getattr(rawpy, "LibRawError", Exception)

    try:
        raw_obj = rawpy.imread(str(path))
    except libraw_error as exc:
        raise RawDecodeError(f"could not decode RAW {path}: {exc}") from exc
    except (OSError, ValueError) as exc:
        raise RawDecodeError(f"could not decode RAW {path}: {exc}") from exc

    return _postprocess_and_preview(raw_obj, str(path))


def _open_raw_from_bytes(data: bytes | memoryview) -> object:
    """Open the RAW bytes into a ``rawpy.RawPy`` without postprocessing.

    Lets the worker extract EXIF / MakerNote data from the still-open
    ``raw_obj`` (rawpy attrs ``.other`` / ``.lens`` / ``.sizes`` go away
    after postprocess + close) before handing off to
    ``_postprocess_and_preview`` for the heavy work.
    """
    if not data:
        raise RawDecodeError("could not decode RAW: empty bytes")
    try:
        import rawpy
    except ImportError as exc:
        raise RawDecodeError(
            "rawpy is not installed; cannot decode RAW files"
        ) from exc

    libraw_error = getattr(rawpy, "LibRawError", Exception)
    try:
        return rawpy.imread(BytesIO(bytes(data)))
    except libraw_error as exc:
        raise RawDecodeError(f"could not decode RAW from bytes: {exc}") from exc
    except (OSError, ValueError) as exc:
        raise RawDecodeError(f"could not decode RAW from bytes: {exc}") from exc


def decode_raw_from_bytes(data: bytes | memoryview) -> RawDecoded:
    """Decode an in-memory RAW payload (as produced by reading a CR3/ARW
    fully into RAM in the I/O thread).

    Produces a ``RawDecoded`` bit-identical to ``decode_raw`` because libraw
    reads the same byte stream either way — file path vs file-like is just
    a transport detail to the decoder.
    """
    raw_obj = _open_raw_from_bytes(data)
    return _postprocess_and_preview(raw_obj, "<bytes>")
