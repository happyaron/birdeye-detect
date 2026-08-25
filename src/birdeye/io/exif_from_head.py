"""Build the consumer-facing EXIF dict from a RAW file's head bytes alone.

Mode B's worker never opens the file with rawpy, so the libraw-sourced
fields (`raw_obj.other` / `.lens` / `.sizes`) are not available. This
module parses the same fields directly out of the CR3's CMT2 (Canon
ExifIFD) or the ARW's ExifIFD, plus Make / Model and CanonAFInfo2 / Sony
Tag9402 via the existing :mod:`makernote_af` walker.

The output dict matches the shape produced by
``build_exif_from_raw`` for the keys the downstream pipeline actually
reads — see ``.claude/specs/current.md`` § 3 / § 5.4.
"""

from __future__ import annotations

import struct
from typing import Any

from . import makernote_af


class ExifFromHeadError(Exception):
    """Could not build the consumer-facing EXIF dict from head bytes."""


_R5_DEFAULT_WIDTH = 8192
_R5_DEFAULT_HEIGHT = 5464


def build_exif_from_head(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Build the EXIF dict using only the file's head region.

    Parameters
    ----------
    raw_bytes
        At minimum the first ``moov`` worth of bytes (and CMT atoms
        inside it) for a CR3, or the TIFF IFD0+IFD1 region for an ARW.
        Mode B's reader supplies a 256 KB head region.

    Returns
    -------
    dict
        Same shape as :func:`birdeye.io.exif_from_raw.build_exif_from_raw`
        for the keys consumed by AF adapters and ``core/check``.

    Raises
    ------
    ExifFromHeadError
        On any structural failure (Make/Model missing, CMT2 absent,
        required tag missing). The Mode B dispatch treats this as a
        fall-through signal — the file gets re-dispatched through the
        full-mode path.
    """
    try:
        make, model = makernote_af.parse_make_model(raw_bytes)
    except makernote_af.MakerNoteParseError as exc:
        raise ExifFromHeadError(f"IFD0 Make/Model: {exc}") from exc
    except (struct.error, IndexError, ValueError) as exc:
        raise ExifFromHeadError(f"IFD0 Make/Model: {exc}") from exc

    exif: dict[str, Any] = {"Make": make, "Model": model}

    vendor = make.strip().upper()
    if "CANON" in vendor:
        try:
            exif.update(makernote_af.parse_canon_exif_ifd(raw_bytes))
        except makernote_af.MakerNoteParseError as exc:
            raise ExifFromHeadError(f"Canon CMT2: {exc}") from exc
        except (struct.error, IndexError, ValueError) as exc:
            raise ExifFromHeadError(f"Canon CMT2: {exc}") from exc
        try:
            exif.update(makernote_af.parse_canon_af(raw_bytes))
        except makernote_af.MakerNoteParseError as exc:
            raise ExifFromHeadError(f"CanonAFInfo2: {exc}") from exc
        except (struct.error, IndexError, ValueError) as exc:
            raise ExifFromHeadError(f"CanonAFInfo2: {exc}") from exc
    elif "SONY" in vendor:
        try:
            exif.update(makernote_af.parse_sony_exif_ifd(raw_bytes))
        except makernote_af.MakerNoteParseError as exc:
            raise ExifFromHeadError(f"Sony ExifIFD: {exc}") from exc
        except (struct.error, IndexError, ValueError) as exc:
            raise ExifFromHeadError(f"Sony ExifIFD: {exc}") from exc
        try:
            exif.update(makernote_af.parse_sony_af(raw_bytes))
        except makernote_af.MakerNoteParseError as exc:
            raise ExifFromHeadError(f"Sony AF: {exc}") from exc
        except (struct.error, IndexError, ValueError) as exc:
            raise ExifFromHeadError(f"Sony AF: {exc}") from exc
    else:
        raise ExifFromHeadError(f"unsupported camera vendor: {make!r}")

    # Mirror the libraw-sourced shape: emit ImageWidth/ImageHeight (the
    # libraw path uses these to set the consumer-facing "sensor size"
    # entries). When CMT2 already gave us ExifImageWidth/Height we trust
    # those — they match the full-res JPEG dimensions.
    w = exif.get("ExifImageWidth")
    h = exif.get("ExifImageHeight")
    if (w is None or h is None) and "CANON" in vendor and "R5" in model.upper():
        # Best-effort fallback for known R5 — see spec § 6.3 commentary.
        w = _R5_DEFAULT_WIDTH
        h = _R5_DEFAULT_HEIGHT
    if w is None or h is None:
        raise ExifFromHeadError("could not determine image dimensions from head")
    exif["ImageWidth"] = int(w)
    exif["ImageHeight"] = int(h)
    exif.setdefault("ExifImageWidth", int(w))
    exif.setdefault("ExifImageHeight", int(h))

    return exif


__all__ = ["build_exif_from_head", "ExifFromHeadError"]
