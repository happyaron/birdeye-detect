"""Build the EXIF dict the worker pipeline expects, without exiftool.

Combines values libraw already decoded (``rawpy.RawPy.other`` / ``.lens``
/ ``.sizes``) with a small in-process MakerNote byte parse. Never spawns
exiftool, never opens the file.

The shape of the returned dict matches what ``io/exif.py::read_exif``
produced for the keys consumed by ``af/canon.py``, ``af/sony.py``,
``af/adapter.py``, and ``core/check.py``. See
``.claude/specs/current.md`` § 3 for the audit table.
"""

from __future__ import annotations

import struct
from typing import Any

from . import makernote_af


class ExifFromRawError(Exception):
    """Could not build the EXIF dict from libraw + byte parsing."""


def _format_shutter_speed(seconds: float) -> str:
    """Reproduce the exiftool-style numeric-mode ExposureTime string.

    The legacy ``read_exif`` returned a stringified float in exposure
    seconds (e.g. ``'0.00246078330057593'``). rawpy reports the same
    value with float64 precision — we round-trip through ``repr`` so
    downstream string-equality consumers (CSV / SQLite columns) see
    the same shape they did before this refactor.
    """
    return repr(float(seconds))


def build_exif_from_raw(
    raw_obj: Any, raw_bytes: bytes | memoryview
) -> dict[str, Any]:
    """Construct the consumer-facing EXIF dict.

    Parameters
    ----------
    raw_obj
        An open ``rawpy.RawPy`` for the file. Must still have valid
        ``.other`` / ``.lens`` / ``.sizes`` (i.e. not yet closed).
    raw_bytes
        The full RAW file bytes (CR3 ISOBMFF or ARW TIFF), used by the
        MakerNote byte parser. The same buffer the worker already has in
        shared memory — no extra disk read.

    Raises
    ------
    ExifFromRawError
        On any parse failure (missing IFD0 Make/Model, missing
        CanonAFInfo2, malformed MakerNote, unknown vendor). The worker
        maps this to ``error_kind="exif"`` and skips the file. No
        exiftool fallback.
    """
    try:
        make, model = makernote_af.parse_make_model(raw_bytes)
    except makernote_af.MakerNoteParseError as exc:
        raise ExifFromRawError(f"IFD0 Make/Model: {exc}") from exc
    except (struct.error, IndexError, ValueError) as exc:
        raise ExifFromRawError(f"IFD0 Make/Model: {exc}") from exc

    exif: dict[str, Any] = {
        "Make": make,
        "Model": model,
    }

    # rawpy fields. libraw populates these for all RAW formats it supports;
    # the consumers all do .get(...) so a missing key on a future format
    # would just degrade gracefully — but for the supported R5/R7/A1/A1m2
    # bodies these are always present.
    try:
        other = raw_obj.other
        lens = raw_obj.lens
        sizes = raw_obj.sizes
    except AttributeError as exc:
        raise ExifFromRawError(f"rawpy fields unavailable: {exc}") from exc

    lens_model = getattr(lens, "model", None)
    if lens_model is not None:
        exif["LensModel"] = str(lens_model)

    aperture = getattr(other, "aperture", None)
    if aperture is not None:
        exif["FNumber"] = float(aperture)

    shutter = getattr(other, "shutter_speed", None)
    if shutter is not None:
        exif["ExposureTime"] = _format_shutter_speed(float(shutter))

    iso = getattr(other, "iso_speed", None)
    if iso is not None:
        exif["ISO"] = int(iso)

    width = int(getattr(sizes, "width", 0))
    height = int(getattr(sizes, "height", 0))
    if width is not None and height is not None:
        exif["ImageWidth"] = width
        exif["ImageHeight"] = height
        exif["ExifImageWidth"] = width
        exif["ExifImageHeight"] = height

    vendor = make.strip().upper()
    if "CANON" in vendor:
        try:
            exif.update(makernote_af.parse_canon_af(raw_bytes))
        except makernote_af.MakerNoteParseError as exc:
            raise ExifFromRawError(f"CanonAFInfo2: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 — wrap stdlib parser bugs
            raise ExifFromRawError(f"CanonAFInfo2: {exc}") from exc
    elif "SONY" in vendor:
        try:
            exif.update(makernote_af.parse_sony_af(raw_bytes))
        except makernote_af.MakerNoteParseError as exc:
            raise ExifFromRawError(f"Sony MakerNote: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise ExifFromRawError(f"Sony MakerNote: {exc}") from exc
    # Unknown vendor: leave the dict at the Make/Model + rawpy basics.
    # The AF adapter at af/adapter.py:56 returns None for unknown Makes,
    # so the file is processed with verdict="no_af_data" — same as today.

    return exif
