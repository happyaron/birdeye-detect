"""Sony AF adapter.

Handles three layouts found in A1/A1m2 EXIF:

1. `FocalPlaneAFPointLocation = "x y"` in pixel coordinates.
2. `FocalPlaneAFPointLocation = "0.5 0.5"` normalized in `[0, 1]`.
3. Older `AFPointSelected` reporting a named zone — mapped to an approximate
   center via `_ZONE_FRACTIONS`.
"""

from __future__ import annotations

import logging
from typing import Any

from .types import AFPoint

log = logging.getLogger(__name__)


SUPPORTED_MODELS: tuple[str, ...] = ("ILCE-1", "ILCE-1M2")
SUPPORTED_FRIENDLY: tuple[str, ...] = ("A1", "A1 II", "A1M2")


# Rough centers for named zones, as fractions of frame width/height. These are
# used only by the legacy `AFPointSelected` path and are intentionally coarse.
_ZONE_FRACTIONS: dict[str, tuple[float, float]] = {
    "CENTER": (0.50, 0.50),
    "TOP": (0.50, 0.20),
    "BOTTOM": (0.50, 0.80),
    "LEFT": (0.20, 0.50),
    "RIGHT": (0.80, 0.50),
    "TOP-LEFT": (0.20, 0.20),
    "TOP-RIGHT": (0.80, 0.20),
    "BOTTOM-LEFT": (0.20, 0.80),
    "BOTTOM-RIGHT": (0.80, 0.80),
    "UPPER LEFT": (0.20, 0.20),
    "UPPER RIGHT": (0.80, 0.20),
    "LOWER LEFT": (0.20, 0.80),
    "LOWER RIGHT": (0.80, 0.80),
}


def is_supported_sony(exif: dict[str, Any]) -> bool:
    model = str(exif.get("Model", "")).upper()
    if any(m.upper() in model for m in SUPPORTED_MODELS):
        return True
    return any(m.upper() in model for m in SUPPORTED_FRIENDLY)


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _frame_dims(exif: dict[str, Any]) -> tuple[int, int] | None:
    w = _to_int(
        exif.get("ImageWidth")
        or exif.get("ExifImageWidth")
        or exif.get("SonyRawImageSize")
    )
    h = _to_int(
        exif.get("ImageHeight")
        or exif.get("ExifImageHeight")
    )
    if not w or not h:
        return None
    return w, h


def _parse_pair(value: Any) -> tuple[tuple[float, float], str] | None:
    """Parse `"x y"` or `[x, y]` to a pair of floats with a format hint.

    Returns ``((x, y), hint)`` where ``hint`` is one of ``"pixel"``,
    ``"normalized"``, or ``"unknown"``. The hint is derived from the raw
    representation: string tokens like ``"0.5"`` arrive as floats with a
    fractional part (suggests normalized); ``"1234"`` arrives as an integer-
    valued float (suggests pixel). The caller still validates against the
    frame dimensions before trusting the hint.
    """
    if value is None:
        return None
    raw_parts: list[Any] | None = None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        raw_parts = [value[0], value[1]]
    elif isinstance(value, str):
        parts = value.replace(",", " ").split()
        if len(parts) < 2:
            return None
        raw_parts = parts[:2]
    if raw_parts is None:
        return None
    try:
        fx = float(raw_parts[0])
        fy = float(raw_parts[1])
    except (TypeError, ValueError):
        return None

    # Hint from raw representation: a fractional component in either coord
    # strongly suggests normalized; both being integer-valued suggests pixel.
    def _has_fraction(s: Any) -> bool:
        if isinstance(s, str):
            return "." in s or "e" in s.lower()
        if isinstance(s, float):
            return s != int(s)
        return False

    if _has_fraction(raw_parts[0]) or _has_fraction(raw_parts[1]):
        hint = "normalized"
    elif isinstance(raw_parts[0], int) and isinstance(raw_parts[1], int):
        hint = "pixel"
    elif (
        isinstance(raw_parts[0], str)
        and isinstance(raw_parts[1], str)
        and raw_parts[0].lstrip("-").isdigit()
        and raw_parts[1].lstrip("-").isdigit()
    ):
        hint = "pixel"
    else:
        hint = "unknown"
    return (fx, fy), hint


def extract(exif: dict[str, Any]) -> AFPoint | None:
    """Parse Sony AF metadata. Returns `None` when AF data is absent."""
    dims = _frame_dims(exif)
    if dims is None:
        return None
    frame_w, frame_h = dims

    parsed = _parse_pair(exif.get("FocalPlaneAFPointLocation"))
    if parsed is not None:
        (x, y), hint = parsed
        # Decision rule: if the raw representation says "pixel" (integer-only
        # tokens), trust it even when the values happen to be <=1.0 — this
        # is the bug-fix for issue 5. Only treat values as normalized when
        # the hint is "normalized" OR (hint is "unknown" AND both coords are
        # safely inside [0, 1]).
        is_normalized = (
            hint == "normalized"
            or (hint == "unknown" and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
        )
        if is_normalized and not (x == 0.0 and y == 0.0):
            return AFPoint(
                x=int(round(x * frame_w)),
                y=int(round(y * frame_h)),
                frame_w=frame_w,
                frame_h=frame_h,
                source="sony",
            )
        # Pixel form (also catches the (0, 0) edge case when the hint is
        # explicit). We still skip a (0, 0) pair when the hint is unknown
        # since that's likely a sentinel "no AF".
        if hint == "pixel" or x > 0 or y > 0:
            return AFPoint(
                x=int(round(x)),
                y=int(round(y)),
                frame_w=frame_w,
                frame_h=frame_h,
                source="sony",
            )

    # Legacy zone-name fallback.
    selected = exif.get("AFPointSelected")
    if isinstance(selected, str):
        key = selected.strip().upper()
        if key in _ZONE_FRACTIONS:
            fx, fy = _ZONE_FRACTIONS[key]
            return AFPoint(
                x=int(round(fx * frame_w)),
                y=int(round(fy * frame_h)),
                frame_w=frame_w,
                frame_h=frame_h,
                source="sony",
            )
    return None
