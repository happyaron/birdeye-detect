"""Canon AF adapter.

Reads `CanonAFInfo2` (or the flattened tags exiftool exposes) and returns the
single in-focus AF point as an `AFPoint`. If multiple points are in focus,
prefer the highest-priority `InFocus` flag and break ties by distance to
frame center.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from .types import AFPoint

log = logging.getLogger(__name__)


# Canon supported bodies for Phase 1. Match is case-insensitive substring on
# the EXIF `Model` field.
SUPPORTED_MODELS: tuple[str, ...] = ("EOS R5", "EOS R7")


def is_supported_canon(exif: dict[str, Any]) -> bool:
    model = str(exif.get("Model", "")).upper()
    return any(m.upper() in model for m in SUPPORTED_MODELS)


def _as_list(value: Any) -> list[Any]:
    """Coerce a scalar/string/list into a list of items.

    pyexiftool returns either a Python list or a space-separated string for
    array tags depending on the tag's grouping. Handle both.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        return [item for item in value.replace(",", " ").split() if item]
    return [value]


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _parse_in_focus_indices(value: Any, n_points: int) -> list[int]:
    """Decode ``AFPointsInFocus`` / ``AFPointsSelected`` into point indices.

    pyexiftool returns Canon CanonAFInfo2 bitmask fields as a
    space-separated string of 16-bit words, e.g. ``"1 0 0 0 ..."``.
    Word *w* covers points ``w*16`` through ``w*16+15``.
    """
    if value is None:
        return []
    if isinstance(value, int):
        return [i for i in range(n_points) if value & (1 << i)]
    items = _as_list(value)
    n_expected_words = (n_points + 15) // 16
    if len(items) == n_expected_words:
        out: list[int] = []
        for w, word_str in enumerate(items):
            word_val = _to_int(word_str)
            if word_val is None:
                continue
            word_val &= 0xFFFF
            for bit in range(16):
                if word_val & (1 << bit):
                    idx = w * 16 + bit
                    if idx < n_points:
                        out.append(idx)
        return out
    # Fallback: treat as explicit index list (CLI exiftool format).
    out = []
    for item in items:
        idx = _to_int(item)
        if idx is not None and 0 <= idx < n_points:
            out.append(idx)
    return out


def extract(exif: dict[str, Any]) -> AFPoint | None:
    """Parse Canon AF metadata. Returns `None` when AF data is absent."""
    xs = _as_list(exif.get("AFAreaXPositions") or exif.get("AFAreaXPosition"))
    ys = _as_list(exif.get("AFAreaYPositions") or exif.get("AFAreaYPosition"))
    if not xs or not ys:
        return None

    n_points = min(len(xs), len(ys))
    if n_points == 0:
        return None

    frame_w = _to_int(
        exif.get("CanonImageWidth")
        or exif.get("AFImageWidth")
        or exif.get("ImageWidth")
        or exif.get("ExifImageWidth")
    )
    frame_h = _to_int(
        exif.get("CanonImageHeight")
        or exif.get("AFImageHeight")
        or exif.get("ImageHeight")
        or exif.get("ExifImageHeight")
    )
    if not frame_w or not frame_h:
        log.debug("Canon AF: missing frame dimensions in EXIF")
        return None

    in_focus = _parse_in_focus_indices(exif.get("AFPointsInFocus"), n_points)
    if not in_focus:
        # Fall back to AFPointsSelected if no in-focus information.
        in_focus = _parse_in_focus_indices(exif.get("AFPointsSelected"), n_points)
    if not in_focus:
        return None

    def _dist_to_center(i: int) -> float:
        x = _to_int(xs[i]) or 0
        y = _to_int(ys[i]) or 0
        # AF coords are center-origin, so (0,0) is frame center.
        return math.hypot(x, y)

    # When several points are in focus, "highest priority" is not exposed as
    # a separate field; ties broken by closest-to-center, as the spec edge
    # case prescribes.
    chosen = min(in_focus, key=_dist_to_center)
    x = _to_int(xs[chosen])
    y = _to_int(ys[chosen])
    if x is None or y is None:
        return None

    # Canon EOS R5/R7 AFAreaXPositions/AFAreaYPositions use center-origin:
    # (0,0) is frame center, negative values are left/above. Shift to
    # top-left origin for the rest of the pipeline.
    px = int(x) + frame_w // 2
    py = int(y) + frame_h // 2
    return AFPoint(x=px, y=py, frame_w=frame_w, frame_h=frame_h, source="canon")
