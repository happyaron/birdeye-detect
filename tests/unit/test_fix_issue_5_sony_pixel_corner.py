"""Issue 5 regression test — Sony pixel coords (0, 1) / (1, 1) misclassified.

The previous heuristic treated any pair with both components in [0.0, 1.0]
as normalized. ``FocalPlaneAFPointLocation = "1 0"`` is a pixel coordinate
(AF at the very top-right column), but the old code would scale it by
``frame_w`` and emit ``AFPoint(x=8640, y=0)``. The fix uses a format hint
from the raw token shape (integer-only -> pixel, fractional -> normalized).
"""

from __future__ import annotations

from birdeye.af.adapter import extract_af_point
from birdeye.af.types import AFPoint


def test_sony_pixel_one_zero_is_not_treated_as_normalized() -> None:
    """``"1 0"`` is a pixel coord — the result must be ``AFPoint(x=1, y=0)``,
    not ``AFPoint(x=8640, y=0)`` (the result of normalizing).
    """
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        "FocalPlaneAFPointLocation": "1 0",
    }
    af = extract_af_point(exif)
    assert af is not None
    assert af.x == 1, f"x should be 1 (pixel) not {af.x}"
    assert af.y == 0


def test_sony_pixel_one_one_is_not_treated_as_normalized() -> None:
    """``"1 1"`` is a 1x1 pixel coordinate (corner). Must not be scaled."""
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        "FocalPlaneAFPointLocation": "1 1",
    }
    af = extract_af_point(exif)
    assert af is not None
    assert (af.x, af.y) == (1, 1), (af.x, af.y)


def test_sony_normalized_half_half_still_works() -> None:
    """``"0.5 0.5"`` keeps normalized handling — fractional part is the hint."""
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        "FocalPlaneAFPointLocation": "0.5 0.5",
    }
    af = extract_af_point(exif)
    assert af == AFPoint(x=4320, y=2880, frame_w=8640, frame_h=5760, source="sony")


def test_sony_normalized_one_zero_with_explicit_float_is_normalized() -> None:
    """If the value is provided as a real float ``[1.0, 0.0]`` (already
    parsed by pyexiftool), there's no token-shape hint, but both coords are
    in [0, 1] so the unknown-hint fallback treats them as normalized. This
    matches the legacy behaviour for the well-known ``"0.5 0.5"`` case.
    """
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        # Explicit floats: hint becomes "unknown" because there's no integer
        # tag; both <=1 so the fallback applies.
        "FocalPlaneAFPointLocation": [1.0, 0.0],
    }
    af = extract_af_point(exif)
    assert af is not None
    # 1.0 * 8640 = 8640 — this is the *legacy* normalized interpretation.
    assert af.x == 8640
