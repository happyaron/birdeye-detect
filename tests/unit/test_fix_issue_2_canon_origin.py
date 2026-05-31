"""Issue 2 regression test — Canon AF coordinates are center-origin.

Canon EOS R5/R7 AFAreaXPositions/AFAreaYPositions use center-origin:
(0,0) is frame center, negative values are left/above.  Real-world
EXIF from an EOS R5 confirmed a 39x27 grid spanning -3876..+3876 (X)
and -2696..+2504 (Y) on an 8192x5464 frame.

The adapter shifts to top-left origin by adding (frame_w//2, frame_h//2).
"""

from __future__ import annotations

from birdeye.af.adapter import extract_af_point
from birdeye.af.types import AFPoint


def test_canon_center_origin_shifted_to_top_left() -> None:
    """A positive center-origin point is shifted by half-frame."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "CanonImageWidth": 8192,
        "CanonImageHeight": 5464,
        "AFAreaXPositions": [404],  # right of center
        "AFAreaYPositions": [68],   # below center
        "AFPointsInFocus": 0b1,
    }
    af = extract_af_point(exif)
    assert af is not None
    assert af.x == 404 + 4096, f"x not shifted: got {af.x}"
    assert af.y == 68 + 2732, f"y not shifted: got {af.y}"


def test_canon_negative_coords_shifted_to_top_left() -> None:
    """Negative center-origin coords (upper-left quadrant) become valid
    top-left-origin pixels after the shift."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "CanonImageWidth": 8192,
        "CanonImageHeight": 5464,
        "AFAreaXPositions": [-612],
        "AFAreaYPositions": [-96],
        "AFPointsInFocus": 0b1,
    }
    af = extract_af_point(exif)
    assert af is not None
    assert af.x == -612 + 4096  # 3484
    assert af.y == -96 + 2732   # 2636


def test_canon_multiple_center_origin_picks_closest() -> None:
    """With center-origin, closest to center means closest to (0,0)."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R7",
        "CanonImageWidth": 6960,
        "CanonImageHeight": 4640,
        "AFAreaXPositions": [2000, 100],
        "AFAreaYPositions": [1500, -50],
        "AFPointsInFocus": 0b11,
    }
    af = extract_af_point(exif)
    assert af is not None
    # (100, -50) is closer to (0,0) than (2000, 1500).
    # Shifted: (100 + 3480, -50 + 2320) = (3580, 2270).
    assert af.x == 3580 and af.y == 2270
