"""Tests for `birdeye.af.adapter` (and the canon / sony adapters).

Acceptance criteria covered:
- 8  Canon AF normalisation
- 9  Sony AF normalisation
- 10 No AF fields -> returns None
- Edge cases: Canon multiple in-focus points, AF outside bounds (clipping is
  done in core/check.py, but the adapter's responsibility is to emit a sane
  AFPoint), unsupported body -> UnsupportedCameraError.
"""

from __future__ import annotations

import pytest

from birdeye.af.adapter import extract_af_point
from birdeye.af.types import AFPoint
from birdeye.errors import UnsupportedCameraError


# -- criterion 8 -----------------------------------------------------------

def test_canon_r5_af_point_normalized() -> None:
    """Canon R5 AF coords are center-origin. A point at (200, -100) means
    200px right of center, 100px above center. The adapter shifts to
    top-left origin: (200 + 4096, -100 + 2732) = (4296, 2632)."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "CanonImageWidth": 8192,
        "CanonImageHeight": 5464,
        "AFAreaXPositions": [200],
        "AFAreaYPositions": [-100],
        "AFPointsInFocus": 0b1,
    }
    af = extract_af_point(exif)
    assert af == AFPoint(x=4296, y=2632, frame_w=8192, frame_h=5464, source="canon")


def test_canon_multiple_in_focus_picks_center_closest() -> None:
    """Edge case: multiple AF points in focus -> tie broken by closest to
    frame center. Center-origin: (0,0) is center, so (100, -50) is closer
    to center than (-2000, 1500)."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "CanonImageWidth": 8192,
        "CanonImageHeight": 5464,
        "AFAreaXPositions": [-2000, 100],
        "AFAreaYPositions": [1500, -50],
        "AFPointsInFocus": 0b11,
    }
    af = extract_af_point(exif)
    assert af is not None
    # (100, -50) is closer to (0,0) than (-2000, 1500).
    # Shifted to top-left: (100 + 4096, -50 + 2732) = (4196, 2682).
    assert af.x == 4196 and af.y == 2682


def test_canon_r7_supported() -> None:
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R7",
        "CanonImageWidth": 6960,
        "CanonImageHeight": 4640,
        "AFAreaXPositions": [0],
        "AFAreaYPositions": [0],
        "AFPointsInFocus": 0b1,
    }
    af = extract_af_point(exif)
    assert af is not None
    assert af.source == "canon"
    # Center-origin (0,0) → top-left (3480, 2320)
    assert af.x == 3480 and af.y == 2320


def test_canon_unsupported_body_raises() -> None:
    """Edge case: Canon R6 is not in the Phase 1 list -> exit code 5 path."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R6",
        "CanonImageWidth": 5472,
        "CanonImageHeight": 3648,
        "AFAreaXPositions": [0],
        "AFAreaYPositions": [0],
        "AFPointsInFocus": 0b1,
    }
    with pytest.raises(UnsupportedCameraError):
        extract_af_point(exif)


# -- criterion 9 -----------------------------------------------------------

def test_sony_a1_af_point_normalized_from_fractions() -> None:
    """Sony A1 with `FocalPlaneAFPointLocation='0.5 0.5'` (normalized) on
    8640x5760 frame -> AFPoint(4320, 2880, ..., source='sony')."""
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        "FocalPlaneAFPointLocation": "0.5 0.5",
    }
    af = extract_af_point(exif)
    assert af == AFPoint(x=4320, y=2880, frame_w=8640, frame_h=5760, source="sony")


def test_sony_a1_af_point_pixel_coordinates() -> None:
    """Sony alternate form: pixel coordinates."""
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        "FocalPlaneAFPointLocation": "1234 567",
    }
    af = extract_af_point(exif)
    assert af is not None
    assert af.x == 1234 and af.y == 567
    assert af.source == "sony"


def test_sony_a1m2_supported() -> None:
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1M2",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
        "FocalPlaneAFPointLocation": "0.25 0.75",
    }
    af = extract_af_point(exif)
    assert af is not None
    assert af.source == "sony"
    assert af.x == int(round(0.25 * 8640))
    assert af.y == int(round(0.75 * 5760))


def test_sony_unsupported_body_raises() -> None:
    """Sony A7R V should NOT silently fall through."""
    exif = {
        "Make": "SONY",
        "Model": "ILCE-7RM5",
        "ImageWidth": 9504,
        "ImageHeight": 6336,
        "FocalPlaneAFPointLocation": "0.5 0.5",
    }
    with pytest.raises(UnsupportedCameraError):
        extract_af_point(exif)


# -- criterion 10 ----------------------------------------------------------

def test_no_af_fields_returns_none() -> None:
    """An EXIF dict with no AF fields at all returns None, does not raise."""
    exif: dict = {}
    assert extract_af_point(exif) is None


def test_canon_without_af_data_returns_none() -> None:
    """Canon body present but no AF arrays -> None (no error)."""
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "CanonImageWidth": 8192,
        "CanonImageHeight": 5464,
        # No AFAreaXPositions / Y / InFocus.
    }
    assert extract_af_point(exif) is None


def test_sony_without_af_data_returns_none() -> None:
    exif = {
        "Make": "SONY",
        "Model": "ILCE-1",
        "ImageWidth": 8640,
        "ImageHeight": 5760,
    }
    assert extract_af_point(exif) is None


def test_unknown_vendor_returns_none() -> None:
    """Unknown vendor (e.g. Nikon) returns None — does not raise."""
    exif = {"Make": "Nikon", "Model": "Z9"}
    assert extract_af_point(exif) is None
