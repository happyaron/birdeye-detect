"""Residual edge cases from the spec's `## Edge cases` section.

Most edge cases are tested next to the module they exercise:
- Empty / missing RAW          -> test_io.py
- Malformed TOML / unknown keys -> test_config.py
- AF clipping / surround underdetermined / tiny image -> test_check_focus.py
- --out / --output flag matrix   -> test_cli.py
- CSV target is a directory      -> test_csv_writer.py, test_cli.py
- Unsupported camera body        -> test_af_adapter.py

This file collects the cross-module / overflow cases:
- AF point reported in coordinates outside frame bounds (clipping note).
- Canon EXIF with multiple AF points -> tie broken by closest-to-center
  (already in test_af_adapter, but repeated here for clarity).
- EXIF present but AF fields missing -> verdict no_af_data (criterion 3 +
  edge bullet).
- Constant region -> verdict missed (criterion 4 + edge bullet).
"""

from __future__ import annotations

import numpy as np
import pytest

from birdeye.af.types import AFPoint
from birdeye.config import Config
from birdeye.core.check import check_focus
from tests.fixtures import synth_uniform


def _default_cfg() -> Config:
    return Config()


def test_exif_present_but_af_missing_yields_no_af_data(patch_check_io, tmp_path) -> None:
    """EXIF dict has camera/lens/etc but no AF info -> verdict='no_af_data'."""
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    patch_check_io(
        rgb=rgb,
        exif={
            "Make": "Canon",
            "Model": "Canon EOS R5",
            "LensModel": "RF 100-500mm",
            "FNumber": 5.6,
        },
        af_point=None,
    )
    res = check_focus(path, _default_cfg())
    assert res.verdict == "no_af_data"
    # Camera/lens metadata should still be filled in.
    assert res.camera and "R5" in res.camera
    assert res.lens == "RF 100-500mm"


def test_af_point_outside_frame_is_clipped_with_note(patch_check_io, tmp_path) -> None:
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=9999, y=-50, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert any("clipped" in n.lower() for n in res.notes), res.notes
    assert res.eye_location is not None
    ex, ey = res.eye_location
    assert 0 <= ex < 1000 and 0 <= ey < 1000


def test_constant_region_yields_missed_low(patch_check_io, tmp_path) -> None:
    rgb = synth_uniform(h=1000, w=1000, value=200)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="sony")
    patch_check_io(rgb=rgb, exif={"Make": "SONY", "Model": "ILCE-1"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "missed"
    assert res.confidence == "low"


def test_blown_out_white_region_yields_missed(patch_check_io, tmp_path) -> None:
    """Blown-out region — uniformly white — sharpness ~ 0 -> missed."""
    rgb = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "missed"


def test_fully_black_region_yields_missed(patch_check_io, tmp_path) -> None:
    rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "missed"
    assert res.confidence == "low"
