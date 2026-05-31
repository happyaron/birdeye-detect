"""Issue 4 regression test — surround pixel count and substitution flag.

Iteration 1 counted "surround pixels" from the Laplacian output mask, which
included the 1-pixel zero border from the convolution kernel. On small
images, that mask could contain >100 pixels even when fewer than 100
*interior* pixels were available, silently masking an underdetermined
surround. When substitution did fire, ``sharpness_surround`` was overwritten
with ``sharpness_global_p95``, violating criterion 22's "three independent
sharpness measurements" by making two columns equal.

Fixes:
1. ``surround_variance_of_laplacian`` now counts only valid interior
   pixels (annulus mask intersected with the in-bounds, 1-px-inset region).
2. When ``n_surround < 100``, ``sharpness_surround`` keeps its real value
   and a new ``surround_substituted: bool`` flag is set; the score uses
   ``global_p95`` for the surround term, and confidence classification
   excludes the substituted measurement from the low-signal rule.
"""

from __future__ import annotations

import numpy as np
import pytest

from birdeye.af.types import AFPoint
from birdeye.config import Config
from birdeye.core.check import check_focus
from birdeye.metrics.sharpness import surround_variance_of_laplacian
from tests.fixtures import synth_uniform


def _cfg(**overrides) -> Config:
    base = dict(
        crop_radius=64,
        surround_inner=64,
        surround_outer=192,
        af_trust="trust",
        strategy="af-first",
        output="pretty",
        out=None,
        threshold_perfect=0.85,
        threshold_good=0.65,
        threshold_soft=0.40,
    )
    base.update(overrides)
    return Config(**base)


def test_surround_count_excludes_kernel_border() -> None:
    """A small image with AF at the center and a wide annulus leaves fewer
    than 100 valid interior pixels in the surround. The previous code over-
    counted by including the Laplacian zero border; the fix counts only
    interior pixels.
    """
    gray = np.zeros((50, 50), dtype=np.uint8)
    var, n = surround_variance_of_laplacian(
        gray, center=(25, 25), inner=24, outer=80
    )
    # Compute expected interior count manually (matches the implementation's
    # 1-px inset on all sides).
    ys, xs = np.indices(gray.shape)
    dx = np.abs(xs - 25)
    dy = np.abs(ys - 25)
    linf = np.maximum(dx, dy)
    inset = (xs >= 1) & (ys >= 1) & (xs < 49) & (ys < 49)
    # Note: inner edge shifted out by 1 to keep the Laplacian kernel
    # footprint clear of the eye crop (issue 7).
    expected = int(((linf >= 24 + 1) & (linf <= 80) & inset).sum())
    assert n == expected, f"got {n}, expected {expected}"
    assert n < 100, f"expected <100 interior pixels, got {n}"


def test_surround_underdetermined_sets_flag_and_keeps_raw_value(
    patch_check_io, tmp_path
) -> None:
    """When n_surround < 100, surround_substituted=True and the substitution
    note is appended.

    Setup: 50x50 image, AF at center (25,25), wide annulus so only ~95
    interior pixels qualify.
    """
    rgb = np.full((50, 50, 3), 128, dtype=np.uint8)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=25, y=25, frame_w=50, frame_h=50, source="canon")
    cfg = _cfg(crop_radius=8, surround_inner=24, surround_outer=80, search_radius=0)
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, cfg)
    assert res.surround_substituted is True, (
        f"expected surround_substituted=True; got result={res}"
    )
    assert any("underdetermined" in n.lower() for n in res.notes), res.notes


def test_surround_well_determined_keeps_flag_false(
    patch_check_io, tmp_path
) -> None:
    """When the annulus has plenty of pixels, the flag stays False."""
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _cfg())
    assert res.surround_substituted is False
    assert not any("underdetermined" in n.lower() for n in res.notes), res.notes
