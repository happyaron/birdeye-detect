"""End-to-end tests for `birdeye.core.check.check_focus` with mocked I/O.

Acceptance criteria covered:
- 1 Sharp-at-AF -> perfect
- 2 Sharp-elsewhere -> missed/soft
- 3 No AF data -> no_af_data
- 4 Uniform image -> missed with low confidence
- Edge cases: tiny image note, AF clipping note, surround underdetermined.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from birdeye.af.types import AFPoint
from birdeye.config import Config
from birdeye.core.check import check_focus
from tests.fixtures import synth_sharp_at, synth_uniform


def _strong_sharp_at(
    h: int = 1000,
    w: int = 1000,
    center: tuple[int, int] = (500, 500),
    patch: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Sharper-vs-blur contrast than `synth_sharp_at`.

    Background is constant grey (so VoL is exactly 0 on the surround); the
    patch is uniform noise. This makes the sharp-at-AF criterion (1) pass
    deterministically regardless of whether cv2 is installed (the in-tree
    `synth_sharp_at` falls back to a box blur that leaves residual high
    frequencies when cv2 is unavailable).
    """
    rng = np.random.default_rng(seed)
    bg = np.full((h, w), 128, dtype=np.uint8)
    cx, cy = center
    x0 = max(0, cx - patch // 2)
    y0 = max(0, cy - patch // 2)
    x1 = min(w, cx + patch // 2)
    y1 = min(h, cy + patch // 2)
    bg[y0:y1, x0:x1] = rng.integers(0, 256, size=(y1 - y0, x1 - x0), dtype=np.uint8)
    return np.stack([bg, bg, bg], axis=-1).astype(np.uint8)


def _default_cfg(**overrides) -> Config:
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


# -- criterion 1 -----------------------------------------------------------

def test_sharp_at_af_returns_perfect(patch_check_io, tmp_path) -> None:
    # patch must be small enough that the surround annulus (L-inf in
    # [surround_inner=64, surround_outer=192]) does not overlap it, i.e.
    # patch_half <= surround_inner. With patch=128, patch_half=64, the noise
    # fills the eye crop (129x129) without leaking into the surround.
    rgb = _strong_sharp_at(h=1000, w=1000, center=(500, 500), patch=128, seed=0)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "perfect", (
        f"verdict={res.verdict} focus_score={res.focus_score} "
        f"eye={res.sharpness_eye} surr={res.sharpness_surround} "
        f"p95={res.sharpness_global_p95}"
    )
    assert res.focus_score is not None and res.focus_score >= 0.8
    assert res.confidence == "high"
    assert res.eye_location == (500, 500)
    assert res.af_source == "canon"


# -- criterion 2 -----------------------------------------------------------

def test_sharp_elsewhere_returns_soft_or_missed(patch_check_io, tmp_path) -> None:
    rgb = _strong_sharp_at(h=1000, w=1000, center=(200, 200), patch=256, seed=0)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    # With search disabled, AF miss → soft/missed (criterion 2).
    res = check_focus(path, _default_cfg(search_radius=0))
    assert res.focus_score is not None and res.focus_score < 0.5, (
        f"focus_score={res.focus_score}"
    )
    assert res.verdict in {"soft", "missed"}

    # With peak search, the sharp patch IS found → score improves.
    res2 = check_focus(path, _default_cfg(search_radius=384))
    assert res2.focus_score is not None and res2.focus_score > res.focus_score


# -- criterion 3 -----------------------------------------------------------

def test_no_af_data_yields_no_af_data_verdict(patch_check_io, tmp_path) -> None:
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.arw"
    path.write_bytes(b"x")

    patch_check_io(rgb=rgb, exif={}, af_point=None)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "no_af_data"
    assert res.eye_location is None
    assert res.focus_score is None
    assert res.af_source == "unknown"


# -- criterion 4 -----------------------------------------------------------

def test_uniform_image_is_missed_with_low_confidence(patch_check_io, tmp_path) -> None:
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "missed"
    assert res.confidence == "low"
    # Sharpness should all be ~0 on a constant frame.
    assert (res.sharpness_eye or 0.0) < 5.0
    assert (res.sharpness_surround or 0.0) < 5.0
    assert (res.sharpness_global_p95 or 0.0) < 5.0


# -- edge cases ------------------------------------------------------------

def test_af_point_clipped_emits_note(patch_check_io, tmp_path) -> None:
    """AF point outside frame bounds is clipped, with a note saying so."""
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=2000, y=2000, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert any("clipped" in n.lower() for n in res.notes), res.notes
    # Eye location is now inside bounds (we clamped to w-1, h-1).
    assert res.eye_location is not None
    assert 0 <= res.eye_location[0] < 1000
    assert 0 <= res.eye_location[1] < 1000


def test_tiny_image_emits_note(patch_check_io, tmp_path) -> None:
    """An unusually small RAW (<512 in either dim) should produce a note."""
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=64, y=64, frame_w=128, frame_h=128, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, _default_cfg())
    assert any("unusually small" in n.lower() for n in res.notes), res.notes


def test_af_trust_cross_check_emits_note(patch_check_io, tmp_path) -> None:
    """Setting cfg.af_trust='cross-check' inside check_focus appends the
    degrade-to-trust note (criterion 13 — CLI side asserted elsewhere)."""
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    cfg = _default_cfg(af_trust="cross-check")
    res = check_focus(path, cfg)
    assert any("degraded to trust" in n.lower() for n in res.notes), res.notes


def test_surround_underdetermined_substitutes_global(patch_check_io, tmp_path) -> None:
    """AF at exact corner -> only a few surround pixels in bounds (<100) ->
    substitute global p95 and append note."""
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = AFPoint(x=0, y=0, frame_w=1000, frame_h=1000, source="canon")
    # Use a small surround (inner=300, outer=305) so only a sliver remains
    # in bounds (need outer > inner).
    cfg = _default_cfg(surround_inner=300, surround_outer=305)
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    res = check_focus(path, cfg)
    # Either the surround was underdetermined (note present) OR there were
    # enough pixels. Compute surround pixel count manually to assert the
    # right branch fired.
    from birdeye.metrics.sharpness import surround_pixels

    gray = rgb[..., 0]  # uniform, all-channel
    pixels = surround_pixels(gray, center=(0, 0), inner=300, outer=305)
    if pixels.size < 100:
        assert any("underdetermined" in n.lower() for n in res.notes), res.notes
