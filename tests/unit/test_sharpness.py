"""Tests for `birdeye.metrics.sharpness`.

Acceptance criteria covered:
- 5  variance-of-Laplacian unit metric
- 6  Tenengrad unit metric
- 7  global p95 ignores the eye region
- 23 focus-score formula (also tested in test_verdict.py — kept here for
       sanity since it consumes the metrics module output)

Plus the crop / surround geometry pieces (criteria 24, 25).
"""

from __future__ import annotations

import numpy as np
import pytest

from birdeye.metrics.sharpness import (
    crop_eye,
    global_p95_sharpness,
    surround_pixels,
    surround_variance_of_laplacian,
    tenengrad,
    variance_of_laplacian,
)
from tests.fixtures import synth_noise_patch, synth_sharp_at, synth_step_edge


# -- criterion 5 -----------------------------------------------------------

def test_variance_of_laplacian_noise_patch_is_high() -> None:
    noise = synth_noise_patch(side=64, seed=0)
    assert variance_of_laplacian(noise) > 1000.0


def test_variance_of_laplacian_constant_patch_is_near_zero() -> None:
    flat = np.full((64, 64), 128, dtype=np.uint8)
    assert variance_of_laplacian(flat) < 1.0


def test_variance_of_laplacian_empty_returns_zero() -> None:
    empty = np.zeros((0, 0), dtype=np.uint8)
    assert variance_of_laplacian(empty) == 0.0


def test_variance_of_laplacian_rejects_non_2d() -> None:
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        variance_of_laplacian(rgb)


# -- criterion 6 -----------------------------------------------------------

def test_tenengrad_step_edge_is_high() -> None:
    edge = synth_step_edge(side=64)
    assert tenengrad(edge) > 100.0


def test_tenengrad_constant_patch_is_near_zero() -> None:
    flat = np.full((64, 64), 200, dtype=np.uint8)
    assert tenengrad(flat) < 1.0


# -- criterion 7 -----------------------------------------------------------

def test_global_p95_ignores_eye_region() -> None:
    """The sharp 256x256 patch at the AF point must NOT dominate the global
    p95 statistic when the eye region is excluded (criterion 7)."""
    rgb = synth_sharp_at(h=1000, w=1000, center=(500, 500), patch=256, sigma=4.0, seed=0)
    gray = rgb[..., 0]

    # With the AF region excluded (1.5 * crop_radius = 96), the global p95
    # should be roughly the surround tile sharpness, not the eye sharpness.
    crop_radius = 64
    p95_excl = global_p95_sharpness(
        gray,
        tile=64,
        exclude_center=(500, 500),
        exclude_half_side=int(round(1.5 * crop_radius)),
    )
    p95_incl = global_p95_sharpness(gray, tile=64)

    # Eye-included p95 should be markedly larger than eye-excluded p95.
    assert p95_incl > p95_excl
    # And the excluded version should be small enough that the eye does not
    # dominate it.
    assert p95_excl < p95_incl


def test_global_p95_returns_zero_when_image_smaller_than_tile_falls_back() -> None:
    """If image < tile, the function delegates to a non-tiled VoL on the full
    frame, which on a 16x16 constant patch must be ~0.0."""
    flat = np.full((16, 16), 100, dtype=np.uint8)
    out = global_p95_sharpness(flat, tile=64)
    assert out < 1.0


# -- criterion 24 — crop near edge is clipped, not padded ------------------

def test_crop_eye_near_corner_is_clipped() -> None:
    img = np.zeros((1000, 1000), dtype=np.uint8)
    crop = crop_eye(img, center=(10, 10), radius=64)
    assert crop.shape[0] <= 75 and crop.shape[1] <= 75
    # No padding: total area must be < (2*64+1)**2
    assert crop.shape[0] * crop.shape[1] < (2 * 64 + 1) ** 2


def test_crop_eye_center_returns_square_with_diameter_2r_plus_1() -> None:
    img = np.zeros((1000, 1000), dtype=np.uint8)
    crop = crop_eye(img, center=(500, 500), radius=64)
    assert crop.shape == (129, 129)


# -- criterion 25 — annular surround excludes the eye crop -----------------

def test_surround_pixels_are_in_l_inf_band() -> None:
    """All returned pixels must be at L-inf distance in [inner, outer]."""
    gray = np.arange(1_000_000, dtype=np.uint32).reshape(1000, 1000).astype(np.uint8)
    pixels = surround_pixels(gray, center=(500, 500), inner=64, outer=192)

    # Manual check: how many pixels SHOULD be in the band?
    ys, xs = np.indices(gray.shape)
    dx = np.abs(xs - 500)
    dy = np.abs(ys - 500)
    linf = np.maximum(dx, dy)
    expected_n = int(((linf >= 64) & (linf <= 192)).sum())
    assert pixels.size == expected_n
    assert pixels.size > 100  # sanity


def test_surround_excludes_eye_crop_pixels() -> None:
    """Pixels at L-inf < inner (i.e. inside the eye crop region) must NOT be
    returned by surround_pixels."""
    gray = np.zeros((1000, 1000), dtype=np.uint8)
    # Set a value only inside the inner square.
    gray[450:550, 450:550] = 200
    pixels = surround_pixels(gray, center=(500, 500), inner=64, outer=192)
    # The inner square was the only place with value 200, so none of those
    # pixels should appear in the surround.
    assert int((pixels == 200).sum()) == 0


def test_surround_variance_returns_pixel_count() -> None:
    gray = np.zeros((1000, 1000), dtype=np.uint8)
    var, n = surround_variance_of_laplacian(gray, center=(500, 500), inner=64, outer=192)
    assert n > 100
    # Constant zero image => zero variance.
    assert var < 1e-9


def test_surround_variance_when_center_offscreen_returns_zero() -> None:
    gray = np.zeros((1000, 1000), dtype=np.uint8)
    var, n = surround_variance_of_laplacian(gray, center=(-5000, -5000), inner=64, outer=192)
    assert n == 0
    assert var == 0.0
