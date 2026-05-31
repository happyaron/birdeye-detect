"""Exposure-suggestion heuristics.

Pure NumPy. Three independent triggers (any may fire):

1. Highlight clipping fraction > ``cfg.suggest_clip_frac``.
2. Eye-region mean luminance in the bottom decile of per-tile luminance.
3. Frame mean normalized luminance below ``cfg.suggest_lum_low`` or above
   ``cfg.suggest_lum_high``.

Luminance is taken from a precomputed BT.601 grayscale (uint8) when the
caller has one — cv2.cvtColor with COLOR_RGB2GRAY already does BT.601 luma.
This avoids a redundant full-frame float conversion of the RGB array.
"""

from __future__ import annotations

import numpy as np

from ..config import Config


def _clip_fraction(rgb: np.ndarray) -> float:
    """Fraction of pixels with R>=254 AND G>=254 AND B>=254 (uint8 RGB).

    Sampled on a coarse stride to keep cost bounded on 45 MP frames. Clip
    fraction is a percentage statistic and converges to the true value with
    <0.1 pp error from a ~1 M-pixel sample.
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return 0.0
    h, w = rgb.shape[:2]
    # Target ~1 M sampled pixels. For an 8192x5463 frame that's stride 7.
    target_samples = 1_000_000
    stride = max(1, int((h * w / target_samples) ** 0.5))
    sub = rgb[::stride, ::stride]
    mask = (
        (sub[..., 0] >= 254)
        & (sub[..., 1] >= 254)
        & (sub[..., 2] >= 254)
    )
    return float(mask.mean())


def _tile_means_uint8(gray: np.ndarray, tile: int = 64) -> np.ndarray:
    """Mean per non-overlapping tile of a uint8 gray frame. Returns float32
    means in raw [0, 255] units (caller normalizes to [0, 1] once).
    """
    h, w = gray.shape
    if h < tile or w < tile:
        return np.array([float(gray.mean())], dtype=np.float32)
    nh = h // tile
    nw = w // tile
    cropped = gray[: nh * tile, : nw * tile]
    # uint8 mean is computed in float32 internally and only requires one
    # reduction pass — no upfront full-frame float32 copy.
    return (
        cropped.reshape(nh, tile, nw, tile)
        .mean(axis=(1, 3), dtype=np.float32)
        .reshape(-1)
    )


def _eye_region_mean_uint8(
    gray: np.ndarray, eye_xy: tuple[int, int] | None, crop_radius: int
) -> float | None:
    if eye_xy is None:
        return None
    h, w = gray.shape
    ex, ey = eye_xy
    r = max(1, crop_radius)
    x0 = max(0, ex - r)
    y0 = max(0, ey - r)
    x1 = min(w, ex + r + 1)
    y1 = min(h, ey + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return float(gray[y0:y1, x0:x1].mean())


def exposure_suggestions(
    rgb: np.ndarray,
    eye_xy: tuple[int, int] | None,
    cfg: Config,
    gray: np.ndarray | None = None,
) -> list[str]:
    """Produce zero or more exposure-related suggestion strings.

    When *gray* (the precomputed BT.601 luma uint8 frame from
    ``cv2.cvtColor(rgb, COLOR_RGB2GRAY)``) is provided the heuristics avoid
    a full-frame RGB→float conversion — saves ~300 ms per 45 MP image.
    """
    if rgb is None or rgb.size == 0:
        return []
    suggestions: list[str] = []

    clip_frac = _clip_fraction(rgb)
    if clip_frac > cfg.suggest_clip_frac:
        pct = round(100.0 * clip_frac, 1)
        suggestions.append(f"exposure clipped {pct}% of highlights")

    if gray is None:
        # Fallback for callers that don't pass gray — computes BT.601 luma
        # from RGB. Equivalent to the original implementation.
        r = rgb[..., 0].astype(np.float32)
        g = rgb[..., 1].astype(np.float32)
        b = rgb[..., 2].astype(np.float32)
        luma_u8 = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
    else:
        luma_u8 = gray

    mean_luma_norm = float(luma_u8.mean()) / 255.0

    eye_mean_u8 = _eye_region_mean_uint8(luma_u8, eye_xy, cfg.crop_radius)
    if eye_mean_u8 is not None:
        tiles_u8 = _tile_means_uint8(luma_u8, tile=64)
        if tiles_u8.size >= 10:
            p10_u8 = float(np.percentile(tiles_u8, 10))
            if eye_mean_u8 <= p10_u8:
                suggestions.append("eye is underlit relative to frame; +EV may help")

    if mean_luma_norm < cfg.suggest_lum_low:
        suggestions.append("frame underexposed — consider +EV")
    elif mean_luma_norm > cfg.suggest_lum_high:
        suggestions.append("frame overexposed — consider -EV")

    return suggestions
