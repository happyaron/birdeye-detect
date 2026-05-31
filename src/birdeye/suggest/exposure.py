"""Exposure-suggestion heuristics.

Pure NumPy. Three independent triggers (any may fire):

1. Highlight clipping fraction > ``cfg.suggest_clip_frac``.
2. Eye-region mean luminance in the bottom decile of per-tile luminance.
3. Frame mean normalized luminance below ``cfg.suggest_lum_low`` or above
   ``cfg.suggest_lum_high``.

Luminance is ITU-R BT.601 luma on uint8 RGB, scaled to [0, 1].
"""

from __future__ import annotations

import numpy as np

from ..config import Config


def _luma(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma -> float32 in [0, 1]."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _clip_fraction(rgb: np.ndarray) -> float:
    """Fraction of pixels with R>=254 AND G>=254 AND B>=254 (uint8 RGB)."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return 0.0
    mask = (rgb[..., 0] >= 254) & (rgb[..., 1] >= 254) & (rgb[..., 2] >= 254)
    return float(mask.mean())


def _tile_means(luma: np.ndarray, tile: int = 64) -> np.ndarray:
    """Mean luma per non-overlapping tile. Returns a flat array; small images
    fall back to a single tile."""
    h, w = luma.shape
    if h < tile or w < tile:
        return np.array([float(luma.mean())], dtype=np.float32)
    nh = h // tile
    nw = w // tile
    cropped = luma[: nh * tile, : nw * tile]
    reshaped = cropped.reshape(nh, tile, nw, tile)
    return reshaped.mean(axis=(1, 3)).reshape(-1)


def _eye_region_luma(
    luma: np.ndarray, eye_xy: tuple[int, int] | None, crop_radius: int
) -> float | None:
    if eye_xy is None:
        return None
    h, w = luma.shape
    ex, ey = eye_xy
    r = max(1, crop_radius)
    x0 = max(0, ex - r)
    y0 = max(0, ey - r)
    x1 = min(w, ex + r + 1)
    y1 = min(h, ey + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return float(luma[y0:y1, x0:x1].mean())


def exposure_suggestions(
    rgb: np.ndarray,
    eye_xy: tuple[int, int] | None,
    cfg: Config,
) -> list[str]:
    """Produce zero or more exposure-related suggestion strings."""
    if rgb is None or rgb.size == 0:
        return []
    suggestions: list[str] = []

    clip_frac = _clip_fraction(rgb)
    if clip_frac > cfg.suggest_clip_frac:
        pct = round(100.0 * clip_frac, 1)
        suggestions.append(f"exposure clipped {pct}% of highlights")

    luma = _luma(rgb)
    mean_luma = float(luma.mean())

    eye_lum = _eye_region_luma(luma, eye_xy, cfg.crop_radius)
    if eye_lum is not None:
        tiles = _tile_means(luma, tile=64)
        if tiles.size >= 10:
            p10 = float(np.percentile(tiles, 10))
            if eye_lum <= p10:
                suggestions.append("eye is underlit relative to frame; +EV may help")

    if mean_luma < cfg.suggest_lum_low:
        suggestions.append("frame underexposed — consider +EV")
    elif mean_luma > cfg.suggest_lum_high:
        suggestions.append("frame overexposed — consider -EV")

    return suggestions
