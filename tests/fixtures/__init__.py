"""Synthetic NumPy fixtures for unit tests.

No `.CR3` / `.ARW` binaries are committed; we synthesize images that exercise
the same code paths as real RAW frames.
"""

from __future__ import annotations

import numpy as np


def synth_sharp_at(
    h: int = 1000,
    w: int = 1000,
    center: tuple[int, int] = (500, 500),
    patch: int = 256,
    sigma: float = 4.0,
    seed: int = 0,
) -> np.ndarray:
    """Return an RGB uint8 image: blurry background with a sharp noise patch.

    The patch is square, side `patch`, centred on `center`. The rest is the
    same noise field then Gaussian-blurred with `sigma`. Use this to test
    "sharp at AF -> perfect" (criterion 1) and "sharp elsewhere -> missed"
    (criterion 2) with different `center` values.
    """
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(h, w), dtype=np.uint8)

    try:
        import cv2
        # OpenCV expects (sigmaX, sigmaY); ksize=0 -> derived from sigma.
        blurred = cv2.GaussianBlur(noise, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    except ImportError:  # cheap fallback that still produces "blurry" pixels
        blurred = _box_blur(noise, radius=max(1, int(round(sigma * 2))))

    out = blurred.copy()
    cx, cy = center
    x0 = max(0, cx - patch // 2)
    y0 = max(0, cy - patch // 2)
    x1 = min(w, cx + patch // 2)
    y1 = min(h, cy + patch // 2)
    out[y0:y1, x0:x1] = noise[y0:y1, x0:x1]
    rgb = np.stack([out, out, out], axis=-1)
    return rgb.astype(np.uint8)


def synth_uniform(h: int = 1000, w: int = 1000, value: int = 128) -> np.ndarray:
    """Constant-grey RGB uint8 image — exercises criterion 4."""
    plane = np.full((h, w), value, dtype=np.uint8)
    return np.stack([plane, plane, plane], axis=-1)


def synth_noise_patch(side: int = 64, seed: int = 0) -> np.ndarray:
    """Uniform-random uint8 grayscale patch — exercises criterion 5."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(side, side), dtype=np.uint8)


def synth_step_edge(side: int = 64) -> np.ndarray:
    """Left-half black, right-half white grayscale patch — criterion 6."""
    out = np.zeros((side, side), dtype=np.uint8)
    out[:, side // 2 :] = 255
    return out


def _box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    """Trivial separable box blur for the OpenCV-less fallback path."""
    if radius <= 0:
        return arr.copy()
    cum = arr.astype(np.float32, copy=False)
    kernel = 2 * radius + 1
    # Vertical pass
    padded = np.pad(cum, ((radius, radius), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0)
    vsum = csum[kernel:, :] - csum[:-kernel, :]
    cum = vsum / kernel
    # Horizontal pass
    padded = np.pad(cum, ((0, 0), (radius, radius)), mode="edge")
    csum = np.cumsum(padded, axis=1)
    hsum = csum[:, kernel:] - csum[:, :-kernel]
    return np.clip(hsum / kernel, 0, 255).astype(np.uint8)
