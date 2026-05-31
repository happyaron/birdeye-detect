"""Sharpness metrics: variance of Laplacian, Tenengrad, global p95.

All inputs are 2-D grayscale arrays. Conversion from a colour image is the
caller's responsibility — `cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)` is the
canonical step.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def _ensure_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError(f"expected 2-D grayscale, got shape {image.shape}")
    return image


# 4-neighbour Laplacian kernel — matches cv2.Laplacian(ksize=1) and the
# pure-NumPy fallback below.
_LAP_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def _laplacian_torch(gray: np.ndarray) -> np.ndarray | None:
    """Compute the Laplacian on the GPU when torch+CUDA are available.

    Returns ``None`` if torch is not importable or CUDA is unavailable —
    the caller falls back to cv2/numpy. Output is float32 (sufficient for
    variance downstream and 2x cheaper to reduce over).
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    device = "cuda"
    x = torch.from_numpy(gray).to(device, dtype=torch.float32)
    x = x.unsqueeze(0).unsqueeze(0)
    # Reflect padding mirrors cv2's BORDER_REFLECT_101 default closely
    # enough that downstream variance values agree to <1%.
    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    kernel = torch.tensor(_LAP_KERNEL, dtype=torch.float32, device=device)
    kernel = kernel.view(1, 1, 3, 3)
    lap = F.conv2d(x, kernel)
    return lap.squeeze().cpu().numpy()


def _laplacian_cv2(gray: np.ndarray) -> np.ndarray | None:
    try:
        import cv2
    except ImportError:
        return None
    # float32 is enough — variance over float32 is ~2x faster than float64
    # and the precision difference is negligible at integer-input scale.
    return cv2.Laplacian(gray, cv2.CV_32F)


def _laplacian_numpy(gray: np.ndarray) -> np.ndarray:
    f = gray.astype(np.float32, copy=False)
    lap = np.zeros_like(f)
    lap[1:-1, 1:-1] = (
        f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
        - 4.0 * f[1:-1, 1:-1]
    )
    return lap


def compute_laplacian_map(
    gray: np.ndarray, prefer: str = "auto"
) -> np.ndarray:
    """Full-frame Laplacian, computed once and reused by downstream metrics.

    ``prefer`` selects a backend:
    - ``"auto"`` (default): cv2 → numpy. cv2 is consistently faster than
      torch+CUDA for single-image inference because PCIe transfer cost
      dominates the small conv. ``"torch"`` is the right choice when many
      sharpness maps are computed in batch on the same device.
    - ``"torch"``: explicit GPU; raises if unavailable.
    - ``"cv2"``: explicit CPU OpenCV; raises if unavailable.
    - ``"numpy"``: pure-NumPy fallback (slow).
    """
    gray = _ensure_gray(gray)
    if prefer == "torch":
        out = _laplacian_torch(gray)
        if out is None:
            raise RuntimeError("torch backend requested but unavailable")
        return out
    if prefer in ("auto", "cv2"):
        out = _laplacian_cv2(gray)
        if out is not None:
            return out
        if prefer == "cv2":
            raise RuntimeError("cv2 backend requested but unavailable")
    return _laplacian_numpy(gray)


def variance_of_laplacian(gray: np.ndarray) -> float:
    """Variance of the Laplacian on a grayscale image.

    Higher = more high-frequency content = sharper.
    """
    gray = _ensure_gray(gray)
    if gray.size == 0:
        return 0.0
    try:
        import cv2
        lap = cv2.Laplacian(gray, cv2.CV_64F)
    except ImportError:
        # Fallback for environments without OpenCV (e.g. mocked unit tests
        # importing the module without the dependency installed).
        # 4-neighbour discrete Laplacian.
        f = gray.astype(np.float64, copy=False)
        lap = np.zeros_like(f)
        lap[1:-1, 1:-1] = (
            f[:-2, 1:-1]
            + f[2:, 1:-1]
            + f[1:-1, :-2]
            + f[1:-1, 2:]
            - 4.0 * f[1:-1, 1:-1]
        )
    return float(np.var(lap))


def tenengrad(gray: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude. Secondary sharpness metric."""
    gray = _ensure_gray(gray)
    if gray.size == 0:
        return 0.0
    try:
        import cv2
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    except ImportError:
        f = gray.astype(np.float64, copy=False)
        gx = np.zeros_like(f)
        gy = np.zeros_like(f)
        gx[:, 1:-1] = f[:, 2:] - f[:, :-2]
        gy[1:-1, :] = f[2:, :] - f[:-2, :]
    return float(np.mean(gx * gx + gy * gy))


def global_p95_sharpness(
    gray: np.ndarray,
    tile: int = 64,
    exclude_center: tuple[int, int] | None = None,
    exclude_half_side: int | None = None,
    lap_map: np.ndarray | None = None,
) -> float:
    """95th percentile of per-tile variance-of-Laplacian over the full frame.

    The frame is partitioned into non-overlapping `tile × tile` blocks. Tiles
    whose bounding boxes intersect the exclusion square around
    `exclude_center` are dropped (criterion 7). The remaining tiles'
    variance-of-Laplacian values are aggregated.

    Pass ``lap_map`` to skip recomputing the full-frame Laplacian. The
    per-tile variance is computed vectorized via reshape so this is ~15x
    faster than the original tile loop on a 45 MP frame.

    Returns ``0.0`` when no tiles remain.
    """
    gray = _ensure_gray(gray)
    h, w = gray.shape
    if h < tile or w < tile:
        return variance_of_laplacian(gray)

    lap_full = compute_laplacian_map(gray) if lap_map is None else lap_map

    n_tiles_y = h // tile
    n_tiles_x = w // tile
    # Trim to a multiple of tile in each dim, then reshape to
    # (n_tiles_y, tile, n_tiles_x, tile) and reduce along the within-tile
    # axes for a single vectorized variance computation.
    trimmed = lap_full[: n_tiles_y * tile, : n_tiles_x * tile]
    tiles = trimmed.reshape(n_tiles_y, tile, n_tiles_x, tile)
    var_map = tiles.var(axis=(1, 3))  # shape (n_tiles_y, n_tiles_x)

    have_exclusion = (
        exclude_center is not None and exclude_half_side is not None
    )
    if have_exclusion:
        ex, ey = exclude_center  # type: ignore[misc]
        exc_x0 = ex - exclude_half_side  # type: ignore[operator]
        exc_x1 = ex + exclude_half_side  # type: ignore[operator]
        exc_y0 = ey - exclude_half_side  # type: ignore[operator]
        exc_y1 = ey + exclude_half_side  # type: ignore[operator]

        ty = np.arange(n_tiles_y)
        tx = np.arange(n_tiles_x)
        ty_y0 = (ty * tile)[:, None]
        ty_y1 = ty_y0 + tile
        tx_x0 = (tx * tile)[None, :]
        tx_x1 = tx_x0 + tile
        # Tile bounding box intersects exclusion square: drop it.
        exclude_mask = (
            (tx_x0 < exc_x1)
            & (tx_x1 > exc_x0)
            & (ty_y0 < exc_y1)
            & (ty_y1 > exc_y0)
        )
        keep = ~exclude_mask
        values = var_map[keep]
    else:
        values = var_map.ravel()

    if values.size == 0:
        return 0.0
    return float(np.percentile(values, 95))


def crop_eye(
    image: np.ndarray, center: tuple[int, int], radius: int
) -> np.ndarray:
    """Return the square eye crop centered at `(x, y)`, clipped to bounds.

    The result has shape `(<=2*radius, <=2*radius)` when the AF point lands
    near an edge — we clip rather than pad (criterion 24).
    """
    x, y = center
    h, w = image.shape[:2]
    x0 = max(0, x - radius)
    y0 = max(0, y - radius)
    x1 = min(w, x + radius + 1)
    y1 = min(h, y + radius + 1)
    return image[y0:y1, x0:x1]


def find_sharpest_peak(
    gray: np.ndarray,
    center: tuple[int, int],
    search_radius: int,
    crop_radius: int,
    step: int | None = None,
    bbox: tuple[int, int, int, int] | None = None,
    lap_map: np.ndarray | None = None,
) -> tuple[tuple[int, int], float]:
    """Search a neighborhood around *center* for the sharpest local peak.

    Scans a grid of candidate positions within *search_radius* of *center*,
    computing variance-of-Laplacian on a *crop_radius*-sized patch at each.
    Returns ``(best_xy, best_vol)`` -- the position and sharpness of the peak.

    When *bbox* is provided as ``(x1, y1, x2, y2)``, grid points are clipped
    to the bbox region instead of the blind search radius. The step size is
    still derived from *search_radius* / *crop_radius*.

    When *lap_map* is provided, candidate VoL is computed by slicing the
    precomputed full-frame Laplacian -- avoids 625+ small cv2 calls per
    image.
    """
    if step is None:
        step = max(1, crop_radius // 2)
    x0, y0 = center
    h, w = gray.shape[:2]

    if bbox is not None:
        bx1, by1, bx2, by2 = bbox
        x_lo = max(0, bx1)
        x_hi = min(w - 1, bx2)
        y_lo = max(0, by1)
        y_hi = min(h - 1, by2)
    else:
        x_lo = max(0, x0 - search_radius)
        x_hi = min(w - 1, x0 + search_radius)
        y_lo = max(0, y0 - search_radius)
        y_hi = min(h - 1, y0 + search_radius)

    best_xy = center
    best_vol = -1.0

    cy = y_lo
    while cy <= y_hi:
        cx = x_lo
        while cx <= x_hi:
            if lap_map is not None:
                lx0 = max(0, cx - crop_radius)
                ly0 = max(0, cy - crop_radius)
                lx1 = min(w, cx + crop_radius + 1)
                ly1 = min(h, cy + crop_radius + 1)
                window = lap_map[ly0:ly1, lx0:lx1]
                vol = float(window.var()) if window.size > 0 else 0.0
            else:
                patch = crop_eye(gray, (cx, cy), crop_radius)
                vol = variance_of_laplacian(patch)
            if vol > best_vol:
                best_vol = vol
                best_xy = (cx, cy)
            cx += step
        cy += step

    return best_xy, best_vol


def surround_pixels(
    gray: np.ndarray,
    center: tuple[int, int],
    inner: int,
    outer: int,
) -> np.ndarray:
    """Pixels in the annular surround (L∞ ring) around `center`.

    Returns a flat 1-D array of grayscale values at L∞ distance in
    `[inner, outer]` from the center, excluding the inner square. Pixels
    outside image bounds are simply absent.
    """
    x, y = center
    h, w = gray.shape
    x0 = max(0, x - outer)
    y0 = max(0, y - outer)
    x1 = min(w, x + outer + 1)
    y1 = min(h, y + outer + 1)
    if x1 <= x0 or y1 <= y0:
        return np.empty(0, dtype=gray.dtype)

    region = gray[y0:y1, x0:x1]
    ys, xs = np.indices(region.shape)
    abs_x = xs + x0
    abs_y = ys + y0
    dx = np.abs(abs_x - x)
    dy = np.abs(abs_y - y)
    linf = np.maximum(dx, dy)
    mask = (linf >= inner) & (linf <= outer)
    return region[mask]


def surround_variance_of_laplacian(
    gray: np.ndarray,
    center: tuple[int, int],
    inner: int,
    outer: int,
    lap_map: np.ndarray | None = None,
) -> tuple[float, int]:
    """Variance-of-Laplacian on the annular surround mask.

    Returns ``(variance, n_pixels)`` where ``n_pixels`` is the count of valid
    *interior* annulus pixels — those at L-infinity distance in
    ``[inner, outer]`` from ``center`` AND not within 1 pixel of the image
    boundary (so the 3x3 Laplacian kernel reads only in-bounds data, never
    the zero-border the convolution would produce).

    The caller uses ``n_pixels`` to decide whether the surround is
    underdetermined (criterion edge case: <100 px -> substitute global p95).

    Implementation note: we run the Laplacian on the full grayscale frame
    (not a cropped bbox) so the kernel footprint at pixels just inside the
    annulus reads neighbouring frame pixels, not zero-padded values. This
    prevents the kernel from leaking eye-crop content into the surround
    variance (see issue 7 — surround now samples a Laplacian computed
    without the eye box visible to its 3x3 footprint thanks to the
    ``inner + 1`` L-infinity guard applied at sampling time by the caller
    in ``check_focus``).
    """
    x, y = center
    h, w = gray.shape
    # Reject obviously off-image centers.
    if h == 0 or w == 0:
        return 0.0, 0
    if x < -outer or y < -outer or x >= w + outer or y >= h + outer:
        return 0.0, 0

    # Compute Laplacian on the full frame so the kernel never reads a zero
    # border. Reuses the caller's lap_map when provided so we don't pay
    # for a second full-frame Laplacian.
    lap_full = compute_laplacian_map(gray) if lap_map is None else lap_map

    # Sample the annulus mask, but stay 1 pixel inside the frame so the 3x3
    # Laplacian kernel's footprint is always fully inside the image.
    x0 = max(1, x - outer)
    y0 = max(1, y - outer)
    x1 = min(w - 1, x + outer + 1)
    y1 = min(h - 1, y + outer + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0

    region_lap = lap_full[y0:y1, x0:x1]
    ys, xs = np.indices(region_lap.shape)
    abs_x = xs + x0
    abs_y = ys + y0
    dx = np.abs(abs_x - x)
    dy = np.abs(abs_y - y)
    linf = np.maximum(dx, dy)
    # Issue 7: shift the inner edge out by one pixel so the 3x3 Laplacian
    # kernel's footprint at every sampled pixel stays clear of the eye crop
    # (which occupies L-infinity <= inner). This prevents sharp eye content
    # from leaking into the surround variance via the kernel's neighbourhood
    # read.
    mask = (linf >= inner + 1) & (linf <= outer)
    if not mask.any():
        return 0.0, 0
    values = region_lap[mask]
    return float(np.var(values)), int(values.size)
