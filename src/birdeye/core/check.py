"""`check_focus` — top-level orchestrator.

Steps (fail-fast ordering per issue 8a):
1. Read EXIF -> dict. (cheap; surfaces ``ExifToolMissingError`` immediately)
2. Extract AF point via vendor adapter.
3. If no AF point: return `verdict="no_af_data"` with EXIF-derived metadata
   (no RAW decode necessary).
4. Decode RAW -> RGB uint8.
5. Compute eye / surround / global-p95 sharpness, focus score, verdict,
   confidence; populate `FocusResult`.

All boundary-level errors are mapped at the I/O layer (`RawDecodeError`,
`ExifToolMissingError`, `UnsupportedCameraError`); this function trusts its
own numpy types internally.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..af.adapter import extract_af_point
from ..af.types import AFPoint
from ..config import Config
from ..io.exif import read_exif
from ..io.raw import decode_raw
from ..metrics import sharpness as sharp
from .result import FocusResult
from .verdict import (
    classify_confidence,
    classify_verdict,
    focus_score,
)

log = logging.getLogger(__name__)


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 -> grayscale uint8. OpenCV when available, else
    ITU-R BT.601 luma fallback (kept dependency-light for unit tests)."""
    try:
        import cv2
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    except ImportError:
        r = rgb[..., 0].astype(np.float32)
        g = rgb[..., 1].astype(np.float32)
        b = rgb[..., 2].astype(np.float32)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        return np.clip(gray, 0, 255).astype(np.uint8)


def _exif_str(exif: dict[str, Any], *keys: str) -> str | None:
    for k in keys:
        v = exif.get(k)
        if v is None or v == "":
            continue
        return str(v)
    return None


def _exif_float(exif: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        v = exif.get(k)
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _exif_int(exif: dict[str, Any], *keys: str) -> int | None:
    for k in keys:
        v = exif.get(k)
        if v is None:
            continue
        try:
            return int(float(v))
        except (TypeError, ValueError):
            continue
    return None


def _camera_string(exif: dict[str, Any]) -> str | None:
    make = _exif_str(exif, "Make")
    model = _exif_str(exif, "Model")
    if make and model:
        # Avoid redundant "Canon Canon EOS R5" if make already prefixes model.
        if model.lower().startswith(make.lower()):
            return model
        return f"{make} {model}"
    return model or make


def _scale_af_to_image(
    af: AFPoint, image_h: int, image_w: int
) -> tuple[int, int]:
    """Translate AF coords from the adapter's reference frame to the decoded
    image's resolution. Round, then clip."""
    if af.frame_w <= 0 or af.frame_h <= 0:
        return af.x, af.y
    if af.frame_w == image_w and af.frame_h == image_h:
        return af.x, af.y
    sx = image_w / af.frame_w
    sy = image_h / af.frame_h
    return int(round(af.x * sx)), int(round(af.y * sy))


def _build_no_af_result(
    path: Path, exif: dict[str, Any], notes: list[str]
) -> FocusResult:
    return FocusResult(
        file=str(path.resolve()),
        verdict="no_af_data",
        focus_score=None,
        confidence="low",
        eye_location=None,
        af_source="unknown",
        sharpness_eye=None,
        sharpness_surround=None,
        sharpness_global_p95=None,
        tenengrad_eye=None,
        camera=_camera_string(exif),
        lens=_exif_str(exif, "LensModel", "Lens", "LensID"),
        aperture=_exif_float(exif, "FNumber", "ApertureValue"),
        shutter=_exif_str(exif, "ExposureTime", "ShutterSpeedValue"),
        iso=_exif_int(exif, "ISO", "ISOSpeed", "ISOSpeedRatings"),
        notes=notes,
    )


def check_focus(path: Path, cfg: Config) -> FocusResult:
    """Run the Phase 1 focus check on a single RAW file.

    Pipeline ordering (issue 8a): we read EXIF *before* decoding the RAW.
    EXIF is cheap and fails fast (e.g. missing exiftool binary -> exit 4);
    RAW decode is the expensive step. Reordering means a user with a
    broken exiftool install no longer waits ~10s for an inevitable failure.
    """
    path = Path(path)
    notes: list[str] = []

    if cfg.af_trust == "cross-check":
        notes.append(
            "af_trust=cross-check requested; degraded to trust "
            "(no detector in phase 1)"
        )

    # Cheap fail-fast: EXIF first.
    exif = read_exif(path)
    af = extract_af_point(exif)

    # Expensive: decode the RAW. We always need pixel data — even for the
    # no-AF branch we still want to populate the camera/lens/etc metadata
    # which is already in `exif`. So if there's no AF point we can skip
    # decode entirely.
    if af is None:
        return _build_no_af_result(path, exif, notes)

    decoded = decode_raw(path)
    rgb = decoded.rgb
    h, w = rgb.shape[:2]

    if h < 512 or w < 512:
        notes.append("image unusually small for a RAW; results may be unreliable")

    eye_x, eye_y = _scale_af_to_image(af, image_h=h, image_w=w)
    orig_x, orig_y = eye_x, eye_y
    eye_x_c = int(np.clip(eye_x, 0, w - 1))
    eye_y_c = int(np.clip(eye_y, 0, h - 1))
    if (eye_x_c, eye_y_c) != (orig_x, orig_y):
        notes.append(
            f"af point clipped from ({orig_x},{orig_y}) to ({eye_x_c},{eye_y_c})"
        )
    af_xy = (eye_x_c, eye_y_c)

    gray = _to_gray(rgb)

    # Search around the AF point for the sharpest local peak.
    if cfg.search_radius > 0:
        peak_xy, _peak_vol = sharp.find_sharpest_peak(
            gray, af_xy, cfg.search_radius, cfg.crop_radius,
        )
        if peak_xy != af_xy:
            notes.append(
                f"peak search shifted from af=({af_xy[0]},{af_xy[1]}) "
                f"to ({peak_xy[0]},{peak_xy[1]})"
            )
        eye_xy = peak_xy
    else:
        eye_xy = af_xy

    eye_crop = sharp.crop_eye(gray, eye_xy, cfg.crop_radius)
    sharpness_eye = sharp.variance_of_laplacian(eye_crop)
    tenengrad_eye = sharp.tenengrad(eye_crop)

    surround_var, n_surround = sharp.surround_variance_of_laplacian(
        gray, eye_xy, cfg.surround_inner, cfg.surround_outer
    )

    global_p95 = sharp.global_p95_sharpness(
        gray,
        tile=64,
        exclude_center=eye_xy,
        exclude_half_side=int(round(1.5 * cfg.crop_radius)),
    )

    # Surround underdetermined: substitute global_p95 *only for the score
    # computation*. Keep ``sharpness_surround`` reporting the raw measured
    # value (or 0.0 if no pixels), and set a flag so confidence classification
    # can exclude this measurement from the "all three < 5.0 -> low" rule —
    # criterion 22 requires three *independent* signals.
    surround_substituted = n_surround < 100
    score_surround = global_p95 if surround_substituted else surround_var
    if surround_substituted:
        notes.append("surround underdetermined; substituted global p95")

    score = focus_score(sharpness_eye, score_surround, global_p95)
    verdict = classify_verdict(
        score,
        threshold_perfect=cfg.threshold_perfect,
        threshold_good=cfg.threshold_good,
        threshold_soft=cfg.threshold_soft,
    )
    # When the surround was substituted, exclude it from the low-signal
    # check so we still require three independent measurements to flip to
    # ``confidence="low"``.
    confidence = classify_confidence(
        score,
        af.source,
        sharpness_eye,
        None if surround_substituted else surround_var,
        global_p95,
        threshold_perfect=cfg.threshold_perfect,
        threshold_good=cfg.threshold_good,
        threshold_soft=cfg.threshold_soft,
    )

    return FocusResult(
        file=str(path.resolve()),
        verdict=verdict,
        focus_score=float(score),
        confidence=confidence,
        eye_location=eye_xy,
        af_source=af.source,
        sharpness_eye=float(sharpness_eye),
        sharpness_surround=float(surround_var),
        sharpness_global_p95=float(global_p95),
        tenengrad_eye=float(tenengrad_eye),
        camera=_camera_string(exif),
        lens=_exif_str(exif, "LensModel", "Lens", "LensID"),
        aperture=_exif_float(exif, "FNumber", "ApertureValue"),
        shutter=_exif_str(exif, "ExposureTime", "ShutterSpeedValue"),
        iso=_exif_int(exif, "ISO", "ISOSpeed", "ISOSpeedRatings"),
        notes=notes,
        surround_substituted=surround_substituted,
    )
