"""`check_focus` — top-level orchestrator.

Steps (fail-fast ordering per issue 8a):
1. Read EXIF -> dict. (cheap; surfaces ``ExifToolMissingError`` immediately)
2. Extract AF point via vendor adapter.
3. If no AF point AND strategy is af-first: return `verdict="no_af_data"`
   with EXIF-derived metadata (no RAW decode necessary).
4. Decode RAW -> RGB uint8.
5. Optionally run YOLO bird detection (Phase 2).
6. Combine AF + detection via eye_localizer -> final eye coordinate.
7. Compute eye / surround / global-p95 sharpness, focus score, verdict,
   confidence; populate `FocusResult`.

All boundary-level errors are mapped at the I/O layer (`RawDecodeError`,
`ExifToolMissingError`, `UnsupportedCameraError`); this function trusts its
own numpy types internally.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
    path: Path,
    exif: dict[str, Any],
    notes: list[str],
    verdict: str = "no_af_data",
) -> FocusResult:
    return FocusResult(
        file=str(path.resolve()),
        verdict=verdict,  # type: ignore[arg-type]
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


def build_triage_skipped_result(
    path: Path,
    exif: dict[str, Any],
    triage_max_conf: float,
    triage_conf_threshold: float,
) -> FocusResult:
    """Construct a FocusResult for a file the triage path short-circuited.

    Sets verdict="no_detection", focus_score=None, confidence="low". Populates
    lens/aperture/shutter/iso from EXIF so the audit columns are honest for
    triage-skipped rows. ``triage_skipped`` is the only place in the codebase
    that flips this flag to True.
    """
    note = (
        f"triage skipped (max_conf={triage_max_conf:.3f} "
        f"< {triage_conf_threshold:.3f})"
    )
    result = FocusResult(
        file=str(path.resolve()),
        verdict="no_detection",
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
        notes=[note],
        triage_skipped=True,
    )
    return result


def _run_detection(
    rgb: np.ndarray,
    cfg: Config,
    notes: list[str],
    af_center: tuple[int, int] | None = None,
    detector: Any = None,
) -> list:
    """Try to run bird detection. Returns list of Detection or empty list.

    When *af_center* is provided, crops around that point before running
    YOLO so small/distant birds get a much higher effective resolution.
    Falls back to full-frame detection when no AF data is available.

    When *detector* is supplied (batch mode), reuse it; otherwise construct
    one per call (single-image mode).
    """
    from ..detect.bird_detector import BirdDetector, ml_available

    if not ml_available():
        return []

    if detector is None:
        from ..detect.device import resolve_device

        try:
            dev = resolve_device(cfg.device)
        except Exception:
            from ..detect.device import DeviceConfig
            dev = DeviceConfig(device="cpu", half=False)

        if dev.gpu_name:
            log.info("detection device: %s (half=%s)", dev.gpu_name, dev.half)

        try:
            detector = BirdDetector(
                model=cfg.model, device=dev.device, imgsz=cfg.imgsz,
                conf=cfg.conf, half=dev.half,
            )
        except Exception as exc:
            log.warning("model load failed: %s", exc)
            notes.append("model load failed; falling back to af-first")
            return []

    try:
        if af_center is not None:
            dets = detector.detect_around(
                rgb, af_center, crop_half=cfg.detection_crop,
            )
            if dets:
                notes.append(
                    f"detection ran on {2*cfg.detection_crop}px crop "
                    f"around af ({af_center[0]},{af_center[1]})"
                )
                return dets
            # Crop missed — try full frame as fallback.
            notes.append("crop detection missed; retrying full frame")

        return detector.detect(rgb)
    except Exception as exc:
        log.warning("model inference failed: %s", exc)
        notes.append("model inference failed; falling back to af-first")
        return []


def check_focus(
    path: Path, cfg: Config, *, detector: Any = None
) -> FocusResult:
    """Run the focus check on a single RAW file.

    Pipeline ordering (issue 8a): we read EXIF *before* decoding the RAW.
    EXIF is cheap and fails fast (e.g. missing exiftool binary -> exit 4);
    RAW decode is the expensive step. Reordering means a user with a
    broken exiftool install no longer waits ~10s for an inevitable failure.

    ``detector`` is an optional pre-built ``BirdDetector`` instance. When the
    batch pipeline calls ``check_focus`` it passes a single shared detector so
    the YOLO model is loaded exactly once per run. Single-image callers leave
    it None and one is built on demand.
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

    # Determine effective strategy: if ML is required but not available,
    # fall back to af-first.
    strategy = cfg.strategy
    needs_detector = strategy in ("hybrid", "detector-always")

    if needs_detector:
        from ..detect.bird_detector import ml_available
        if not ml_available():
            notes.append("ml extra not installed; falling back to af-first")
            strategy = "af-first"
            needs_detector = False

    # For af-first without AF data, skip RAW decode (Phase 1 optimization).
    if strategy == "af-first" and af is None:
        return _build_no_af_result(path, exif, notes)

    # For hybrid/detector-always without AF, we still need to decode for
    # detection. For af-first with AF, we need pixels for sharpness.
    decoded = decode_raw(path)
    return _check_focus_with_payload(
        path,
        rgb=decoded.rgb,
        exif=exif,
        cfg=cfg,
        af=af,
        notes=notes,
        strategy=strategy,
        needs_detector=needs_detector,
        detector=detector,
    )


@dataclass
class PrecomputedDetection:
    """Output of `precompute_detections`: everything the main thread
    produces before handing the per-image work off to a sharpness thread.

    Carries the strategy decision (which may differ from ``cfg.strategy``
    when ML isn't installed and we fell back to af-first), the AF point
    extracted from EXIF, and the YOLO detections themselves. The ``notes``
    accumulated so far are also passed through so the downstream sharpness
    stage can extend them.
    """

    af: AFPoint | None
    detections: list
    strategy: str
    needs_detector: bool
    notes: list[str]
    no_af_data: bool  # True if we should short-circuit to no_af_data verdict


def precompute_detections(
    rgb: np.ndarray,
    exif: dict[str, Any],
    cfg: Config,
    *,
    detector: Any = None,
) -> PrecomputedDetection:
    """Run AF extraction + YOLO detection. Designed for the batch main thread.

    All GPU work (YOLO) happens here, while a downstream worker can run the
    CPU-bound sharpness + writes on a different thread. Returns enough
    context (af, detections, notes) for ``check_focus_with_payload`` to
    finish the per-image pipeline without re-running detection.
    """
    notes: list[str] = []

    if cfg.af_trust == "cross-check":
        notes.append(
            "af_trust=cross-check requested; degraded to trust "
            "(no detector in phase 1)"
        )

    af = extract_af_point(exif)

    strategy = cfg.strategy
    needs_detector = strategy in ("hybrid", "detector-always")
    if needs_detector:
        from ..detect.bird_detector import ml_available
        if not ml_available():
            notes.append("ml extra not installed; falling back to af-first")
            strategy = "af-first"
            needs_detector = False

    if strategy == "af-first" and af is None:
        return PrecomputedDetection(
            af=None, detections=[], strategy=strategy,
            needs_detector=False, notes=notes, no_af_data=True,
        )

    # Scale AF coords so the detector can crop around the right spot.
    h, w = rgb.shape[:2]
    af_center: tuple[int, int] | None = None
    if af is not None:
        eye_x, eye_y = _scale_af_to_image(af, image_h=h, image_w=w)
        eye_x_c = int(np.clip(eye_x, 0, w - 1))
        eye_y_c = int(np.clip(eye_y, 0, h - 1))
        af_center = (eye_x_c, eye_y_c)

    detections: list = []
    if needs_detector:
        detections = _run_detection(
            rgb, cfg, notes, af_center=af_center, detector=detector,
        )
    elif strategy == "af-first" and af is not None:
        from ..detect.bird_detector import ml_available
        if ml_available():
            detections = _run_detection(
                rgb, cfg, notes, af_center=af_center, detector=detector,
            )

    return PrecomputedDetection(
        af=af, detections=detections, strategy=strategy,
        needs_detector=needs_detector, notes=notes, no_af_data=False,
    )


def check_focus_with_payload(
    path: Path,
    rgb: np.ndarray,
    exif: dict[str, Any],
    cfg: Config,
    *,
    detector: Any = None,
    precomputed: PrecomputedDetection | None = None,
) -> FocusResult:
    """Public entry point for the batch pipeline.

    Mirrors ``check_focus`` but accepts an already-decoded ``rgb`` and ``exif``
    so the batch's worker pool can do RAW decode + EXIF read in subprocesses
    without re-importing this module's detection stack.

    When *precomputed* is provided, AF extraction + YOLO are skipped (the
    caller already ran them, typically on a separate thread holding the GPU).
    This lets the batch overlap GPU YOLO on image N with CPU sharpness on
    image N-1.
    """
    path = Path(path)

    if precomputed is None:
        precomputed = precompute_detections(rgb, exif, cfg, detector=detector)

    if precomputed.no_af_data:
        return _build_no_af_result(path, exif, precomputed.notes)

    return _check_focus_with_payload(
        path,
        rgb=rgb,
        exif=exif,
        cfg=cfg,
        af=precomputed.af,
        notes=list(precomputed.notes),
        strategy=precomputed.strategy,
        needs_detector=precomputed.needs_detector,
        detector=detector,
        detections=precomputed.detections,
    )


def _check_focus_with_payload(
    path: Path,
    *,
    rgb: np.ndarray,
    exif: dict[str, Any],
    cfg: Config,
    af: AFPoint | None,
    notes: list[str],
    strategy: str,
    needs_detector: bool,
    detector: Any = None,
    detections: list | None = None,
) -> FocusResult:
    """Run the sharpness + detection + verdict stages on a pre-decoded payload.

    Split out from ``check_focus`` so the batch pipeline can hand in already-
    decoded RGB + EXIF (decoded once in a worker process) plus a shared
    ``BirdDetector`` instance.
    """
    h, w = rgb.shape[:2]

    if h < 512 or w < 512:
        notes.append("image unusually small for a RAW; results may be unreliable")

    gray = _to_gray(rgb)

    # Scale AF coordinates to image space (needed before detection for crop).
    scaled_af = None
    af_center: tuple[int, int] | None = None
    if af is not None:
        eye_x, eye_y = _scale_af_to_image(af, image_h=h, image_w=w)
        orig_x, orig_y = eye_x, eye_y
        eye_x_c = int(np.clip(eye_x, 0, w - 1))
        eye_y_c = int(np.clip(eye_y, 0, h - 1))
        if (eye_x_c, eye_y_c) != (orig_x, orig_y):
            notes.append(
                f"af point clipped from ({orig_x},{orig_y}) "
                f"to ({eye_x_c},{eye_y_c})"
            )
        scaled_af = AFPoint(
            x=eye_x_c, y=eye_y_c,
            frame_w=w, frame_h=h,
            source=af.source,
        )
        af_center = (eye_x_c, eye_y_c)

    # Run detection if strategy needs it OR if af-first has AF + ML available.
    # Pass af_center so the detector can crop around it for better recall.
    # When the caller pre-computed detections (batch async pipeline), skip
    # this entirely — the YOLO work already ran on a different thread.
    if detections is None:
        detections = []
        if needs_detector:
            detections = _run_detection(
                rgb, cfg, notes, af_center=af_center, detector=detector,
            )
        elif strategy == "af-first" and af is not None:
            from ..detect.bird_detector import ml_available
            if ml_available():
                detections = _run_detection(
                    rgb, cfg, notes, af_center=af_center, detector=detector,
                )

    # Compute the full-frame Laplacian once (GPU when available); reused by
    # peak search, surround VoL, and global p95 below.
    lap_map = sharp.compute_laplacian_map(gray)

    # Use eye_localizer if we have detections or a non-af-first strategy.
    if detections or strategy != "af-first":
        from ..detect.eye_localizer import localize_eye

        loc = localize_eye(scaled_af, detections, gray, cfg, lap_map=lap_map)
        notes.extend(loc.notes)

        if loc.eye_xy is None:
            # No eye found -- determine verdict based on effective strategy.
            if strategy in ("hybrid", "detector-always"):
                return _build_no_af_result(
                    path, exif, notes, verdict="no_detection"
                )
            return _build_no_af_result(path, exif, notes)

        eye_xy = loc.eye_xy
        af_source = loc.source
        det_bbox = loc.detection.bbox if loc.detection else None
        det_conf = loc.detection.confidence if loc.detection else None
    else:
        # Pure af-first path without detection (same as Phase 1).
        assert scaled_af is not None
        af_xy = (scaled_af.x, scaled_af.y)

        if cfg.search_radius > 0:
            peak_xy, _peak_vol = sharp.find_sharpest_peak(
                gray, af_xy, cfg.search_radius, cfg.crop_radius,
                lap_map=lap_map,
            )
            if peak_xy != af_xy:
                notes.append(
                    f"peak search shifted from af=({af_xy[0]},{af_xy[1]}) "
                    f"to ({peak_xy[0]},{peak_xy[1]})"
                )
            eye_xy = peak_xy
        else:
            eye_xy = af_xy

        af_source = scaled_af.source
        det_bbox = None
        det_conf = None

    eye_crop = sharp.crop_eye(gray, eye_xy, cfg.crop_radius)
    sharpness_eye = sharp.variance_of_laplacian(eye_crop)
    tenengrad_eye = sharp.tenengrad(eye_crop)

    surround_var, n_surround = sharp.surround_variance_of_laplacian(
        gray, eye_xy, cfg.surround_inner, cfg.surround_outer,
        lap_map=lap_map,
    )

    global_p95 = sharp.global_p95_sharpness(
        gray,
        tile=64,
        exclude_center=eye_xy,
        exclude_half_side=int(round(1.5 * cfg.crop_radius)),
        lap_map=lap_map,
    )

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
    confidence = classify_confidence(
        score,
        af_source,
        sharpness_eye,
        None if surround_substituted else surround_var,
        global_p95,
        threshold_perfect=cfg.threshold_perfect,
        threshold_good=cfg.threshold_good,
        threshold_soft=cfg.threshold_soft,
    )

    result = FocusResult(
        file=str(path.resolve()),
        verdict=verdict,
        focus_score=float(score),
        confidence=confidence,
        eye_location=eye_xy,
        af_source=af_source,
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
        detection_bbox=det_bbox,
        detection_confidence=det_conf,
    )
    # Conservative crop / exposure suggestions (Phase 2). Silent for the
    # common case; never includes deletion advice.
    from ..suggest.engine import compute_suggestions

    result.suggestions = compute_suggestions(result, rgb, cfg, gray=gray)
    return result
