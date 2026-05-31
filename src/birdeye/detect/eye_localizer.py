"""Combine AF point + YOLO detections into a final eye coordinate.

Pure function -- no I/O, no model loading. The caller (``check_focus``)
provides precomputed detections and the grayscale image for peak search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..af.types import AFPoint
from ..config import Config
from ..metrics.sharpness import find_sharpest_peak
from .bird_detector import Detection


@dataclass
class EyeLocalization:
    """Result of combining AF + detection into a final eye coordinate."""

    eye_xy: tuple[int, int] | None
    source: Literal["canon", "sony", "detector", "hybrid", "unknown"]
    detection: Detection | None
    notes: list[str] = field(default_factory=list)


def _point_in_bbox(x: int, y: int, bbox: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _clip_bbox(
    bbox: tuple[int, int, int, int], h: int, w: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def _select_detection(
    detections: list[Detection],
    af_point: AFPoint | None,
    strategy: str,
) -> Detection | None:
    """Pick the best detection. For hybrid with AF, prefer the bird
    containing the AF point even if it has lower confidence."""
    if not detections:
        return None
    if strategy == "hybrid" and af_point is not None:
        for det in detections:
            if _point_in_bbox(af_point.x, af_point.y, det.bbox):
                return det
    return detections[0]


def _search_in_bbox(
    gray: np.ndarray,
    seed_xy: tuple[int, int],
    bbox: tuple[int, int, int, int],
    cfg: Config,
    lap_map: np.ndarray | None = None,
) -> tuple[int, int]:
    """Run peak search constrained to bbox. Returns the best eye coordinate."""
    h, w = gray.shape[:2]
    clipped = _clip_bbox(bbox, h, w)

    if cfg.search_radius <= 0:
        cx, cy = seed_xy
        cx = max(clipped[0], min(clipped[2], cx))
        cy = max(clipped[1], min(clipped[3], cy))
        return (cx, cy)

    peak_xy, _ = find_sharpest_peak(
        gray, seed_xy, cfg.search_radius, cfg.crop_radius,
        bbox=clipped, lap_map=lap_map,
    )
    return peak_xy


def localize_eye(
    af_point: AFPoint | None,
    detections: list[Detection],
    gray: np.ndarray,
    cfg: Config,
    lap_map: np.ndarray | None = None,
) -> EyeLocalization:
    """Resolve the final eye coordinate from AF data and/or detections.

    The strategy (``cfg.strategy``) determines how AF and detection data
    are combined. See the Phase 2 spec for the full decision matrix.
    """
    notes: list[str] = []
    h, w = gray.shape[:2]
    frame_area = h * w

    if cfg.strategy == "af-first":
        return _af_first(af_point, detections, gray, cfg, notes, frame_area, lap_map)
    elif cfg.strategy == "hybrid":
        return _hybrid(af_point, detections, gray, cfg, notes, frame_area, lap_map)
    elif cfg.strategy == "detector-always":
        return _detector_always(af_point, detections, gray, cfg, notes, frame_area, lap_map)

    return EyeLocalization(eye_xy=None, source="unknown", detection=None, notes=notes)


def _af_first(
    af_point: AFPoint | None,
    detections: list[Detection],
    gray: np.ndarray,
    cfg: Config,
    notes: list[str],
    frame_area: int,
    lap_map: np.ndarray | None = None,
) -> EyeLocalization:
    if af_point is None:
        return EyeLocalization(
            eye_xy=None, source="unknown", detection=None, notes=notes
        )

    source = af_point.source
    det = _select_detection(detections, af_point, "af-first")

    if det is not None and _bbox_area(det.bbox) <= int(0.8 * frame_area):
        if len(detections) >= 2:
            notes.append(
                f"detector found {len(detections)} bird(s); "
                "using highest-confidence detection"
            )
        bbox = det.bbox
        _add_bbox_notes(bbox, cfg, notes)
        eye_xy = _search_in_bbox(
            gray, (af_point.x, af_point.y), bbox, cfg, lap_map=lap_map,
        )
        return EyeLocalization(
            eye_xy=eye_xy, source=source, detection=det, notes=notes
        )

    return EyeLocalization(
        eye_xy=(af_point.x, af_point.y),
        source=source,
        detection=None,
        notes=notes,
    )


def _hybrid(
    af_point: AFPoint | None,
    detections: list[Detection],
    gray: np.ndarray,
    cfg: Config,
    notes: list[str],
    frame_area: int,
    lap_map: np.ndarray | None = None,
) -> EyeLocalization:
    if not detections:
        notes.append("no bird detected; verdict set to no_detection")
        return EyeLocalization(
            eye_xy=None, source="unknown", detection=None, notes=notes
        )

    det = _select_detection(detections, af_point, "hybrid")
    assert det is not None

    if len(detections) >= 2:
        notes.append(
            f"detector found {len(detections)} bird(s); "
            "using highest-confidence detection"
        )

    bbox = det.bbox
    if _bbox_area(bbox) > int(0.8 * frame_area):
        # bbox covers entire frame -- not useful as constraint
        if af_point is not None:
            return EyeLocalization(
                eye_xy=(af_point.x, af_point.y),
                source="hybrid",
                detection=det,
                notes=notes,
            )
        center = _bbox_center(bbox)
        return EyeLocalization(
            eye_xy=center, source="detector", detection=det, notes=notes
        )

    _add_bbox_notes(bbox, cfg, notes)

    if af_point is not None:
        if _point_in_bbox(af_point.x, af_point.y, det.bbox):
            notes.append("af point confirmed inside detected bird region")
            eye_xy = _search_in_bbox(
                gray, (af_point.x, af_point.y), bbox, cfg, lap_map=lap_map,
            )
            return EyeLocalization(
                eye_xy=eye_xy, source="hybrid", detection=det, notes=notes
            )
        else:
            notes.append(
                "af point outside detected bird region; "
                "using detector eye location"
            )
            seed = _bbox_center(bbox)
            eye_xy = _search_in_bbox(gray, seed, bbox, cfg, lap_map=lap_map)
            return EyeLocalization(
                eye_xy=eye_xy, source="detector", detection=det, notes=notes
            )

    # No AF, bird detected
    seed = _bbox_center(bbox)
    eye_xy = _search_in_bbox(gray, seed, bbox, cfg, lap_map=lap_map)
    return EyeLocalization(
        eye_xy=eye_xy, source="detector", detection=det, notes=notes
    )


def _detector_always(
    af_point: AFPoint | None,
    detections: list[Detection],
    gray: np.ndarray,
    cfg: Config,
    notes: list[str],
    frame_area: int,
    lap_map: np.ndarray | None = None,
) -> EyeLocalization:
    if not detections:
        return EyeLocalization(
            eye_xy=None, source="unknown", detection=None, notes=notes
        )

    det = detections[0]
    if len(detections) >= 2:
        notes.append(
            f"detector found {len(detections)} bird(s); "
            "using highest-confidence detection"
        )

    bbox = det.bbox
    if _bbox_area(bbox) > int(0.8 * frame_area):
        center = _bbox_center(bbox)
        return EyeLocalization(
            eye_xy=center, source="detector", detection=det, notes=notes
        )

    _add_bbox_notes(bbox, cfg, notes)
    seed = _bbox_center(bbox)
    eye_xy = _search_in_bbox(gray, seed, bbox, cfg, lap_map=lap_map)
    return EyeLocalization(
        eye_xy=eye_xy, source="detector", detection=det, notes=notes
    )


def _add_bbox_notes(
    bbox: tuple[int, int, int, int],
    cfg: Config,
    notes: list[str],
) -> None:
    x1, y1, x2, y2 = bbox
    notes.append(f"peak search constrained to bird bbox ({x1},{y1})-({x2},{y2})")
    area = _bbox_area(bbox)
    if area < cfg.crop_radius * cfg.crop_radius:
        notes.append("detection bbox smaller than crop radius")
