"""Crop-suggestion heuristics.

Pure functions over a bounding box (or a fall-back eye region) and the frame
dimensions. No I/O, no model loading. Two independent triggers:

- subject occupies < ``cfg.suggest_min_subject_frac`` of frame area;
- subject sits within ``cfg.suggest_edge_margin_frac`` of a frame edge AND its
  center is on the same half as that edge ("heading off-frame").

Distant subjects (small subject fraction) are surfaced as *crop tighter*
hints, never as deletion advice — see ``feedback_distant_photos.md``.
"""

from __future__ import annotations

from ..config import Config


def _bbox_from_eye(
    eye_xy: tuple[int, int] | None, crop_radius: int
) -> tuple[int, int, int, int] | None:
    """Square bbox of side ``2 * crop_radius`` centered on the eye.

    Returns ``None`` when no eye is known — the caller must skip crop logic.
    """
    if eye_xy is None:
        return None
    ex, ey = eye_xy
    r = max(1, crop_radius)
    return (ex - r, ey - r, ex + r, ey + r)


def _resolve_bbox(
    detection_bbox: tuple[int, int, int, int] | None,
    eye_xy: tuple[int, int] | None,
    crop_radius: int,
) -> tuple[int, int, int, int] | None:
    """Prefer YOLO bbox; fall back to a square around the eye."""
    if detection_bbox is not None:
        return detection_bbox
    return _bbox_from_eye(eye_xy, crop_radius)


def _edge_distances(
    bbox: tuple[int, int, int, int], frame_w: int, frame_h: int
) -> dict[str, float]:
    """Fractional distance from each side of ``bbox`` to the nearest frame edge."""
    x1, y1, x2, y2 = bbox
    fw = max(1, frame_w)
    fh = max(1, frame_h)
    return {
        "left": x1 / fw,
        "right": (fw - x2) / fw,
        "top": y1 / fh,
        "bottom": (fh - y2) / fh,
    }


def _center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def crop_suggestions(
    detection_bbox: tuple[int, int, int, int] | None,
    eye_xy: tuple[int, int] | None,
    frame_w: int,
    frame_h: int,
    cfg: Config,
) -> list[str]:
    """Produce zero or more crop-related suggestion strings.

    Heuristics are independent (a photo may receive both a "too small" and
    one or two "heading off-frame" suggestions). Caller order-preserves.
    """
    bbox = _resolve_bbox(detection_bbox, eye_xy, cfg.crop_radius)
    if bbox is None:
        return []

    frame_area = max(1, frame_w * frame_h)
    x1, y1, x2, y2 = bbox
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    frac = bbox_area / frame_area

    suggestions: list[str] = []

    if frac < cfg.suggest_min_subject_frac:
        # Display integer percent at >=1%, one decimal below — keeps tiny
        # subjects from displaying as "0%" which reads as "no subject" but
        # actually means "extremely distant bird, biggest crop signal of all".
        pct_value = 100.0 * frac
        if pct_value >= 1.0:
            pct = f"{int(round(pct_value))}%"
        else:
            pct = f"{pct_value:.1f}%"
        suggestions.append(f"crop tighter — subject is {pct} of frame")

    # Edge proximity — only fires when subject is on the same half as the edge.
    cx, cy = _center(bbox)
    distances = _edge_distances(bbox, frame_w, frame_h)
    half_w = frame_w / 2.0
    half_h = frame_h / 2.0
    candidates: list[tuple[float, str]] = []
    for edge, dist in distances.items():
        if dist >= cfg.suggest_edge_margin_frac:
            continue
        # require bbox center on the same half as the edge
        if edge == "left" and cx >= half_w:
            continue
        if edge == "right" and cx <= half_w:
            continue
        if edge == "top" and cy >= half_h:
            continue
        if edge == "bottom" and cy <= half_h:
            continue
        candidates.append((dist, edge))
    # cap at the two closest edges
    candidates.sort(key=lambda t: t[0])
    for dist, edge in candidates[:2]:
        pct = max(0, int(round(100 * dist)))
        suggestions.append(f"crop {edge} — subject within {pct}% of {edge}")

    return suggestions
