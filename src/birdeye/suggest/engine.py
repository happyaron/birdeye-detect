"""Compose crop + exposure suggestions into one list, with the "no delete"
runtime guard.

This is the public entry point exercised by ``core.check.check_focus``.
"""

from __future__ import annotations

import logging

import numpy as np

from ..config import Config
from ..core.result import FocusResult
from .crop import crop_suggestions
from .exposure import exposure_suggestions

log = logging.getLogger(__name__)

_FORBIDDEN_TOKEN = "delete"


def compute_suggestions(
    result: FocusResult,
    rgb: np.ndarray,
    cfg: Config,
    gray: np.ndarray | None = None,
) -> list[str]:
    """Run the crop and exposure heuristics; return the merged list.

    Returns ``[]`` when ``cfg.suggest_enable`` is False, when the image is
    well-framed and well-exposed (the common case), or when neither bbox nor
    eye location is available *and* no exposure trigger fires.

    The runtime guard strips any suggestion containing the substring
    ``"delete"`` (case-insensitive). This protects the load-bearing
    user-feedback contract that distant subjects are crop hints, never
    deletion advice — even if a future heuristic regression slips one in.
    """
    if not cfg.suggest_enable:
        return []
    if rgb is None or rgb.size == 0:
        return []

    h, w = rgb.shape[:2]
    out: list[str] = []
    out.extend(
        crop_suggestions(
            detection_bbox=result.detection_bbox,
            eye_xy=result.eye_location,
            frame_w=w,
            frame_h=h,
            cfg=cfg,
        )
    )
    out.extend(
        exposure_suggestions(
            rgb=rgb, eye_xy=result.eye_location, cfg=cfg, gray=gray,
        )
    )

    # Hard guard: never surface deletion advice.
    safe: list[str] = []
    for s in out:
        if _FORBIDDEN_TOKEN in s.lower():
            log.warning(
                "dropping suggestion containing forbidden token 'delete': %r", s
            )
            continue
        safe.append(s)
    return safe
