"""Types shared by all AF adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AFSource = Literal["canon", "sony", "unknown"]


@dataclass(frozen=True)
class AFPoint:
    """A single AF point reported by the camera, normalized to pixel coords.

    Coordinates use `(x, y)` with origin at the top-left of the raw sensor
    frame, matching how the user thinks about AF points and how EXIF reports
    them. `frame_w` and `frame_h` are the AF-reference frame dimensions
    (usually equal to the RAW image dimensions; the caller is responsible for
    rescaling if the decoded image differs).
    """

    x: int
    y: int
    frame_w: int
    frame_h: int
    source: AFSource
