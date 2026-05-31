"""Per-RAW JSON sidecar writer.

Sidecars live next to the RAW (``<rawname>.birdeye.json``) — mirroring the
photography convention (XMP, DNG sidecars). Atomic write: ``.tmp`` then
rename, so a SIGINT mid-write never leaves a half-decoded JSON behind.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import __version__
from ..core.result import FocusResult

log = logging.getLogger(__name__)


def _serialize(result: FocusResult) -> dict[str, Any]:
    data = asdict(result)
    # eye_location: tuple[int, int] | None -> {"x", "y"} | None
    eye = data.get("eye_location")
    data["eye_location"] = (
        {"x": int(eye[0]), "y": int(eye[1])} if eye is not None else None
    )
    bbox = data.get("detection_bbox")
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        data["detection_bbox"] = {
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
        }
    data["birdeye_version"] = __version__
    return data


def sidecar_path_for(raw_path: Path) -> Path:
    """Return the canonical sidecar path next to ``raw_path``."""
    raw_path = Path(raw_path)
    return raw_path.with_suffix(raw_path.suffix + ".birdeye.json")


def write_sidecar(result: FocusResult, raw_path: Path) -> Path | None:
    """Write the sidecar atomically. Returns the path on success, ``None`` on
    a permission / write failure (caller logs and continues — sidecar failures
    must not abort the batch)."""
    target = sidecar_path_for(raw_path)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        payload = json.dumps(_serialize(result), indent=2, ensure_ascii=False)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        log.warning("failed to write sidecar %s: %s", target, exc)
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return None
    return target
