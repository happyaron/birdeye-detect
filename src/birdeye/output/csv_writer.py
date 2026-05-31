"""Append-with-header-once CSV writer for `FocusResult`.

Column order is fixed by the spec and asserted in criterion 15. The header
row is written iff the destination file does not exist or has size 0.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

from ..core.result import FocusResult
from ..errors import ConfigError

# Criterion 15: exact column order.
COLUMNS: tuple[str, ...] = (
    "file",
    "verdict",
    "focus_score",
    "confidence",
    "eye_x",
    "eye_y",
    "af_source",
    "sharpness_eye",
    "sharpness_surround",
    "sharpness_global_p95",
    "detection_bbox",
    "detection_confidence",
    "camera",
    "lens",
    "aperture",
    "shutter",
    "iso",
)


def _row(result: FocusResult) -> list[str]:
    eye_x = "" if result.eye_location is None else str(result.eye_location[0])
    eye_y = "" if result.eye_location is None else str(result.eye_location[1])

    def fmt_float(value: float | None) -> str:
        return "" if value is None else f"{value}"

    def fmt_int(value: int | None) -> str:
        return "" if value is None else str(value)

    if result.detection_bbox is not None:
        det_bbox = ";".join(str(v) for v in result.detection_bbox)
    else:
        det_bbox = ""

    return [
        result.file,
        result.verdict,
        fmt_float(result.focus_score),
        result.confidence,
        eye_x,
        eye_y,
        result.af_source,
        fmt_float(result.sharpness_eye),
        fmt_float(result.sharpness_surround),
        fmt_float(result.sharpness_global_p95),
        det_bbox,
        fmt_float(result.detection_confidence),
        result.camera or "",
        result.lens or "",
        fmt_float(result.aperture),
        result.shutter or "",
        fmt_int(result.iso),
    ]


def append_result(result: FocusResult, path: Path) -> None:
    """Append one row for `result` to the CSV at `path`. Writes the header
    iff the file does not exist or is empty.

    Raises `ConfigError` if the destination is a directory or unwritable.
    """
    path = Path(path)
    if path.exists() and path.is_dir():
        raise ConfigError(f"--out is a directory, not a file: {path}")
    parent = path.parent if path.parent != Path("") else Path(".")
    if not parent.exists():
        raise ConfigError(f"parent directory does not exist: {parent}")

    needs_header = (not path.exists()) or os.path.getsize(path) == 0

    try:
        # newline="" so csv.writer controls line endings (RFC 4180)
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            if needs_header:
                writer.writerow(COLUMNS)
            writer.writerow(_row(result))
            fh.flush()
    except PermissionError as exc:
        raise ConfigError(f"cannot write to {path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot write to {path}: {exc}") from exc
