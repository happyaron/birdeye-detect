"""Pretty multi-line stdout renderer for a `FocusResult`."""

from __future__ import annotations

from typing import IO

from ..core.result import FocusResult


def _fmt_float(value: float | None, precision: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def _fmt_int(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def render_result(result: FocusResult, stream: IO[str]) -> None:
    """Write a human-readable block describing `result` to `stream`."""
    lines: list[str] = []
    lines.append(f"file:         {result.file}")
    lines.append(f"verdict:      {result.verdict}")
    if result.focus_score is None:
        lines.append("focus_score:  n/a")
    else:
        lines.append(f"focus_score:  {result.focus_score:.3f}")
    lines.append(f"confidence:   {result.confidence}")
    if result.eye_location is None:
        lines.append("eye_location: n/a")
    else:
        lines.append(
            f"eye_location: ({result.eye_location[0]}, {result.eye_location[1]})"
        )
    lines.append(f"af_source:    {result.af_source}")
    lines.append(
        "sharpness:    eye="
        f"{_fmt_float(result.sharpness_eye)} "
        f"surround={_fmt_float(result.sharpness_surround)} "
        f"global_p95={_fmt_float(result.sharpness_global_p95)}"
    )
    lines.append(f"tenengrad_eye: {_fmt_float(result.tenengrad_eye)}")
    if result.detection_bbox is not None:
        x1, y1, x2, y2 = result.detection_bbox
        lines.append(
            f"detection:    bbox=({x1},{y1})-({x2},{y2}) "
            f"conf={_fmt_float(result.detection_confidence, precision=3)}"
        )
    lines.append(
        "exif:         camera="
        f"{result.camera or 'n/a'} | lens={result.lens or 'n/a'} | "
        f"f/{_fmt_float(result.aperture, precision=1)} | "
        f"{result.shutter or 'n/a'} | "
        f"ISO {_fmt_int(result.iso)}"
    )
    if result.notes:
        lines.append("notes:")
        for note in result.notes:
            lines.append(f"  - {note}")
    stream.write("\n".join(lines) + "\n")
