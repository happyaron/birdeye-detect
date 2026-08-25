"""Append-with-header-once CSV writers for `FocusResult`.

Phase 1's single-image writer (``COLUMNS`` / ``append_result``) is left
byte-compatible for downstream consumers. Phase 2's batch writer
(``BATCH_COLUMNS`` / ``append_batch_row``) adds resume keys, suggestions, and
``run_id`` / ``run_ts`` audit columns, and refuses to silently merge a CSV
whose header doesn't match the documented schema.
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


# ---------------------------------------------------------------------------
# Phase 2 batch CSV — extended schema with resume keys and audit columns.
# ---------------------------------------------------------------------------

BATCH_COLUMNS: tuple[str, ...] = (
    "file",
    "mtime",
    "size",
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
    "suggestions",
    "run_id",
    "run_ts",
    "triage_skipped",
    "score_substrate",
)


class CsvSchemaMismatch(ConfigError):
    """Existing batch results.csv has a different header than the current schema.

    Mapped to exit code 2 by the CLI; ``--force`` is the documented escape
    hatch (it deletes the file before the run starts).
    """


def _format_suggestions(suggestions: list[str]) -> str:
    """Encode the suggestions list for a single CSV cell.

    Semicolons in suggestion text are replaced with commas (the project-wide
    convention also used for ``detection_bbox``). The cell uses semicolons as
    the inter-suggestion delimiter so a CSV consumer can split it cheaply.
    """
    if not suggestions:
        return ""
    return ";".join(s.replace(";", ",") for s in suggestions)


def batch_row(
    result: FocusResult,
    mtime: int,
    size: int,
    run_id: str,
    run_ts: str,
) -> list[str]:
    """Render one batch CSV row (in ``BATCH_COLUMNS`` order)."""

    def fmt_float(value: float | None) -> str:
        return "" if value is None else f"{value}"

    def fmt_int(value: int | None) -> str:
        return "" if value is None else str(value)

    eye_x = "" if result.eye_location is None else str(result.eye_location[0])
    eye_y = "" if result.eye_location is None else str(result.eye_location[1])

    if result.detection_bbox is not None:
        det_bbox = ";".join(str(v) for v in result.detection_bbox)
    else:
        det_bbox = ""

    return [
        result.file,
        str(int(mtime)),
        str(int(size)),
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
        _format_suggestions(result.suggestions),
        run_id,
        run_ts,
        "true" if result.triage_skipped else "false",
        result.score_substrate,
    ]


def check_batch_csv_header(path: Path) -> None:
    """Raise :class:`CsvSchemaMismatch` if ``path`` exists and its first line
    does not exactly match the documented batch column list.

    Empty / absent files are fine — they will be written with the canonical
    header on the next append.
    """
    path = Path(path)
    if not path.exists() or os.path.getsize(path) == 0:
        return
    try:
        with open(path, encoding="utf-8") as fh:
            first = fh.readline().rstrip("\r\n")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if first != ",".join(BATCH_COLUMNS):
        raise CsvSchemaMismatch(
            f"results.csv header mismatch; pass --force or delete the file: {path}"
        )


def append_batch_row(
    result: FocusResult,
    path: Path,
    mtime: int,
    size: int,
    run_id: str,
    run_ts: str,
) -> None:
    """Append one batch row, writing the header iff the file is absent/empty.

    Flushes after every row so a SIGINT mid-run preserves completed work.
    """
    path = Path(path)
    if path.exists() and path.is_dir():
        raise ConfigError(f"results.csv path is a directory, not a file: {path}")
    parent = path.parent if path.parent != Path("") else Path(".")
    if not parent.exists():
        raise ConfigError(f"parent directory does not exist: {parent}")

    needs_header = (not path.exists()) or os.path.getsize(path) == 0

    try:
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            if needs_header:
                writer.writerow(BATCH_COLUMNS)
            writer.writerow(batch_row(result, mtime, size, run_id, run_ts))
            # flush() pushes to the OS buffer so a SIGINT in this process
            # cannot lose the row. We deliberately skip fsync — 5-50 ms per
            # call on spinning disks would add minutes to a 2500-file run for
            # marginal extra safety against an OS-level crash.
            fh.flush()
    except PermissionError as exc:
        raise ConfigError(f"cannot write to {path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot write to {path}: {exc}") from exc
