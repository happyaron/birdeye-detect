"""Per-image pipeline stage timing aggregator.

Off by default. Enabled via ``cfg.profile_stages`` (the CLI
``--profile-stages`` flag). When on, ``_run_pooled_seq_io`` stamps a
``time.perf_counter()`` reading at every stage transition, keyed by the
file's cursor index. At end of run, :func:`summarize_and_dump` prints a
P50 / P90 / max summary to stderr and writes one row per file into
``out_dir/profile.csv`` for offline analysis.

Stamp dict keys (per cursor):

- ``t_read_start``, ``t_read_done``   — reader thread (main process)
- ``t_dispatched``                    — main pops record from ready_queue
- ``t_decode_submitted``              — ``pool.submit`` returned
- ``t_decode_completed``              — ``future.result`` returned
- ``decode_proc_s``                   — worker-reported in-process delta
- ``t_yolo_start``, ``t_yolo_done``   — ``precompute_detections`` call
- ``t_sharp_submitted``, ``t_sharp_completed``
- ``t_write_submitted``, ``t_write_completed``
- ``file``                            — file path (for the CSV)

Within the main process every ``t_*`` shares one ``perf_counter`` epoch.
``decode_proc_s`` is a worker-internal delta — comparable as a duration
but not as an absolute timestamp.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if q <= 0:
        return sorted_values[0]
    if q >= 1:
        return sorted_values[-1]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def _derive_durations(stamp: dict) -> dict[str, float]:
    """Compute the named durations (seconds) for a single cursor's stamps.

    Missing stamps yield NaN so summary stats ignore them — that happens
    on the oversized-file fallback path which skips reader-side stamps.
    """
    nan = float("nan")

    def diff(a: str, b: str) -> float:
        x, y = stamp.get(a), stamp.get(b)
        if x is None or y is None:
            return nan
        return max(0.0, y - x)

    out: dict[str, float] = {
        "read_proc": diff("t_read_start", "t_read_done"),
        "read_open": diff("t_read_start", "t_open_done"),
        "read_io": diff("t_open_done", "t_data_buffered"),
        "read_memcpy": diff("t_data_buffered", "t_read_done"),
        "ready_q_wait": diff("t_read_done", "t_dispatched"),
        "decode_wall": diff("t_decode_submitted", "t_decode_completed"),
        "decode_proc": float(stamp.get("decode_proc_s", nan)),
        "yolo_wait": diff("t_decode_completed", "t_yolo_start"),
        "yolo_proc": diff("t_yolo_start", "t_yolo_done"),
        "sharp_wait": diff("t_yolo_done", "t_sharp_submitted"),
        "sharp_wall": diff("t_sharp_submitted", "t_sharp_completed"),
        "write_wait": diff("t_sharp_completed", "t_write_submitted"),
        "write_wall": diff("t_write_submitted", "t_write_completed"),
        "triage_extract": diff("t_triage_extract_start", "t_triage_extract_done"),
        "triage_decode": diff("t_triage_decode_start", "t_triage_decode_done"),
        "triage_yolo": diff("t_triage_yolo_start", "t_triage_yolo_done"),
        # Mode B selective-read pipeline (spec § 8 last bullet).
        "head_read": diff("t_open_done", "t_head_read_done"),
        "preview_read": diff("t_locate_done", "t_preview_read_done"),
        "jpeg_decode": diff("t_decode_submitted", "t_mode_b_jpeg_decode_done"),
    }
    # triage_total = sum of the three components when all known.
    te, td, ty = out["triage_extract"], out["triage_decode"], out["triage_yolo"]
    parts = [x for x in (te, td, ty) if x == x]
    out["triage_total"] = sum(parts) if parts else nan
    # ipc_overhead = decode_wall - decode_proc, when both known.
    dw, dp = out["decode_wall"], out["decode_proc"]
    if dw == dw and dp == dp:  # both non-NaN
        out["ipc_overhead"] = max(0.0, dw - dp)
    else:
        out["ipc_overhead"] = nan
    return out


_STAGE_ORDER = (
    "read_proc",
    "read_open",
    "read_io",
    "read_memcpy",
    "ready_q_wait",
    "decode_wall",
    "decode_proc",
    "ipc_overhead",
    "yolo_wait",
    "yolo_proc",
    "sharp_wait",
    "sharp_wall",
    "write_wait",
    "write_wall",
    "triage_extract",
    "triage_decode",
    "triage_yolo",
    "triage_total",
    "head_read",
    "preview_read",
    "jpeg_decode",
)


def _format_summary(
    rows: list[dict[str, float]], total_wall_s: float, n_images: int
) -> str:
    """Build the stderr summary table.

    Lines: header, one row per stage with P50/P90/max in milliseconds.
    """
    lines: list[str] = []
    lines.append(
        f"# stage timings  ({n_images} images in {total_wall_s:.1f}s, "
        f"{n_images / total_wall_s:.2f} img/s)"
    )
    lines.append(
        f"# {'stage':<14}  {'p50_ms':>9}  {'p90_ms':>9}  {'max_ms':>9}"
    )
    for stage in _STAGE_ORDER:
        vals = [r[stage] for r in rows if r[stage] == r[stage]]  # filter NaN
        vals.sort()
        if not vals:
            continue
        p50 = _quantile(vals, 0.5) * 1000.0
        p90 = _quantile(vals, 0.9) * 1000.0
        mx = vals[-1] * 1000.0
        lines.append(f"# {stage:<14}  {p50:>9.1f}  {p90:>9.1f}  {mx:>9.1f}")

    # Bottleneck heuristic: highest median wall + low upstream wait =
    # actual throttle. Stage with biggest median wait is downstream of
    # the throttle (it's hungry).
    proc_meds: list[tuple[str, float]] = []
    wait_meds: list[tuple[str, float]] = []
    for stage in _STAGE_ORDER:
        vals = [r[stage] for r in rows if r[stage] == r[stage]]
        vals.sort()
        if not vals:
            continue
        med = _quantile(vals, 0.5)
        if stage.endswith("_proc") or stage.endswith("_wall"):
            proc_meds.append((stage, med))
        if stage.endswith("_wait"):
            wait_meds.append((stage, med))
    if proc_meds:
        top_proc = max(proc_meds, key=lambda x: x[1])
        lines.append(
            f"# slowest stage (p50): {top_proc[0]} = {top_proc[1] * 1000:.1f} ms"
        )
    if wait_meds:
        top_wait = max(wait_meds, key=lambda x: x[1])
        lines.append(
            f"# longest wait (p50):  {top_wait[0]} = {top_wait[1] * 1000:.1f} ms"
        )
    return "\n".join(lines)


def summarize_and_dump(
    stamps_by_cursor: dict[int, dict],
    out_dir: Path,
    total_wall_s: float,
) -> Path | None:
    """Print a stage-timing summary to stderr and write ``profile.csv``.

    Returns the CSV path, or None if no stamps were recorded (e.g. the
    run was aborted before any image finished).
    """
    if not stamps_by_cursor:
        return None

    cursors_sorted = sorted(stamps_by_cursor.keys())
    derived: list[tuple[int, dict, dict[str, float]]] = []
    for c in cursors_sorted:
        stamp = stamps_by_cursor[c]
        derived.append((c, stamp, _derive_durations(stamp)))

    rows = [d[2] for d in derived]
    summary = _format_summary(rows, total_wall_s, len(rows))
    print(summary, file=sys.stderr)

    csv_path = out_dir / "profile.csv"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "cursor",
                "file",
                *(f"{s}_ms" for s in _STAGE_ORDER),
                "triage_skipped",
                "triage_max_conf",
            ])
            for cursor, stamp, dur in derived:
                tmax = stamp.get("triage_max_conf")
                tskip = stamp.get("triage_skipped")
                w.writerow(
                    [
                        cursor,
                        str(stamp.get("file", "")),
                        *(
                            f"{dur[s] * 1000.0:.3f}"
                            if dur[s] == dur[s]
                            else ""
                            for s in _STAGE_ORDER
                        ),
                        "" if tskip is None else ("true" if tskip else "false"),
                        "" if tmax is None else f"{float(tmax):.4f}",
                    ]
                )
    except OSError as exc:
        print(f"# could not write {csv_path}: {exc}", file=sys.stderr)
        return None
    return csv_path


__all__ = ["summarize_and_dump"]
