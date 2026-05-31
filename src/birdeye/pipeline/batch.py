"""Batch orchestrator: discovery -> worker pool -> CSV/HTML/JSON/SQLite.

Process model (ratified in the spec):

- CPU worker processes (``ProcessPoolExecutor`` with ``mp_context='spawn'``)
  run RAW decode + EXIF read + preview extraction. They return a lightweight
  payload dict; they do **not** import ``ultralytics`` / ``torch``.
- The main process holds the single ``BirdDetector`` and runs the rest of
  ``check_focus`` per decoded payload.
- ``cfg.workers == 1`` bypasses the pool entirely (no fork/spawn) so the
  whole pipeline runs in the main process for easy debugging.

Resumability: ``(file, mtime, size)`` is the dedup key; CSV rows flush after
every successful write; SIGINT exits with code 130 and leaves partial output
intact.
"""

from __future__ import annotations

import logging
import shutil
import signal
import sys
import time
import uuid
from collections import Counter
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from ..config import Config
from ..core.result import FocusResult
from ..errors import (
    ConfigError,
    ExifToolMissingError,
    RawDecodeError,
    UnsupportedCameraError,
)
from ..output.csv_writer import (
    CsvSchemaMismatch,
    append_batch_row,
    check_batch_csv_header,
)
from ..output.html import render_report, thumbnail_name, write_thumbnail
from ..output.json_sidecar import write_sidecar
from ..output.sqlite_store import config_to_json, init_db, record_run, upsert_result
from . import discovery, resume
from .io_hints import is_rotational, prefetch_file
from .reader import OVERSIZED_SENTINEL, READER_SENTINEL, reader_thread
from .shm_pool import ShmPool
from .worker import worker_decode as _worker_decode
from .worker import worker_decode_from_shm as _worker_decode_from_shm

import numpy as np
import queue as _queue_mod
import threading

# Largest RGB payload we'll allocate per shared-memory region. Sized for
# the largest sensor we currently support (Sony A1: 8640x5760x3 = 149 MB)
# with ~10% slack for future bodies. Multiplied by ``workers + 3`` SHM
# regions = ~1.6 GB for the default 8-worker config; trivial against
# typical 16–32 GB workstation RAM.
_MAX_RGB_BYTES = 168 * 1024 * 1024  # 168 MB

# Largest RAW file we'll buffer per raw_shm slot for the sequential-IO
# reader path. Sized to fit every common compressed bird-photography
# body on the fast path with comfortable slack:
#   Canon CR3 lossless (R5/R7):       30-50 MB
#   Sony A1 / A1 II compressed ARW:   ~55-65 MB
#   Sony A7R VI compressed (expected): ~55-65 MB
#   Sony A1 II uncompressed ARW:      55-104 MB (rarer mode)
# 128 MB covers compressed-mode bodies with 100% slack and the
# uncompressed A1 II (104 MB) with 23% slack. Memory cost:
# (workers + 2) * 128 MB ≈ 1.28 GB at workers=8 — comfortable within
# the typical workstation budget. Truly oversized files (medium
# format, exotic raw modes) fall back to a direct-path decode where
# the worker opens the file itself — no file is ever skipped.
_MAX_RAW_BYTES = 128 * 1024 * 1024  # 128 MB

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_EXIFTOOL = 4
EXIT_SIGINT = 130


# ---------------------------------------------------------------------------
# Worker entry point lives in ``pipeline.worker`` to keep ``spawn``-mode
# subprocesses from re-importing the rest of this module (and its
# transitive PIL / sqlite3 / etc. deps). See criterion 13.
# ---------------------------------------------------------------------------


def _process_payload(
    payload: dict[str, Any],
    cfg: Config,
    *,
    detector: Any = None,
    precomputed: Any = None,
) -> FocusResult | None:
    """Run the sharpness + detection + verdict stages on a decoded payload.

    Returns ``None`` on per-file failure. ``detector`` is the shared
    ``BirdDetector`` instance (or None when ML is not in use); reusing one
    instance across the batch is criterion 11's guarantee.

    When *precomputed* (a ``PrecomputedDetection``) is passed in, the AF
    extraction + YOLO inference have already run on the main thread; this
    function only does the CPU-bound sharpness + verdict work. The async
    pipeline uses this to overlap GPU YOLO on image N with CPU sharpness
    on image N-1.
    """
    from ..core import check as check_mod

    rgb = payload["rgb"]
    exif = payload["exif"]
    path = Path(payload["file"])

    try:
        return check_mod.check_focus_with_payload(
            path, rgb, exif, cfg, detector=detector, precomputed=precomputed,
        )
    except UnsupportedCameraError as exc:
        log.warning("skipping %s: unsupported camera: %s", path, exc)
        return None
    except RawDecodeError as exc:
        log.warning("skipping %s: %s", path, exc)
        return None
    except Exception as exc:  # noqa: BLE001
        log.warning("processing failed for %s: %s", path, exc)
        return None


# ---------------------------------------------------------------------------
# Out-dir resolution + helpers.
# ---------------------------------------------------------------------------

def resolve_out_dir(input_dir: Path, cfg: Config) -> Path:
    """Apply the documented default of ``<input>/.birdeye/`` when unset."""
    if cfg.out_dir is not None:
        return Path(cfg.out_dir).expanduser()
    return Path(input_dir) / ".birdeye"


def _utcnow_iso() -> str:
    from datetime import UTC, datetime
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cfg_to_dict(cfg: Config) -> dict[str, Any]:
    data = asdict(cfg)
    return data


def _probe_exiftool(first_file: Path) -> None:
    """Run a cheap EXIF read on the first candidate file to surface a missing
    exiftool binary before we start the pool. Raises ``ExifToolMissingError``
    so the caller maps it to exit 4."""
    from ..io.exif import read_exif

    read_exif(first_file)


def _build_detector(cfg: Config) -> Any:
    """Build the single shared :class:`BirdDetector` for this batch run.

    Returns ``None`` when ML is unavailable or the configured strategy never
    runs detection. The detector's YOLO model load is still deferred until
    its first ``detect()`` call (criterion 11 asserts ``__init__`` count = 1,
    not that the model file loads N times).
    """
    if cfg.strategy not in ("hybrid", "detector-always", "af-first"):
        return None
    # Resolve module attrs at call time so tests can monkeypatch them.
    from ..detect import bird_detector as bd_mod

    if not bd_mod.ml_available():
        return None
    try:
        from ..detect.device import resolve_device
        try:
            dev = resolve_device(cfg.device)
        except Exception:
            from ..detect.device import DeviceConfig
            dev = DeviceConfig(device="cpu", half=False)
        return bd_mod.BirdDetector(
            model=cfg.model, device=dev.device, imgsz=cfg.imgsz,
            conf=cfg.conf, half=dev.half,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("could not build shared BirdDetector: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------

def run_batch(input_dir: Path, cfg: Config) -> int:
    """Run a batch over ``input_dir`` and return the process exit code.

    Caller (the CLI) has already validated that ``input_dir`` exists and is a
    directory; everything else (workers, output formats, out-dir defaults)
    falls out of the resolved :class:`Config`.
    """
    input_dir = Path(input_dir).expanduser()
    out_dir = resolve_out_dir(input_dir, cfg)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"error: cannot create out_dir {out_dir}: {exc}", file=sys.stderr)
        return EXIT_USAGE

    files = discovery.discover(
        input_dir, recursive=cfg.recursive, skip_dir=out_dir
    )

    if not files:
        print(f"no .CR3/.ARW files found under {input_dir}")
        return EXIT_OK

    csv_path = out_dir / "results.csv"
    db_path = out_dir / "birdeye.db"

    output_formats = set(cfg.output_formats)
    want_csv = "csv" in output_formats
    want_html = "html" in output_formats
    want_json = "json" in output_formats
    want_sqlite = "sqlite" in output_formats

    # Schema-drift detection before anything else.
    if want_csv and not cfg.force:
        try:
            check_batch_csv_header(csv_path)
        except CsvSchemaMismatch as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
    if cfg.force:
        # --force re-processes everything; clear stale outputs so the new run
        # is the only data source for every sink. Per-RAW JSON sidecars are
        # intentionally NOT swept: they live next to the source RAWs across
        # arbitrary directories and bulk-deleting them is too aggressive;
        # the new run simply overwrites each sidecar it touches.
        if csv_path.exists():
            try:
                csv_path.unlink()
            except OSError as exc:
                print(f"error: cannot remove stale {csv_path}: {exc}", file=sys.stderr)
                return EXIT_USAGE
        if db_path.exists():
            try:
                db_path.unlink()
            except OSError as exc:
                print(f"error: cannot remove stale {db_path}: {exc}", file=sys.stderr)
                return EXIT_USAGE
        thumbs_dir = out_dir / "thumbs"
        if thumbs_dir.exists():
            try:
                shutil.rmtree(thumbs_dir)
            except OSError as exc:
                print(f"error: cannot clear stale {thumbs_dir}: {exc}", file=sys.stderr)
                return EXIT_USAGE

    done = resume.load_done(csv_path) if (want_csv and not cfg.force) else set()
    todo: list[Path] = []
    for f in files:
        try:
            k = resume.key_for(f)
        except OSError as exc:
            log.warning("could not stat %s; skipping: %s", f, exc)
            continue
        if k in done and not cfg.force:
            continue
        todo.append(f)

    # Exiftool probe before we spawn workers.
    if todo:
        try:
            _probe_exiftool(todo[0])
        except ExifToolMissingError as exc:
            print(f"error: exiftool unavailable: {exc}", file=sys.stderr)
            return EXIT_EXIFTOOL

    print(
        f"resuming: {len(done)} already done, {len(todo)} to process",
        file=sys.stderr,
    )

    # Rotational-disk hint is only meaningful for the default (non-seq-io)
    # pipeline — there the per-worker reads cause seek thrashing. The
    # sequential-IO pipeline below auto-activates on rotational disks and
    # uses a single reader thread, so the "fewer workers" advice no longer
    # applies. We surface the seq-io activation message instead, in
    # _run_pooled_seq_io's INFO log.

    run_id = str(uuid.uuid4())
    run_ts = _utcnow_iso()

    if want_sqlite:
        try:
            init_db(db_path)
            record_run(
                db_path,
                run_id=run_id,
                run_ts=run_ts,
                n_files=len(todo),
                cfg_json=config_to_json(_cfg_to_dict(cfg)),
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("sqlite init failed: %s", exc)

    # Construct the BirdDetector exactly once for the whole batch (criterion
    # 11). The YOLO model itself is still lazy-loaded on first inference.
    detector = _build_detector(cfg) if todo else None

    counters: Counter[str] = Counter()
    thumb_used: set[str] = set()
    thumb_lookup: dict[str, str] = {}

    stop_requested = {"flag": False}

    def _sigint_handler(_signum, _frame):  # pragma: no cover - signal path
        stop_requested["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _sigint_handler)

    start = time.time()
    try:
        if cfg.workers <= 1:
            exit_code = _run_inline(
                todo,
                cfg,
                csv_path,
                db_path,
                out_dir,
                want_csv=want_csv,
                want_html=want_html,
                want_json=want_json,
                want_sqlite=want_sqlite,
                run_id=run_id,
                run_ts=run_ts,
                counters=counters,
                thumb_used=thumb_used,
                thumb_lookup=thumb_lookup,
                stop_requested=stop_requested,
                detector=detector,
            )
        else:
            # Auto-pick the sequential-IO pipeline on rotational disks.
            # A single reader thread doing strict in-order reads collapses
            # what would otherwise be 8 concurrent seek streams into one
            # contiguous read pass.
            use_seq_io = False
            if todo:
                rot = is_rotational(todo[0])
                if rot:
                    use_seq_io = True
                    log.info(
                        "rotational HDD detected; using sequential I/O pipeline"
                    )
            runner = _run_pooled_seq_io if use_seq_io else _run_pooled
            exit_code = runner(
                todo,
                cfg,
                csv_path,
                db_path,
                out_dir,
                want_csv=want_csv,
                want_html=want_html,
                want_json=want_json,
                want_sqlite=want_sqlite,
                run_id=run_id,
                run_ts=run_ts,
                counters=counters,
                thumb_used=thumb_used,
                thumb_lookup=thumb_lookup,
                stop_requested=stop_requested,
                detector=detector,
            )
    finally:
        signal.signal(signal.SIGINT, previous_handler)

    # Re-render the HTML report from the CSV on disk so resumed rows + new
    # rows all appear in one table.
    if want_html and csv_path.exists():
        try:
            render_report(
                out_dir,
                csv_path,
                thumb_lookup=thumb_lookup,
                include_json_link=want_json,
            )
        except CsvSchemaMismatch as exc:
            # Schema drift on the on-disk CSV mid-batch should not silently
            # skip the report; surface it the same way as the pre-run check.
            log.warning("HTML render aborted: %s", exc)
        except OSError as exc:
            log.warning("HTML render failed: %s", exc)

    elapsed = time.time() - start
    processed = sum(counters.values())
    summary = (
        f"processed {processed} files: "
        f"perfect={counters.get('perfect', 0)} "
        f"good={counters.get('good', 0)} "
        f"soft={counters.get('soft', 0)} "
        f"missed={counters.get('missed', 0)} "
        f"no_af_data={counters.get('no_af_data', 0)} "
        f"no_detection={counters.get('no_detection', 0)} "
        f"skipped={counters.get('skipped', 0)} "
        f"in {elapsed:.1f}s"
    )
    print(summary)

    if stop_requested["flag"]:
        return EXIT_SIGINT
    return exit_code


def _build_write_packet(
    result: FocusResult,
    payload: dict[str, Any],
    raw_path: Path,
    out_dir: Path,
    *,
    want_html: bool,
    thumb_used: set[str],
) -> dict[str, Any]:
    """Construct a lightweight packet for the write thread.

    Pre-extracts only the fields the write thread needs — never references
    the SHM-backed rgb view (which becomes invalid as soon as the SHM
    region returns to the pool after sharpness). For the rare case where
    the RAW lacks a JPEG preview AND we need a thumbnail, we pre-resize
    the rgb here while the sharpness thread still holds it.
    """
    name = thumbnail_name(raw_path, thumb_used) if want_html else None
    thumb_path = out_dir / "thumbs" / name if (want_html and name) else None
    preview_bytes = payload.get("preview_jpeg_bytes")

    # Fallback: no embedded JPEG preview. Pre-resize the SHM-backed rgb to
    # a small ndarray now so the write thread can finish the thumbnail
    # after the SHM region has been released.
    thumb_rgb_fallback = None
    if (
        want_html
        and (preview_bytes is None or len(preview_bytes) == 0)
        and payload.get("rgb") is not None
    ):
        try:
            from PIL import Image as _PILImage
            from ..output.html import THUMB_MAX_EDGE
            arr = payload["rgb"]
            img = _PILImage.fromarray(arr).convert("RGB")
            img.thumbnail((THUMB_MAX_EDGE, THUMB_MAX_EDGE))
            thumb_rgb_fallback = np.asarray(img, dtype=np.uint8)
        except Exception:  # noqa: BLE001
            thumb_rgb_fallback = None

    return {
        "result": result,
        "raw_path": raw_path,
        "mtime": int(payload["mtime"]),
        "size": int(payload["size"]),
        "preview_jpeg_bytes": preview_bytes,
        "thumb_rgb_fallback": thumb_rgb_fallback,
        "thumb_name": name,
        "thumb_path": thumb_path,
    }


def _run_writes(
    write_packet: dict[str, Any],
    cfg: Config,
    csv_path: Path,
    db_path: Path,
    *,
    want_csv: bool,
    want_html: bool,
    want_json: bool,
    want_sqlite: bool,
    run_id: str,
    run_ts: str,
    counters: Counter[str],
    thumb_lookup: dict[str, str],
) -> None:
    """Stage B of the per-image pipeline: CSV / JSON / SQLite / thumbnail.

    Runs in the dedicated write thread (max_workers=1) so the sharpness
    thread can immediately start on the next image while these I/O ops
    complete. Order is preserved because the write pool is single-threaded
    FIFO.
    """
    result = write_packet["result"]
    raw_path = write_packet["raw_path"]
    mtime = write_packet["mtime"]
    size = write_packet["size"]

    if want_csv:
        try:
            append_batch_row(result, csv_path, mtime, size, run_id, run_ts)
        except ConfigError as exc:
            log.warning("csv append failed for %s: %s", raw_path, exc)
    if want_sqlite:
        try:
            upsert_result(db_path, result, mtime, size, run_id, run_ts)
        except Exception as exc:  # noqa: BLE001
            log.warning("sqlite upsert failed for %s: %s", raw_path, exc)
    if want_json:
        write_sidecar(result, raw_path)
    if want_html and write_packet["thumb_path"] is not None:
        ok = write_thumbnail(
            write_packet["thumb_rgb_fallback"],
            write_packet["preview_jpeg_bytes"],
            write_packet["thumb_path"],
        )
        if ok:
            thumb_lookup[result.file] = write_packet["thumb_name"]

    counters[result.verdict] += 1


def _emit_result(
    result: FocusResult,
    payload: dict[str, Any],
    cfg: Config,
    out_dir: Path,
    csv_path: Path,
    db_path: Path,
    raw_path: Path,
    *,
    want_csv: bool,
    want_html: bool,
    want_json: bool,
    want_sqlite: bool,
    run_id: str,
    run_ts: str,
    counters: Counter[str],
    thumb_used: set[str],
    thumb_lookup: dict[str, str],
) -> None:
    """Inline emitter: sharpness + writes in the same thread.

    Used by `_run_inline` (workers <= 1) and the sync path of
    `_consume_payload`. The pipelined `_run_pooled` calls
    `_build_write_packet` + `_run_writes` separately.
    """
    write_packet = _build_write_packet(
        result, payload, raw_path, out_dir,
        want_html=want_html, thumb_used=thumb_used,
    )
    _run_writes(
        write_packet,
        cfg,
        csv_path,
        db_path,
        want_csv=want_csv,
        want_html=want_html,
        want_json=want_json,
        want_sqlite=want_sqlite,
        run_id=run_id,
        run_ts=run_ts,
        counters=counters,
        thumb_lookup=thumb_lookup,
    )


def _run_inline(
    todo: list[Path],
    cfg: Config,
    csv_path: Path,
    db_path: Path,
    out_dir: Path,
    *,
    want_csv: bool,
    want_html: bool,
    want_json: bool,
    want_sqlite: bool,
    run_id: str,
    run_ts: str,
    counters: Counter[str],
    thumb_used: set[str],
    thumb_lookup: dict[str, str],
    stop_requested: dict[str, bool],
    detector: Any = None,
) -> int:
    """Single-process path used when ``cfg.workers <= 1``.

    Mirrors the pool path but skips all IPC. Reuses the same shared detector
    instance the pool path threads through ``_process_payload``.
    """
    progress = _make_progress(len(todo))
    for f in todo:
        if stop_requested["flag"]:
            break
        try:
            payload = _worker_decode(str(f))
        except Exception as exc:  # noqa: BLE001
            log.warning("decode crashed for %s: %s", f, exc)
            counters["skipped"] += 1
            progress.update(1)
            continue
        _consume_payload(
            payload,
            cfg,
            out_dir=out_dir,
            csv_path=csv_path,
            db_path=db_path,
            want_csv=want_csv,
            want_html=want_html,
            want_json=want_json,
            want_sqlite=want_sqlite,
            run_id=run_id,
            run_ts=run_ts,
            counters=counters,
            thumb_used=thumb_used,
            thumb_lookup=thumb_lookup,
            detector=detector,
        )
        progress.update(1)
    progress.close()
    return EXIT_OK


def _consume_payload(
    payload: dict[str, Any],
    cfg: Config,
    *,
    out_dir: Path,
    csv_path: Path,
    db_path: Path,
    want_csv: bool,
    want_html: bool,
    want_json: bool,
    want_sqlite: bool,
    run_id: str,
    run_ts: str,
    counters: Counter[str],
    thumb_used: set[str],
    thumb_lookup: dict[str, str],
    detector: Any = None,
    precomputed: Any = None,
) -> None:
    """Inline path: sharpness + writes in the same thread.

    Used by `_run_inline`. The pooled path runs sharpness and writes in
    separate FIFO thread pools via `_run_sharpness_only` /
    `_build_write_packet` / `_run_writes`.
    """
    raw_path = Path(payload["file"])
    err = payload.get("error")
    if err:
        log.warning("skipping %s: %s", raw_path, err)
        counters["skipped"] += 1
        return
    result = _process_payload(
        payload, cfg, detector=detector, precomputed=precomputed,
    )
    if result is None:
        counters["skipped"] += 1
        return
    _emit_result(
        result,
        payload,
        cfg,
        out_dir,
        csv_path,
        db_path,
        raw_path,
        want_csv=want_csv,
        want_html=want_html,
        want_json=want_json,
        want_sqlite=want_sqlite,
        run_id=run_id,
        run_ts=run_ts,
        counters=counters,
        thumb_used=thumb_used,
        thumb_lookup=thumb_lookup,
    )


def _run_sharpness_only(
    payload: dict[str, Any],
    cfg: Config,
    *,
    out_dir: Path,
    want_html: bool,
    counters: Counter[str],
    thumb_used: set[str],
    detector: Any = None,
    precomputed: Any = None,
) -> dict[str, Any] | None:
    """Stage A of the pooled per-image pipeline: sharpness + build packet.

    Runs in the sharpness thread pool. Returns a write-packet that the
    write thread can consume independently — the packet holds no
    references to the SHM-backed rgb view, so the SHM region can return
    to the pool as soon as this stage finishes.

    Returns None on per-file failure (already counted as skipped); the
    caller skips the write submission.
    """
    raw_path = Path(payload["file"])
    err = payload.get("error")
    if err:
        log.warning("skipping %s: %s", raw_path, err)
        counters["skipped"] += 1
        return None
    result = _process_payload(
        payload, cfg, detector=detector, precomputed=precomputed,
    )
    if result is None:
        counters["skipped"] += 1
        return None
    return _build_write_packet(
        result, payload, raw_path, out_dir,
        want_html=want_html, thumb_used=thumb_used,
    )


def _run_pooled(
    todo: list[Path],
    cfg: Config,
    csv_path: Path,
    db_path: Path,
    out_dir: Path,
    *,
    want_csv: bool,
    want_html: bool,
    want_json: bool,
    want_sqlite: bool,
    run_id: str,
    run_ts: str,
    counters: Counter[str],
    thumb_used: set[str],
    thumb_lookup: dict[str, str],
    stop_requested: dict[str, bool],
    detector: Any = None,
) -> int:
    """Worker-pool path: spawn-method ``ProcessPoolExecutor`` with bounded
    in-flight cap = ``cfg.workers + 2``.

    The pipeline has three concurrent stages:

    1. **Decode workers** (`ProcessPoolExecutor`): CPU-bound RAW decode +
       EXIF in subprocesses. Lexicographic submission order.
    2. **Main thread**: pulls completed payloads in submission order, runs
       YOLO inference (which holds the GPU).
    3. **Sharpness thread** (`ThreadPoolExecutor(max_workers=1)`): runs the
       CPU-bound sharpness pipeline + CSV/JSON/SQLite/thumbnail writes.

    Stages 2 and 3 overlap: while the GPU runs YOLO on image N, the CPU
    sharpness thread runs on image N-1. A single sharpness thread keeps CSV
    row order deterministic. ``in_flight_sharp_cap`` bounds the sharpness
    queue so finished YOLO doesn't pile up memory if writes lag.
    """
    in_flight_cap = cfg.workers + 2
    in_flight_sharp_cap = 2  # 1 running + 1 queued; tight to bound RAM
    in_flight_write_cap = 2  # write queue depth; same rationale
    progress = _make_progress(len(todo))
    cursor = 0
    # Future -> (submitted cursor index, shm region name); used for both
    # the file lookup and deterministic completion ordering.
    pending: dict[Future, tuple[int, str]] = {}
    # Sharpness stage holds the SHM region until sharpness completes; then
    # the region is released and the write stage proceeds on a lightweight
    # write packet (no SHM dependency).
    sharp_pending: deque[tuple[Future, str]] = deque()
    write_pending: deque[Future] = deque()

    from ..core.check import precompute_detections

    # Allocate one SHM region per in-flight payload, plus a couple for the
    # main → sharpness queue overlap. Each region holds one decoded RGB
    # ndarray; sized for the largest supported sensor (see _MAX_RGB_BYTES).
    # Total: (workers + 2 + 1) * 168 MB ≈ 1.85 GB for default 8-worker.
    # The write stage uses its own write_packet (no rgb), so no extra SHM
    # regions are needed for it.
    n_shm_regions = in_flight_cap + in_flight_sharp_cap + 1
    shm_pool = ShmPool(n_regions=n_shm_regions, size_bytes=_MAX_RGB_BYTES)

    def _drain_write_one() -> None:
        """Block until the oldest write future completes, then advance
        the progress bar. Used to apply backpressure and at shutdown."""
        if not write_pending:
            return
        wf = write_pending.popleft()
        try:
            wf.result()
        except Exception as exc:  # noqa: BLE001
            log.warning("write task failed: %s", exc)
        progress.update(1)

    def _drain_sharp_one(write_pool: ThreadPoolExecutor) -> None:
        """Block until the oldest sharpness future completes, hand its
        write packet to the write pool, and release its SHM region. Does
        NOT advance progress — the write stage owns that."""
        if not sharp_pending:
            return
        sf, shm_name = sharp_pending.popleft()
        write_packet: dict[str, Any] | None = None
        try:
            write_packet = sf.result()
        except Exception as exc:  # noqa: BLE001
            log.warning("sharpness task failed: %s", exc)
        # Sharpness is done with this region (rgb view is no longer used);
        # safe for a worker to overwrite it on the next decode. The write
        # packet captures only lightweight data (FocusResult + small bytes).
        shm_pool.release(shm_name)

        if write_packet is None:
            # Failure path — already counted as skipped in
            # _run_sharpness_only. Advance progress to keep the bar honest.
            progress.update(1)
            return

        while len(write_pending) >= in_flight_write_cap:
            _drain_write_one()
        wf = write_pool.submit(
            _run_writes,
            write_packet,
            cfg,
            csv_path,
            db_path,
            want_csv=want_csv,
            want_html=want_html,
            want_json=want_json,
            want_sqlite=want_sqlite,
            run_id=run_id,
            run_ts=run_ts,
            counters=counters,
            thumb_lookup=thumb_lookup,
        )
        write_pending.append(wf)

    # Prefetch lookahead: fadvise this many files ahead of the cursor so
    # the kernel can readahead while workers spin up. On HDD this gives the
    # I/O scheduler larger sequential reads (vs libraw's incremental seeks).
    # Two ahead is conservative — enough to overlap pickle + worker startup
    # without flooding the disk queue with parallel reads.
    prefetch_lookahead = 2

    def _prefetch_at(idx: int) -> None:
        if 0 <= idx < len(todo):
            prefetch_file(todo[idx])

    ctx = get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx) as pool, \
                ThreadPoolExecutor(max_workers=1) as sharp_pool, \
                ThreadPoolExecutor(max_workers=1) as write_pool:
            # prime the pool
            while cursor < len(todo) and len(pending) < in_flight_cap:
                f = todo[cursor]
                _prefetch_at(cursor + prefetch_lookahead)
                shm_name = shm_pool.acquire()
                fut = pool.submit(_worker_decode, str(f), shm_name)
                pending[fut] = (cursor, shm_name)
                cursor += 1

            while pending:
                if stop_requested["flag"]:
                    break
                done_set, _ = wait(pending, return_when=FIRST_COMPLETED, timeout=0.5)
                if not done_set:
                    continue
                # Process in submission order so CSV / log row order is
                # reproducible run-to-run.
                for fut in sorted(done_set, key=lambda f: pending[f][0]):
                    idx, shm_name = pending.pop(fut)
                    file_path = todo[idx]
                    try:
                        payload = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        log.warning("worker crashed on %s: %s", file_path, exc)
                        shm_pool.release(shm_name)
                        counters["skipped"] += 1
                        progress.update(1)
                        continue

                    # Main thread: AF extract + YOLO (holds GPU).
                    err = payload.get("error")
                    if err:
                        log.warning("skipping %s: %s", payload["file"], err)
                        shm_pool.release(shm_name)
                        counters["skipped"] += 1
                        progress.update(1)
                        continue

                    # Construct the zero-copy ndarray view from the SHM
                    # region the worker just wrote into.
                    if "shm_name" in payload:
                        try:
                            buf = shm_pool.buffer(payload["shm_name"])
                            rgb_view = np.ndarray(
                                payload["rgb_shape"],
                                dtype=np.dtype(payload["rgb_dtype"]),
                                buffer=buf,
                            )
                            payload["rgb"] = rgb_view
                        except Exception as exc:  # noqa: BLE001
                            log.warning(
                                "shm view failed for %s: %s", file_path, exc
                            )
                            shm_pool.release(shm_name)
                            counters["skipped"] += 1
                            progress.update(1)
                            continue

                    try:
                        precomp = precompute_detections(
                            payload["rgb"],
                            payload["exif"],
                            cfg,
                            detector=detector,
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.warning("precompute failed for %s: %s", file_path, exc)
                        shm_pool.release(shm_name)
                        counters["skipped"] += 1
                        progress.update(1)
                        continue

                    # Backpressure: bound the sharpness queue so RGB arrays
                    # don't pile up while writes catch up.
                    while len(sharp_pending) >= in_flight_sharp_cap:
                        _drain_sharp_one(write_pool)

                    # Sharpness thread: sharpness compute + build write
                    # packet. Single worker keeps CSV order deterministic.
                    sf = sharp_pool.submit(
                        _run_sharpness_only,
                        payload,
                        cfg,
                        out_dir=out_dir,
                        want_html=want_html,
                        counters=counters,
                        thumb_used=thumb_used,
                        detector=detector,
                        precomputed=precomp,
                    )
                    sharp_pending.append((sf, shm_name))

                    # refill backpressure window
                    while cursor < len(todo) and len(pending) < in_flight_cap:
                        if stop_requested["flag"]:
                            break
                        nf = todo[cursor]
                        _prefetch_at(cursor + prefetch_lookahead)
                        next_shm = shm_pool.acquire()
                        fut2 = pool.submit(_worker_decode, str(nf), next_shm)
                        pending[fut2] = (cursor, next_shm)
                        cursor += 1

            # Drain remaining sharpness tasks before exiting — each one
            # hands its packet to the write pool.
            while sharp_pending:
                _drain_sharp_one(write_pool)
            # Then drain remaining writes.
            while write_pending:
                _drain_write_one()

            if stop_requested["flag"]:
                pool.shutdown(wait=False, cancel_futures=True)
    finally:
        shm_pool.close()

    progress.close()
    return EXIT_OK


def _run_pooled_seq_io(
    todo: list[Path],
    cfg: Config,
    csv_path: Path,
    db_path: Path,
    out_dir: Path,
    *,
    want_csv: bool,
    want_html: bool,
    want_json: bool,
    want_sqlite: bool,
    run_id: str,
    run_ts: str,
    counters: Counter[str],
    thumb_used: set[str],
    thumb_lookup: dict[str, str],
    stop_requested: dict[str, bool],
    detector: Any = None,
) -> int:
    """Sequential-IO variant of ``_run_pooled`` for rotational HDDs.

    A single reader thread reads files in strict cursor order into a pool
    of raw-bytes SHM regions. Decode workers consume those bytes via
    ``rawpy.imread(BytesIO(...))`` — no per-worker disk I/O. The HDD sees
    one read stream, jumping head-tax disappears, sequential throughput
    can climb from ~40 MB/s seek-bound to ~150 MB/s.

    The post-decode pipeline (YOLO + sharpness + writes) is identical to
    ``_run_pooled``; only the file→worker dispatch differs.
    """
    in_flight_cap = cfg.workers + 2
    in_flight_sharp_cap = 2
    in_flight_write_cap = 2
    progress = _make_progress(len(todo))

    # Pending decode futures: maps the future to the cursor index, raw_shm
    # name (None for oversized files using the direct-path fallback), and
    # rgb_shm name. Raw_shm is released as soon as the decode completes;
    # rgb_shm stays through sharpness then write.
    pending: dict[Future, tuple[int, str | None, str]] = {}
    sharp_pending: deque[tuple[Future, str]] = deque()
    write_pending: deque[Future] = deque()

    from ..core.check import precompute_detections

    n_rgb_regions = in_flight_cap + in_flight_sharp_cap + 1
    rgb_shm_pool = ShmPool(n_regions=n_rgb_regions, size_bytes=_MAX_RGB_BYTES)
    # Raw-bytes pool: workers + 2 keeps the reader at most 2 files ahead
    # of the decoders. Memory ≈ (workers + 2) × _MAX_RAW_BYTES.
    n_raw_regions = cfg.workers + 2
    raw_shm_pool = ShmPool(n_regions=n_raw_regions, size_bytes=_MAX_RAW_BYTES)

    # Bounded queue between reader and main. Capacity matches the raw
    # SHM pool so the reader never piles up behind itself.
    ready_queue: _queue_mod.Queue = _queue_mod.Queue(maxsize=n_raw_regions + 1)
    reader_stop = threading.Event()
    reader = threading.Thread(
        target=reader_thread,
        args=(todo, ready_queue, raw_shm_pool, reader_stop),
        name="birdeye-reader",
        daemon=True,
    )

    def _drain_write_one() -> None:
        if not write_pending:
            return
        wf = write_pending.popleft()
        try:
            wf.result()
        except Exception as exc:  # noqa: BLE001
            log.warning("write task failed: %s", exc)
        progress.update(1)

    def _drain_sharp_one(write_pool: ThreadPoolExecutor) -> None:
        if not sharp_pending:
            return
        sf, rgb_shm_name = sharp_pending.popleft()
        write_packet: dict[str, Any] | None = None
        try:
            write_packet = sf.result()
        except Exception as exc:  # noqa: BLE001
            log.warning("sharpness task failed: %s", exc)
        rgb_shm_pool.release(rgb_shm_name)
        if write_packet is None:
            progress.update(1)
            return
        while len(write_pending) >= in_flight_write_cap:
            _drain_write_one()
        wf = write_pool.submit(
            _run_writes,
            write_packet,
            cfg,
            csv_path,
            db_path,
            want_csv=want_csv,
            want_html=want_html,
            want_json=want_json,
            want_sqlite=want_sqlite,
            run_id=run_id,
            run_ts=run_ts,
            counters=counters,
            thumb_lookup=thumb_lookup,
        )
        write_pending.append(wf)

    def _drain_one_decode(write_pool: ThreadPoolExecutor) -> None:
        """Wait for one decode to finish, do post-decode processing
        (release raw_shm, YOLO, submit sharpness)."""
        done_set, _ = wait(pending, return_when=FIRST_COMPLETED, timeout=0.5)
        if not done_set:
            return
        for fut in sorted(done_set, key=lambda f: pending[f][0]):
            idx, raw_shm_name, rgb_shm_name = pending.pop(fut)
            file_path = todo[idx]
            # The worker has read raw_shm (if any) and is done with it.
            # Oversized files use the direct-path fallback with no raw_shm.
            if raw_shm_name is not None:
                raw_shm_pool.release(raw_shm_name)
            try:
                payload = fut.result()
            except Exception as exc:  # noqa: BLE001
                log.warning("worker crashed on %s: %s", file_path, exc)
                rgb_shm_pool.release(rgb_shm_name)
                counters["skipped"] += 1
                progress.update(1)
                continue

            err = payload.get("error")
            if err:
                log.warning("skipping %s: %s", payload["file"], err)
                rgb_shm_pool.release(rgb_shm_name)
                counters["skipped"] += 1
                progress.update(1)
                continue

            if "shm_name" not in payload:
                log.warning("worker returned no shm_name for %s", file_path)
                rgb_shm_pool.release(rgb_shm_name)
                counters["skipped"] += 1
                progress.update(1)
                continue

            try:
                buf = rgb_shm_pool.buffer(payload["shm_name"])
                rgb_view = np.ndarray(
                    payload["rgb_shape"],
                    dtype=np.dtype(payload["rgb_dtype"]),
                    buffer=buf,
                )
                payload["rgb"] = rgb_view
            except Exception as exc:  # noqa: BLE001
                log.warning("shm view failed for %s: %s", file_path, exc)
                rgb_shm_pool.release(rgb_shm_name)
                counters["skipped"] += 1
                progress.update(1)
                continue

            try:
                precomp = precompute_detections(
                    payload["rgb"], payload["exif"], cfg, detector=detector,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("precompute failed for %s: %s", file_path, exc)
                rgb_shm_pool.release(rgb_shm_name)
                counters["skipped"] += 1
                progress.update(1)
                continue

            while len(sharp_pending) >= in_flight_sharp_cap:
                _drain_sharp_one(write_pool)

            sf = sharp_pool.submit(
                _run_sharpness_only,
                payload,
                cfg,
                out_dir=out_dir,
                want_html=want_html,
                counters=counters,
                thumb_used=thumb_used,
                detector=detector,
                precomputed=precomp,
            )
            sharp_pending.append((sf, rgb_shm_name))

    ctx = get_context("spawn")
    try:
        reader.start()
        with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx) as pool, \
                ThreadPoolExecutor(max_workers=1) as sharp_pool, \
                ThreadPoolExecutor(max_workers=1) as write_pool:
            reader_done = False
            while not reader_done or pending:
                if stop_requested["flag"]:
                    reader_stop.set()
                    break

                # Pull next ready file from the reader, but only if we
                # have an rgb_shm slot AND room in the decode pool.
                if not reader_done and len(pending) < in_flight_cap:
                    try:
                        item = ready_queue.get(timeout=0.5)
                    except _queue_mod.Empty:
                        item = None
                    if item is READER_SENTINEL:
                        reader_done = True
                    elif item is not None:
                        if item["error"] == OVERSIZED_SENTINEL:
                            # File too large for the raw_shm slot — dispatch
                            # via the direct-path worker so it can stream
                            # the file itself. Sony A1 II uncompressed
                            # ARWs (>100 MB) hit this path; CR3s do not.
                            log.info(
                                "file %s exceeds raw_shm slot; using "
                                "direct-path decoder for this one",
                                item["path"],
                            )
                            rgb_shm_name = rgb_shm_pool.acquire()
                            fut = pool.submit(
                                _worker_decode,
                                str(item["path"]),
                                rgb_shm_name,
                            )
                            # No raw_shm to release; pass a sentinel for
                            # the second tuple slot.
                            pending[fut] = (
                                item["cursor"],
                                None,  # no raw_shm
                                rgb_shm_name,
                            )
                        elif item["error"] is not None:
                            log.warning(
                                "skipping %s: %s", item["path"], item["error"]
                            )
                            counters["skipped"] += 1
                            progress.update(1)
                        else:
                            rgb_shm_name = rgb_shm_pool.acquire()
                            fut = pool.submit(
                                _worker_decode_from_shm,
                                str(item["path"]),
                                item["shm_name"],
                                item["n_bytes"],
                                rgb_shm_name,
                            )
                            pending[fut] = (
                                item["cursor"],
                                item["shm_name"],
                                rgb_shm_name,
                            )
                elif pending:
                    _drain_one_decode(write_pool)

                # When pool is full, also drain one decode to make room.
                if len(pending) >= in_flight_cap:
                    _drain_one_decode(write_pool)

            # Drain any remaining decodes.
            while pending:
                if stop_requested["flag"]:
                    break
                _drain_one_decode(write_pool)

            while sharp_pending:
                _drain_sharp_one(write_pool)
            while write_pending:
                _drain_write_one()

            if stop_requested["flag"]:
                pool.shutdown(wait=False, cancel_futures=True)
    finally:
        reader_stop.set()
        # Drain any pending sentinel/items so the reader thread exits.
        try:
            while True:
                ready_queue.get_nowait()
        except _queue_mod.Empty:
            pass
        reader.join(timeout=5.0)
        rgb_shm_pool.close()
        raw_shm_pool.close()

    progress.close()
    return EXIT_OK


def _make_progress(total: int):
    """Return a tqdm-like progress bar wrapped to be stderr-only and
    silently degrade when tqdm is unavailable."""
    try:
        from tqdm import tqdm
    except ImportError:
        class _Noop:
            def update(self, _n: int = 1) -> None: ...
            def close(self) -> None: ...
        return _Noop()
    return tqdm(total=total, file=sys.stderr, unit="img", dynamic_ncols=True)


__all__ = [
    "run_batch",
    "resolve_out_dir",
    "_worker_decode",
    "_process_payload",
    "_build_detector",
]
