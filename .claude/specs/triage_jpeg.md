# Feature: Embedded-JPEG triage to skip libraw demosaic on no-bird files

## Goal

On the batch hot path, extract the embedded full-res JPEG preview from each RAW via `rawpy.RawPy.extract_thumb()`, run YOLO on a downsampled decode of that preview at a permissive confidence threshold, and short-circuit the file to `verdict="no_detection"` when triage is confident there is no bird. Files that pass triage continue through the existing demosaic → main-thread YOLO → sharpness → write pipeline with verdicts **bit-identical** to today's output. Triage is opt-in (`--triage`, default off), applies only to the batch path (`birdeye batch …`), and is structurally biased toward "do the full work" so that no bird-present file gets mislabeled `no_detection`.

The target lever: on the user's 2503-file shoot, ~40-60% of frames are bird-empty (burst tails, scene checks, accidental triggers) and currently pay the full ~2.4 s libraw demosaic + ~330 ms HDD read + ~106 ms full-res YOLO before being marked `no_detection`. If triage at <100 ms per file catches that population without false negatives, the batch run finishes ~30-50% sooner on the bird-empty subset.

## Non-goals

- **No change to `birdeye check FILE`** (single-image). Triage is batch-only. Phase 1 surface stays frozen per CLAUDE.md "Single-image `check` command is unaffected."
- **No change to the oversized-ARW worker fallback** (`worker_decode`, the >128 MB path). Triage is implemented in the seq-io hot path only; oversized files skip triage.
- **No change to focus-score math, AF adapter, output schemas, exit codes, or existing CLI flags.** New columns/fields are additive (`triage_skipped: bool`) and default to `false` on every existing row.
- **No new external dependencies.** Uses `rawpy.extract_thumb()` + `PIL.Image.draft()` already in the stack.
- **No silent skips.** Triage-skipped files appear in every output sink (CSV, HTML, JSON sidecar, SQLite) with `verdict="no_detection"` and `triage_skipped=true`. Failures inside the triage path fall through to the full pipeline — never drop a file.
- **No focus-quality decision based on triage.** Triage answers "is there a bird here at all"; never "is the bird in focus." AF point presence is irrelevant to triage's skip decision (CLAUDE.md anchor: "AF point ≠ focus quality").
- **No change to the YOLO model selection or full-path inference settings** (still `yolov8l@1280` by default, full-path `conf=0.25`).

## Hard constraints (reviewer enforces)

1. **`--triage` off → bit-identical output.** With `--triage` (and `cfg.triage`) off, every CSV row, every SQLite row, every HTML card, every JSON sidecar must equal the pre-change output for the same input set. The new `triage_skipped` column is present but always `false`. Tester runs `tests/integration/test_triage_off_parity.py` against `examples/raw/` and diffs full output against a baseline captured pre-change.

2. **`--triage` on → verdicts bit-identical on every file the full path would have detected a bird in.** No file that today would land on `perfect` / `good` / `soft` / `missed` may be triage-skipped to `no_detection`. Enforced by the ship-gate harness (criterion § 6.12): recall = (files marked bird-present by triage path) / (files marked bird-present by full path) must equal 100% on `examples/raw/`.

3. **Triage-skipped files appear in every output sink with `verdict="no_detection"` and `triage_skipped=true`.** No silent skips, no missing rows. Tester verifies row counts match input count under both `--triage` and `--no-triage`.

4. **`focus_score` is `None` (CSV blank) on triage-skipped rows**, matching today's no-detection behavior — the sharpness stage was never run. Reviewer greps `output/csv_writer.py` for the existing `None`-handling and confirms it's used.

5. **Triage failures fall through to the full path.** If `extract_thumb()` returns no JPEG, raises, or PIL fails to decode, the worker proceeds to the existing libraw decode path without raising. A counter `counters["triage_extract_failed"]` is incremented for audit. The file's eventual verdict is decided by the full path exactly as today.

6. **Worker import surface unchanged.** Workers MUST NOT import `ultralytics` / `torch`. The triage YOLO call runs in the **main process** (which already holds the YOLO model per `docs/PERFORMANCE.md` § 1: "Main thread owns YOLO. Only one process can hold a CUDA context affordably"). The worker emits the embedded JPEG bytes into the existing result dict; main decodes + runs triage YOLO and decides whether to dispatch the full decode. See § 4 for the architecture decision and the cost analysis that motivates it. This preserves criterion 13 of the Phase-2 spec.

7. **`metrics/` does no I/O.** Triage code lives in `pipeline/` and uses helpers from `io/raw.py`. No new imports into `metrics/`.

8. **Channel order RGB end-to-end, coordinates `(x, y)` top-left origin.** PIL decodes via `.convert("RGB")`; never `cv2.imread`.

9. **Single-image `check` path makes zero new function calls.** Reviewer greps `core/check.py::check_focus` and confirms no triage import. Tester asserts that a `check FILE` run with `triage=True` in the config silently ignores it (config field is loaded; check command never reads it).

10. **No new exit codes.** Triage-related errors map to existing codes: extract failure → falls through (no error code change), config validation error → existing `ConfigError` path.

11. **The CLAUDE.md anchor about workers not importing ultralytics is preserved.** This spec does NOT amend that anchor. See § 4.

## Inputs

- **CLI:** new flag pair `--triage` / `--no-triage` on `birdeye batch` only. No flag on `birdeye check` or `birdeye config show` beyond the field appearing in the resolved config display.
- **Config:** new field `triage: bool = False` in `Config`. Loaded from TOML key `triage`, env var `BIRDEYE_TRIAGE` (true/false/1/0), CLI flag. Validation: bool only.
- **Tunables (config + env + CLI, all with defaults):**
  - `triage_imgsz: int = 640` — YOLO input size for triage pass. Env `BIRDEYE_TRIAGE_IMGSZ`. CLI `--triage-imgsz`. Validation: `≥320, ≤1280, multiple of 32`. Default chosen to keep triage <100 ms on GPU.
  - `triage_conf: float = 0.10` — confidence threshold below which we declare "no bird, skip." Env `BIRDEYE_TRIAGE_CONF`. CLI `--triage-conf`. Validation: `0.0 < x < 1.0`. Default **deliberately lower than the full-path `conf=0.25`** so any "maybe-a-bird" signal falls through to the full path. See assumption A2 for the calibration argument.
  - `triage_near_miss_log: float = 0.05` — files whose max preview-YOLO confidence is between `triage_near_miss_log` and `triage_conf` (i.e. seen but below skip threshold) are logged to stderr at WARNING with `(file, max_conf)`. Helps the user post-audit "what almost got skipped." Env `BIRDEYE_TRIAGE_NEAR_MISS_LOG`, CLI `--triage-near-miss-log`. Off when set to `0.0`.
  - `triage_in_flight_cap: int = 2` — extra raw_shm slots reserved for triage-passed files awaiting full-decode re-dispatch. See § 4.5. Env `BIRDEYE_TRIAGE_IN_FLIGHT_CAP`. Validation: `≥1`.

- **Per-file inputs to triage (inside the pipeline):** the embedded JPEG preview bytes returned by `rawpy.RawPy.extract_thumb()` on the worker, then decoded to RGB ndarray on the main process via `PIL.Image.open(BytesIO(jpeg))` + `.draft("RGB", (triage_imgsz*2, triage_imgsz*2))` + `.load()` + `.convert("RGB")` + `np.asarray`. Decoded size is the JPEG's libjpeg DCT-scaled dimension nearest to but ≥ the hint (typically 1/4 size: 8192×5464 → 2048×1366). See § 4.2 for the actual numbers measured on `examples/raw/`.

- **Out of triage's input set:** no AF data, no EXIF — triage looks at pixels only. (AF and EXIF are still parsed by the worker for the full path, regardless of triage outcome — they're needed for triage-skipped rows so the audit column `af_present` can still be populated, see § 5.4.)

## Outputs

### Per-row output (CSV, SQLite, JSON sidecar, HTML)

Existing columns + one new column:

- **`triage_skipped: bool`** — `true` only when the row was decided by the triage short-circuit. `false` for: (a) all rows in a run with `--no-triage`, (b) rows where triage extraction failed and the full path ran, (c) rows where triage detected a candidate and the full path ran. Reviewer grep-confirms exactly one place sets it to `true` (the triage short-circuit branch in `_run_pooled_seq_io`).

- On triage-skipped rows: `verdict="no_detection"`, `focus_score=None` (CSV blank, JSON null), `confidence=None`, `lens` / `aperture` / `shutter` / `iso` populated from EXIF (the worker still parsed EXIF before triage decided — see § 4.3 ordering), `af_present` populated from EXIF, all detection-specific fields (eye_x, eye_y, bbox) are absent/None.

### Counters (logged at end of run)

Extends existing `Counter[str]`:

- `triage_skipped: int` — count of files short-circuited by triage.
- `triage_passed: int` — count of files where triage detected a candidate and the full path ran.
- `triage_extract_failed: int` — count of files where `extract_thumb()` or PIL decode raised; fell through to the full path.
- `triage_near_miss: int` — count of files with max preview-YOLO confidence in `[triage_near_miss_log, triage_conf)`.

End-of-run summary line additions (only when `cfg.triage`):

```
triage: 1247 skipped, 1256 passed, 3 extract-failed, 14 near-miss
```

### Profile-stages additions (`--profile-stages` only)

New stamps emitted per cursor when triage is on:

- `t_triage_extract_start`, `t_triage_extract_done` — worker-side: `extract_thumb()` call duration.
- `t_triage_decode_start`, `t_triage_decode_done` — main-side: PIL draft-mode JPEG → ndarray.
- `t_triage_yolo_start`, `t_triage_yolo_done` — main-side: triage YOLO inference.
- `triage_skipped: bool` — also written into the row.
- `triage_max_conf: float | None` — max bird confidence from triage YOLO; `None` if extract failed.

Derived rows added by `profile.py::_derive_durations`:

- `triage_extract` = `t_triage_extract_done - t_triage_extract_start`
- `triage_decode` = `t_triage_decode_done - t_triage_decode_start`
- `triage_yolo` = `t_triage_yolo_done - t_triage_yolo_start`
- `triage_total` = sum of the three when present.

The existing `decode_proc`, `decode_wall` rows on triage-skipped files are absent (NaN), since the worker never runs `_postprocess_and_preview` on those files. Tester verifies `profile.csv` handles this without ValueError.

### Validation harness output

New CLI subcommand (or module entry point): `python -m birdeye.validate_triage <dir>`. Prints to stdout:

```
files: 9
full path detections: 9 / 9 (100.0%)
triage path detections: 9 / 9 (100.0%)
recall: 100.0%   # = triage_birds / full_birds
disagreements: 0
```

If `disagreements > 0`, prints the file list with `(file, full_verdict, triage_verdict, triage_max_conf)`. Exit code 0 if recall == 100%, exit code 2 if recall < 100% (signals ship-gate violation).

## Architecture (§ 4) — where triage runs and why

### 4.1 The dispatch problem

The naive idea — "have the worker also run YOLO so the file never has to round-trip back to main when triage skips" — breaks the slim-worker contract (`docs/PERFORMANCE.md` § 1 and the Phase-2 criterion). Workers would import `ultralytics` + `torch` + a CUDA context per worker, which is the exact thing the architecture has spent two phases avoiding. Memory per worker grows by ~1.5 GB; CUDA context contention is real.

The other extreme — "worker just snapshots the embedded JPEG bytes, main does everything" — requires a structural change to the seq-io pool: today the worker enters `worker_decode_from_shm` and only returns after the full demosaic. We do not want to demosaic on files that triage will skip.

### 4.2 Adopted architecture: worker emits preview, full decode is deferred

The worker `worker_decode_from_shm` is split into two callable modes by an added boolean parameter `triage_first: bool`:

- **`triage_first=False`** (current behavior, when `cfg.triage` is off): no change. Worker does EXIF + full demosaic + preview-bytes capture + rgb_shm write, returns the full payload. The "decoded RGB sits in rgb_shm" contract holds.

- **`triage_first=True`** (when `cfg.triage` is on): worker does
  1. `raw_obj = _open_raw_from_bytes(raw_bytes)`
  2. `exif = build_exif_from_raw(raw_obj, raw_bytes)` (same as today)
  3. `thumb = raw_obj.extract_thumb()` → keep only the `.data` (JPEG bytes) when `format == ThumbFormat.JPEG`. When format != JPEG or it raises, set `triage_extract_failed=True` and continue to step 5.
  4. On success: **stop. Close `raw_obj`. Do not demosaic.** Return a partial payload: `{file, mtime, size, exif, triage_jpeg_bytes, triage_extract_failed=False, rgb_shm_name=None, …}` — no rgb in rgb_shm yet.
  5. On extract failure: demosaic now via `_postprocess_and_preview(raw_obj, "<bytes>")`, fill rgb_shm, return the full payload as today with `triage_extract_failed=True`.

The main thread, on receiving a triage-mode payload:

- If `triage_extract_failed` is True → already-decoded path; treat exactly as today's full-path payload. Done.
- If `triage_jpeg_bytes` is present → decode JPEG via `PIL.Image.open(BytesIO(triage_jpeg_bytes))` + `.draft("RGB", (triage_imgsz*2, triage_imgsz*2))` + `.load()` + `np.asarray(.convert("RGB"))`. Run triage YOLO on the resulting ndarray (~2048×1366 typical, see § 4.4) with `imgsz=triage_imgsz`, `conf=triage_conf`. Take `max_conf = max(d.confidence for d in detections)` or `0.0` if empty.
  - If `max_conf >= triage_conf` → "bird-present candidate". **Re-dispatch** the same file to the worker pool with `triage_first=False` for full decode. The worker re-attaches the original raw_shm region (which the reader filled and which is held by the main process until the full path completes — see § 4.5) and runs the full pipeline as today.
  - If `max_conf < triage_conf` → skip. Build a `FocusResult` with `verdict="no_detection"`, `focus_score=None`, EXIF-derived fields populated, `triage_skipped=True`, and hand it to the write thread.
  - If `triage_near_miss_log <= max_conf < triage_conf` → log at WARNING `"triage near-miss: %s max_conf=%.3f"` and increment `triage_near_miss` counter, in addition to skipping.

### 4.3 Cost analysis: why this beats running YOLO in the worker

Numbers measured on `examples/raw/4L3A0006.CR3` using the project's `.venv`:

| step | per-file cost | where |
|---|---|---|
| `_open_raw_from_bytes` (rawpy.imread of BytesIO) | ~4 ms | worker (already done today) |
| `build_exif_from_raw` | ~3 ms | worker (already done today) |
| `extract_thumb()` | ~6 ms | worker (new in triage mode) |
| Pickle 4 MB triage_jpeg_bytes back to main | ~5 ms | IPC (new) |
| `PIL.Image.draft + load + convert + asarray` (target 2048×1366) | ~70 ms | main (new) |
| Triage YOLO inference @ imgsz=640 on GPU | ~30 ms (estimated) | main (new) |
| **Triage path total (skip case)** | **~115 ms** | |
| **Today's full path on the same no-bird file** | **~2700 ms** (read + decode + yolo + sharpness) | |

For the bird-present case (preview YOLO detects), the file pays the triage cost AND the full path → ~115 ms extra. With bird-empty fraction `p` and per-file save `S = 2700 - 115 = 2585 ms`, expected savings per file is `p * S - (1-p) * 115`. At `p = 0.5`, savings = `1293 - 57 = 1236 ms / file`; on a 2503-file shoot at ~2.55 img/s today, that's a wall-clock reduction from ~17 min to ~11 min. At `p = 0.2` it's still net positive (savings = 517 - 92 = 425 ms/file). At `p = 0.05` the savings shrink to ~20 ms / file ≈ break-even. The default-off flag means low-bird-empty shoots aren't penalized.

Running YOLO in the worker instead would save only the ~5 ms pickle of triage_jpeg_bytes and the ~70 ms PIL decode (if we sent ndarray instead of bytes through SHM). Cost: 1.5 GB × workers extra RAM, CUDA-context contention, breaking the slim-worker contract. **Not worth it.**

### 4.4 Embedded JPEG dimensions on `examples/raw/`

Inspected via `rawpy.extract_thumb()` + `PIL.Image.open`:

```
4L3A0006.CR3: JPEG 8192x5464 5611KB
4L3A0250.CR3: JPEG 8192x5464 4140KB
4L3A6854.CR3: JPEG 8192x5464 3852KB
4L3A7090.CR3: JPEG 8192x5464 3753KB
4L3A8766.CR3: JPEG 8192x5464 5178KB
4L3A9134.CR3: JPEG 8192x5464 3915KB
4L3A9501.CR3: JPEG 8192x5464 2462KB
4L3A9700.CR3: JPEG 8192x5464 4651KB
4L3A9900.CR3: JPEG 8192x5464 3249KB
```

All 9 examples embed the **full-res 8192×5464 JPEG** (the same dimensions libraw produces from the raw bayer pattern, modulo crop). Average size 4.1 MB. Using `PIL.Image.draft("RGB", (1280, 1280))` selects the libjpeg-native 1/4-scale (2048×1366) decode and brings JPEG → ndarray time from ~280 ms to ~70 ms. At triage `imgsz=640`, ultralytics will further downscale internally; 2048×1366 → 640 is a 3.2:1 ratio. **The recall-on-preview claim is an assumption (A4) that the validation harness verifies on the live examples set; recall < 100% blocks ship.**

Sony ARW behavior is **not validated in this repo** (no ARW in `examples/raw/`). Same risk-flag pattern as the libraw_exif spec § 9: implementation runs `extract_thumb()` for all RAW vendors; if Sony returns a non-JPEG `ThumbFormat`, treat as `triage_extract_failed` and fall through. Recorded as assumption A6.

### 4.5 raw_shm lifetime change (subtle, but reviewable)

Today: `_run_pooled_seq_io` reader fills a `raw_shm` slot, hands it to a worker, the worker reads the bytes and returns; the slot is immediately freed back to the pool for the next file. The worker's `bytes(raw_shm.buf[:raw_size])` snapshot at `worker.py:205` is what permits this.

In triage mode, when triage decides "bird-present, re-dispatch full decode": we re-call the worker with the same raw_shm slot, OR we accept the in-worker `bytes()` snapshot lives only inside the first call. **Two options:**

- **Option L (Leak-and-refresh):** main keeps the raw_shm slot reserved until the full-decode call returns. This adds one slot's worth of memory (~128 MB) per file in flight for triage round-trip. The SHM pool size grows from `workers+2` to `workers+2 + triage_in_flight_cap` (new config field, default `2`). Reader stalls if pool is full.

- **Option R (Re-read):** main releases the raw_shm slot immediately after the worker returns triage_jpeg_bytes; on full-decode re-dispatch, the reader re-reads the same file from disk. Doubles I/O for triage-passed files. On HDD this is a disaster (turns the reader-bound throughput into a 2× throttle for the bird-present fraction).

**Adopted: Option L.** Cost is bounded (default 2 extra slots = 256 MB extra RAM) and predictable; re-reading the file would defeat the entire triage benefit on HDD. Implementation note in `pipeline/batch.py::_init_pools` (or equivalent allocation site): when `cfg.triage`, allocate `raw_shm_pool` with `workers + 2 + cfg.triage_in_flight_cap` slots.

Reviewer's structural check: count `raw_shm_pool.size()` calls before and after, and verify the increment is gated by `cfg.triage`.

## Module layout + signatures (§ 5)

### 5.1 Modified module: `src/birdeye/pipeline/worker.py`

Signature change to `worker_decode_from_shm`:

```python
def worker_decode_from_shm(
    file_str: str,
    raw_shm_name: str,
    raw_size: int,
    rgb_shm_name: str | None,  # was: str. None when triage_first=True and triage extract succeeds.
    *,
    triage_first: bool = False,  # new
) -> dict[str, Any]:
    """When *triage_first* is True, attempt embedded-JPEG extraction and
    return early (with `triage_jpeg_bytes` populated, no rgb decoded).
    On extract failure, fall through to the full demosaic path and return
    with `triage_extract_failed=True`. When False (default), behavior
    unchanged."""
```

Returned dict additions (triage mode):
- `triage_jpeg_bytes: bytes | None` — JPEG bytes of the embedded preview, or None if extraction failed.
- `triage_extract_failed: bool` — True if extract failed OR thumb format wasn't JPEG.
- `triage_extract_s: float` — wall time of `extract_thumb()`, for profile-stages.

The worker MUST NOT import `ultralytics`, `torch`, or `PIL` at module top level. PIL is already loaded by the main process; the worker's existing imports are fine. The triage JPEG bytes are emitted as-is — no PIL on the worker.

### 5.2 Modified module: `src/birdeye/pipeline/batch.py`

`_run_pooled_seq_io` gets a new branch in its dispatch loop:

```python
# Pseudo-code, not literal:
if cfg.triage and not record.is_oversized:
    fut = pool.submit(worker_decode_from_shm, ..., triage_first=True)
    payload = fut.result()
    if payload.get("triage_jpeg_bytes") is not None:
        triage_arr = _decode_triage_preview(payload["triage_jpeg_bytes"], cfg.triage_imgsz)
        max_conf = _run_triage_yolo(detector, triage_arr, cfg)
        if max_conf < cfg.triage_conf:
            if cfg.triage_near_miss_log <= max_conf:
                log.warning("triage near-miss: %s max_conf=%.3f", record.path, max_conf)
                counters["triage_near_miss"] += 1
            counters["triage_skipped"] += 1
            result = build_triage_skipped_result(record.path, payload["exif"], max_conf)
            write_pool.submit(_run_writes, _build_triage_write_packet(result, payload, ...), ...)
            continue
        else:
            counters["triage_passed"] += 1
            # Re-dispatch full decode on the same raw_shm slot.
            fut2 = pool.submit(worker_decode_from_shm, ..., triage_first=False)
            payload = fut2.result()
            # Fall through to the normal precompute_detections + sharpness + writes.
    elif payload.get("triage_extract_failed"):
        counters["triage_extract_failed"] += 1
        # payload already contains the full decode (worker fell through internally).
        # Fall through to the normal precompute_detections + sharpness + writes.
```

Two new private helpers in `batch.py`:

```python
def _decode_triage_preview(jpeg_bytes: bytes, target_size: int) -> np.ndarray:
    """PIL draft-mode JPEG decode. Returns uint8 RGB ndarray.

    Hint passed to .draft() is (target_size*2, target_size*2) — libjpeg picks
    the nearest DCT scale (1, 1/2, 1/4, 1/8) that satisfies the hint. Result
    is typically 2048×1366 for an 8192-wide Canon CR3 preview at target_size=640.
    """

def _run_triage_yolo(detector, rgb: np.ndarray, cfg: Config) -> float:
    """Run a single YOLO inference with imgsz=cfg.triage_imgsz and conf=cfg.triage_conf.
    Returns max bird confidence (0.0 if no detections).

    Uses the existing detector (already loaded for the full path) — no separate
    model instance, no extra GPU memory. The detector is invoked via a thin
    wrapper that accepts ad-hoc imgsz/conf without polluting cfg state.
    """
```

`_run_triage_yolo` requires a small addition to `detect/bird_detector.py`: a new method `detect_with_overrides(rgb, *, imgsz, conf) -> list[Detection]` that bypasses the constructor-fixed `_imgsz` / `_conf`. Same underlying `self._model(...)` call; no model reload. Reviewer confirms no second YOLO model is loaded.

### 5.3 Modified module: `src/birdeye/config.py`

New fields on `Config`:

```python
triage: bool = False
triage_imgsz: int = 640
triage_conf: float = 0.10
triage_near_miss_log: float = 0.05
triage_in_flight_cap: int = 2
```

Env mappings added to `_ENV_KEYS`. Validators added per existing pattern (`triage_imgsz`: int multiple-of-32 in [320, 1280]; `triage_conf`: float in (0, 1); `triage_near_miss_log`: float in [0, triage_conf]; `triage_in_flight_cap`: int ≥ 1).

### 5.4 Modified module: `src/birdeye/core/check.py`

New helper:

```python
def build_triage_skipped_result(
    path: Path,
    exif: dict[str, Any],
    triage_max_conf: float,
) -> FocusResult:
    """Construct a FocusResult for a file the triage path short-circuited.

    Sets verdict="no_detection", focus_score=None, confidence=None.
    Populates lens/aperture/shutter/iso/af_present from EXIF (so the audit
    column af_present is honest for triage-skipped rows). Adds note
    "triage skipped (max_conf=%.3f < %.3f)" % (max_conf, cfg.triage_conf).
    Sets the new `triage_skipped=True` flag on the FocusResult.
    """
```

`FocusResult` gains one field: `triage_skipped: bool = False`. Default ensures every existing construction site keeps `triage_skipped=False` without changes. Reviewer verifies via grep that only `build_triage_skipped_result` sets it to `True`.

### 5.5 Modified module: `src/birdeye/output/{csv_writer.py, sqlite_store.py, json_sidecar.py, html.py}`

- CSV: add `triage_skipped` column to the header tuple and the row tuple. Existing columns unchanged. Bool serialized as the lowercase string `"false"` / `"true"` consistent with `str(bool).lower()` (or match any pre-existing bool column convention — reviewer verifies one form is chosen and used uniformly).
- SQLite: add `triage_skipped INTEGER DEFAULT 0` column; migrate existing DBs via `ALTER TABLE results ADD COLUMN triage_skipped INTEGER DEFAULT 0` on first open. Wrap in `try/except sqlite3.OperationalError` (column-already-exists path is fine).
- JSON sidecar: add `"triage_skipped": false` field.
- HTML: add a small "triage-skipped" badge on cards where the flag is true (purely informational; no layout breakage).

Reviewer checklist: every output sink has the same `triage_skipped` field name, same bool semantics. No two sinks disagree on type.

### 5.6 New module: `src/birdeye/validate_triage.py`

Module entry point: `python -m birdeye.validate_triage <dir>`. Optionally also registered as a console script.

```python
def validate(input_dir: Path, cfg: Config) -> ValidationReport:
    """Run batch twice on the same input directory:
       (a) with cfg.triage = False  → records full-path verdicts
       (b) with cfg.triage = True   → records triage-path verdicts
    Compare per-file. Report:
       - files processed
       - bird-present count by each path
       - recall = triage_birds / full_birds
       - list of disagreements
    Exit code 0 if recall == 100% AND no full-path bird is triage-skipped.
    Exit code 2 otherwise (ship-gate violation).
    """
```

Output format spelled out in § Outputs / "Validation harness output."

### 5.7 Unmodified

- `core/check.py::check_focus` (single-image entry) — silently ignores `cfg.triage`.
- `io/exif.py`, `io/exif_from_raw.py`, `io/makernote_af.py` — no changes.
- `pipeline/reader.py` — no changes; reader still fills raw_shm slots the same way.
- `metrics/` — no changes.
- All AF adapter code — no changes.

## Acceptance criteria (§ 6)

All testable, all pytest-able, all numeric where applicable.

1. **Existing tests pass.** `pytest tests/` reports zero regressions on the existing 335 tests.

2. **`--no-triage` parity (the integration gate).** New test `tests/integration/test_triage_off_parity.py`: capture today's CSV output for `examples/raw/` via `birdeye batch --no-triage --output csv,sqlite,json --out-dir <tmpdir>`; assert it matches a pre-change baseline byte-for-byte except for one allowed delta — a single new column `triage_skipped` valued `false` on every row. Run with `--workers 2`. Run twice (warm + cold-cache simulated by varying input order) and assert identical.

3. **Triage-skipped row schema correctness.** New test `tests/integration/test_triage_skipped_row_shape.py`: feed a real CR3 with monkey-patched triage YOLO returning `[]` always; assert the CSV row for that file has `verdict="no_detection"`, `focus_score` blank, `triage_skipped=true`, AND `aperture` / `shutter` / `iso` populated (EXIF wasn't skipped).

4. **Triage-pass full-path identity.** New test `tests/integration/test_triage_pass_full_path.py`: on `examples/raw/` with `--triage`, monkey-patch the triage YOLO to always return `max_conf = 0.9` (forces every file to pass triage). Assert all 9 rows have `triage_skipped=false` AND `focus_score` matches the pre-change baseline (the `_BASELINE` from `tests/unit/test_focus_score_baseline.py`) within `|delta| < 1e-6`. Confirms re-dispatched full decode is identical to today's path.

5. **Triage near-miss logging.** New test `tests/unit/test_triage_near_miss.py`: monkey-patch triage YOLO to return `max_conf = 0.07` for a specific file with `cfg.triage_conf = 0.10` and `cfg.triage_near_miss_log = 0.05`. Assert: (a) the file is triage-skipped (verdict no_detection), (b) `counters["triage_near_miss"] == 1`, (c) a WARNING log line containing the file name and `0.07` is emitted.

6. **Extract failure falls through.** New test `tests/integration/test_triage_extract_failure.py`: monkey-patch `rawpy.RawPy.extract_thumb` to raise `rawpy.LibRawNoThumbnailError` (or equivalent). Assert: (a) the file lands in the output with the SAME focus_score as the baseline (full path ran), (b) `triage_skipped=false`, (c) `counters["triage_extract_failed"] == 1`.

7. **Workers do not import ultralytics.** New test `tests/integration/test_worker_no_ultralytics_in_triage.py`: invoke `worker_decode_from_shm(..., triage_first=True)` on a CR3 from `examples/raw/` in a spawned subprocess; assert `"ultralytics" not in sys.modules` AND `"torch" not in sys.modules` after the call (snapshot returned via the worker's result dict, or via a parallel `multiprocessing.Process` whose stdout reports `sys.modules` keys). Preserves criterion 13.

8. **Triage performance budget.** New test `tests/unit/test_triage_performance.py`: feed a real `examples/raw/4L3A0006.CR3` embedded JPEG through `_decode_triage_preview` + (mock-fast, returns `[]` immediately) triage YOLO. Assert end-to-end < 200 ms on a typical CI box (the 100 ms target stated in § 4.3 is for the user's HW; the test asserts a generous CI bound).

9. **Profile-stages emits triage rows.** New test `tests/integration/test_triage_profile_stages.py`: run `birdeye batch --triage --profile-stages` against a 3-file subset of `examples/raw/`; assert `profile.csv` has columns `triage_extract`, `triage_decode`, `triage_yolo`, `triage_total`, `triage_skipped`, `triage_max_conf`. Assert at least one row has finite (non-NaN) values in those columns.

10. **Counters reported.** New test `tests/integration/test_triage_counters.py`: run with `--triage`, capture the stderr summary line, assert it contains the substring `"triage: "` with the four sub-counts.

11. **Single-image `check` ignores triage.** New test `tests/unit/test_check_focus_ignores_triage.py`: set `cfg.triage = True`, call `check_focus(path, cfg)`; assert the result is identical (all fields, including `triage_skipped=False`) to a `cfg.triage = False` run, AND assert the import graph reachable from `check_focus` contains no triage helper symbols (`sys.modules` keys snapshot).

12. **Ship gate: 100% recall on `examples/raw/`.** Run `python -m birdeye.validate_triage examples/raw/`. Assert exit code 0 AND the printed `recall: 100.0%` line is present. Tester runs this in CI. **A recall <100% blocks the merge.**

13. **Config precedence.** New test `tests/unit/test_triage_config_precedence.py`: TOML sets `triage = false`; env `BIRDEYE_TRIAGE=true`; CLI passes `--no-triage`. Assert CLI wins (final `cfg.triage == False`). Same shape for `triage_conf`.

14. **`triage_in_flight_cap` SHM allocation.** New test `tests/unit/test_triage_shm_pool_size.py`: instantiate the pipeline with `cfg.triage=True, workers=4, triage_in_flight_cap=2`; assert `raw_shm_pool.size() == 4+2+2 == 8`. With `cfg.triage=False`, size is `4+2 == 6`.

15. **Ruff clean.** `ruff check src/ tests/` reports zero new issues.

## Edge cases the implementation MUST handle (§ 7)

- **Embedded thumb is not JPEG.** `rawpy.ThumbFormat` may be `BITMAP` (rare, some early ARW firmware). Treat as `triage_extract_failed=True`, fall through.
- **Embedded thumb is missing.** `rawpy.LibRawNoThumbnailError` raised by `extract_thumb()`. Fall through.
- **JPEG bytes are corrupt / truncated.** `PIL.UnidentifiedImageError` or `OSError` from `Image.open`. Catch on the main thread, fall through (re-dispatch full decode on the still-held raw_shm slot).
- **Embedded thumb is unexpectedly small.** Some Sony bodies (and Canon CR2 if it ever reaches the path) embed a 160×120 thumbnail. After PIL draft decode, if the resulting ndarray has `min(h, w) < 320`, treat as triage-unsafe and fall through. Threshold tunable (assumption A5).
- **GPU OOM on triage YOLO.** Catch `torch.cuda.OutOfMemoryError`; log, fall through. (Should be impossible at imgsz=640, but the catch costs nothing.)
- **`raw_shm_pool` exhausted during triage in-flight.** Reader stalls waiting for a slot — already the existing backpressure mechanism. With the extra `triage_in_flight_cap` slots, this is unchanged in topology.
- **Concurrent re-dispatch ordering.** Two triage-passed files re-dispatched to the worker pool may complete out of order. The existing write thread + cursor-keyed reorder mechanism already handles this for the full path; reviewer verifies the same path applies to re-dispatched files.
- **Triage YOLO on a tiny preview.** YOLOv8 accepts inputs ≥ 32×32; we guarantee min 320 via the fall-through rule above, so this is fine. Documented for future.
- **Oversized RAW (>128 MB).** Goes through the legacy `worker_decode` path, which never enters `worker_decode_from_shm`. Triage is skipped for these. Reviewer verifies via `cfg.triage` being read only in the `_run_pooled_seq_io` branch.
- **`af_present` on triage-skipped rows.** EXIF is parsed by the worker before triage decides → `extract_af_point(exif)` is available in `build_triage_skipped_result` and populates `af_present`. The user can later audit "this triage-skipped file actually had an AF point on a bird" by filtering CSV for `triage_skipped=true AND af_present=true`.
- **`extract_thumb()` returns a non-Canon-vendor thumbnail format on rare bodies.** Fall through (rule: when in doubt, do the full work).
- **Resume mode + triage.** If the user resumes a partial run, previously-processed files (in resume cache) are skipped exactly as today; triage doesn't change resume semantics.

## Explicit assumptions (§ 8) — recorded; reviewer / tester may push back

- **A1.** Canon R5 / R7 CR3 files embed the full-res ~8192×5464 JPEG. Verified on all 9 examples in `examples/raw/`. R7 is assumed to behave identically (same MakerNote schema, same embedded preview convention per exiftool Canon.pm); not fixture-validated.

- **A2.** `triage_conf = 0.10` (vs full-path `conf = 0.25`) is conservative enough that no bird-present file detected by the full path is missed by triage. The reasoning: YOLO confidence on the embedded JPEG at imgsz=640 will be slightly lower than on the libraw-demosaiced full-res input at imgsz=1280 (smaller effective resolution, JPEG compression artifacts), so the threshold drops proportionally. The validation harness (§ 5.6) is the empirical check. If recall < 100%, the spec lowers `triage_conf` to 0.05 and re-runs; if still failing, triage is structurally unfit for distant birds at this resolution and the feature ships disabled by default (which it already is).

- **A3.** `PIL.Image.draft("RGB", (1280, 1280))` reliably triggers libjpeg's DCT-scale fast path on the embedded JPEGs, producing a 2048×1366 ndarray in ~70 ms. Verified on `4L3A0006.CR3`. If a particular JPEG's `draft()` returns a smaller/larger size than expected, the YOLO call still runs (ultralytics resizes internally); throughput would change but correctness wouldn't.

- **A4.** YOLO recall on the 2048×1366 downsampled preview at imgsz=640 ≥ recall on the 8192×5464 full-res at imgsz=1280 for the bird sizes present in `examples/raw/`. This is the load-bearing assumption that the validation harness (criterion 12) tests directly. Initial calibration uses the user's own reference set; production guarantee is only as strong as that set's coverage of the user's shooting style. **Documented residual risk: birds smaller than ~50 px at full-res may be triage-missed if the validation harness's coverage gaps include them.** The user has explicitly said "no degradation" — so if validation shows misses, the feature is held until calibration succeeds.

- **A5.** Min preview side after PIL draft decode is ≥ 320 px on supported Canon bodies. If smaller (rare/old firmware), fall through. Threshold value (320) is a guess based on YOLO's stride-32 requirement; reviewer may push back.

- **A6.** Sony ARW behavior on `extract_thumb()` is **unvalidated in this repo** (no ARW in examples). Documented as `TODO(sony-fixture)` in code. The fall-through path on `triage_extract_failed=True` means Sony files are correctly handled (they pay the triage extract cost ~10 ms then full path), just without the speedup benefit until a Sony fixture is added.

- **A7.** The `detect_with_overrides(rgb, imgsz, conf)` method on `BirdDetector` doesn't trigger model reload — ultralytics's `YOLO()(...)` call accepts per-call `imgsz` and `conf` kwargs without state change. Verified by reading `bird_detector.py:71-78` (the existing `self._model(..., imgsz=self._imgsz, conf=self._conf, ...)` call); the new method passes overrides into the same call.

- **A8.** Re-dispatching the same file to the worker pool with the same raw_shm slot is safe (no concurrent mutation): the slot is in the "checked-out" state for the entire triage round-trip; main never returns it to the pool until after the full-decode re-dispatch completes.

- **A9.** Triage YOLO on the main thread serializes with the full-path YOLO. They share the GPU. At triage's ~30 ms per file and full-path's ~106 ms per file, the GPU is doing ~136 ms of YOLO per file in mixed mode vs ~106 ms today — extra ~30 ms is well under the per-file budget gained by skipping demosaic on no-bird files.

- **A10.** No measurable accuracy delta from running YOLO at `imgsz=640` on a 2048×1366 source vs at `imgsz=1280` on an 8192×5464 source for the *triage decision only* (i.e., "is there a bird at all"). The full path still uses 1280 for the final classification and bbox; triage's bbox is discarded.

## Risk + mitigation (§ 9)

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Triage misses a bird the full path catches (recall <100%) | medium | high (verdict degradation) | Ship gate (criterion 12). Feature is opt-in. If recall < 100%, lower `triage_conf` first; if still failing, hold the feature. User has explicitly said "no degradation." |
| Embedded JPEG is significantly less accurate than libraw demosaic for tiny/distant birds | medium | high | Same as above. Distant-bird coverage in `examples/raw/` should ideally be expanded before the calibration run; if not, validation harness output names specific files for the user to inspect. |
| Sony ARW path uncalibrated | high | low (fall-through is safe) | Documented assumption A6. Sony files pay ~10 ms extract overhead then full path. No data loss. |
| GPU contention from triage YOLO + full-path YOLO mixed | low | low | Both run on main thread, serialized. No new CUDA context. § 4.3 cost analysis. |
| Extra 256 MB RAM for the +2 raw_shm slots | low | low | Documented assumption; user's box has 29 GB. Not a regression for low-RAM users since feature is opt-in. |
| Re-dispatch ordering breaks CSV row order | low | medium | Existing cursor-based reorder mechanism in `_run_pooled_seq_io` handles it; reviewer verifies. |
| Misuse: user enables triage on a high-bird-density shoot | medium | low | Net throughput regression bounded at ~115 ms × N. User can re-disable; default off. |
| `PIL.Image.draft()` mode unsupported by an environment's libjpeg build | low | low | If draft fails to downsize, PIL falls back to full decode (~280 ms vs 70 ms). Slower triage but correct. |
| `extract_thumb()` is slow on some unknown body (>50 ms) | low | low | Profile-stages exposes `triage_extract` row; user can audit. If extract dominates triage cost on a body, falling through is still net-neutral. |
| New CSV column breaks user's downstream parsers | low | medium | New column is appended (not inserted mid-row). Reviewer confirms via header diff. JSON sidecar gets a new optional key. Standard additive change. |

## Test plan handed to the test-engineer (§ 10)

Files to add (paths under `tests/`):

1. `tests/integration/test_triage_off_parity.py` — § 6.2.
2. `tests/integration/test_triage_skipped_row_shape.py` — § 6.3.
3. `tests/integration/test_triage_pass_full_path.py` — § 6.4.
4. `tests/unit/test_triage_near_miss.py` — § 6.5.
5. `tests/integration/test_triage_extract_failure.py` — § 6.6.
6. `tests/integration/test_worker_no_ultralytics_in_triage.py` — § 6.7.
7. `tests/unit/test_triage_performance.py` — § 6.8.
8. `tests/integration/test_triage_profile_stages.py` — § 6.9.
9. `tests/integration/test_triage_counters.py` — § 6.10.
10. `tests/unit/test_check_focus_ignores_triage.py` — § 6.11.
11. `tests/unit/test_triage_config_precedence.py` — § 6.13.
12. `tests/unit/test_triage_shm_pool_size.py` — § 6.14.
13. `tests/integration/test_validate_triage_recall.py` — § 6.12. Wraps `validate_triage.validate(examples/raw/)`. Skip if rawpy / ultralytics / CUDA missing.

Skip markers reuse the existing `_has_real_deps()` pattern from `test_focus_score_baseline.py`.

## Out of scope (§ 11)

- Two-pass triage (running a small fast model first then yolov8l on candidates). Future spec.
- Triage on the single-image `birdeye check FILE` command.
- Triage on the oversized-ARW fallback path.
- Reusing the embedded preview as the full-resolution YOLO input (would change focus-score math — full-path correctness requires libraw demosaic for the sharpness measurement, which operates on a small AF-centered crop of the libraw output, not the JPEG).
- Per-file dynamic `triage_conf` (e.g., conf-from-AF-presence). Triage decision must remain about pixels only.
- HTML "triage skipped" filter UI. The badge is there; the filter is future work.
- Adjusting CLAUDE.md's "workers stay slim" anchor. This spec preserves it.

## Suggested approach (non-binding hint to the coder)

- Land `Config` fields + validators first; add `--triage` flag and confirm `birdeye config show` reflects it under all three precedence sources.
- Add `BirdDetector.detect_with_overrides(rgb, imgsz, conf)`. Smoke-test it returns a list.
- Add `worker_decode_from_shm(..., triage_first=True)` branch with the early-return-on-JPEG behavior; unit-test it with a CR3 from `examples/raw/`.
- Add `_decode_triage_preview` + `_run_triage_yolo` in `batch.py`. Unit-test against a captured embedded JPEG.
- Wire the dispatch loop in `_run_pooled_seq_io`. Now is when re-dispatch ordering and SHM slot lifetime get real — test with `--workers 2 --triage` on `examples/raw/` and watch for deadlocks.
- Add `FocusResult.triage_skipped` + `build_triage_skipped_result`. Wire CSV / SQLite / JSON / HTML.
- Add `validate_triage.py`. **Run it on `examples/raw/`. Confirm 100% recall. This is the ship gate.** If recall <100%, drop `triage_conf` to 0.05 and re-run; if still <100%, do NOT ship — return to the analyst.
- Add profile-stages stamps last (purely instrumentation; verify they don't crash when triage off).
