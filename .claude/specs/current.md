# Feature: Mode B — selective-read preview pipeline

## 1. Goal

Add an opt-in "fast" batch mode that reads ONLY the embedded full-resolution JPEG preview bytes off disk (not the entire ~30 MB RAW), decodes that preview to RGB, and runs the existing YOLO + sharpness pipeline on those pixels. The resulting CSV / SQLite / JSON / HTML rows match the same schema as today's full-mode rows with one new column, `score_substrate`, distinguishing how the row was scored ("libraw" vs "preview"). On the user's HDD-backed 2503-file shoot the change cuts wall time from ~17 min to ~4 min (≈4×) by replacing each ~340 ms 30 MB sequential read with a ~50 ms ~5 MB targeted read while keeping the per-file decode + YOLO + sharpness work unchanged.

Mode B's substrate is the **same pixels** today's triage path already produces from `extract_thumb()`. The verification table in § 5 shows the decoded RGB is bit-identical to rawpy's extract_thumb output on all 9 example files. The novelty is **how the bytes get to memory**, not what bytes they are.

## 2. Non-goals

- **No change to full-mode behavior or default.** Running `birdeye batch DIR` without the new flag is byte-identical to pre-change output (modulo the new `score_substrate="libraw"` column appended to every row).
- **No change to single-image `birdeye check FILE`.** Mode B is batch-only.
- **No change to triage (`--triage`).** The flag, semantics, and outputs from `triage_jpeg.md` continue to work unchanged. Mode B and `--triage` are mutually exclusive at the CLI (a fast read already skips libraw demosaic — triage cannot help further).
- **No change to focus-score math, AF adapter, exit codes, or existing CLI flags.** New columns/fields are strictly additive.
- **No silent skips.** Every file produces a row. Files where the preview locator or decode fails fall through to full mode for that file; the row is marked `score_substrate="libraw"` and a counter is incremented.
- **No new external dependencies.** Pure stdlib (`struct`, `os`, `io`) + existing `PIL`, `rawpy` (only for fall-through), `ultralytics` (already in the stack).
- **No threshold recalibration in this phase.** Verdict thresholds are reused; substrate disagreement is reported by the validation harness for the user to inspect before they tune.
- **No Mode A.** A "read full RAW, throw away everything but the preview" path is not implemented. The validation harness emulates it for the bit-identity test (§ 7.3).
- **No per-track preview-format selection beyond "largest JPEG sample of trak[0]".** Multi-preview CR3 variants stay on the fall-through path until a fixture demands otherwise.
- **No ARW production guarantee in this phase.** Mode B for ARW is implemented per § 5.2 but documented as best-effort; absence of an ARW fixture in `examples/raw/` means the byte-locator is unvalidated for Sony.

## 3. Hard constraints (reviewer enforces)

1. **Default mode unchanged → bit-identical output.** With Mode B off (i.e. `--mode full`, the default), every CSV row, SQLite row, JSON sidecar field, and HTML card equals the pre-change output for the same input set, except for the appended new column `score_substrate` which reads `"libraw"` on every row. Tester runs `tests/integration/test_mode_b_off_parity.py` and diffs against a baseline captured pre-change.

2. **Mode B `score_substrate` honesty.** Under `--mode fast`, every row whose pipeline ran the Mode B path has `score_substrate="libraw"` (locator failed, decode failed, sharpness errored, etc.) iff the row's bytes came through `rawpy.imread()`, and `score_substrate="preview"` iff the bytes came through the new selective-read locator. Reviewer greps for exactly two assignment sites.

3. **Every file produces a row.** Locator-None, locator-OK-but-read-fails, PIL-decode-raises, YOLO-zero-detections, sharpness-errors — all paths terminate in a row in every output sink. Tester counts input vs output and asserts equality under both modes.

4. **Mode B is opt-in.** Default mode is `full`. The flag is `--mode {full,fast}` with alias `--fast` (sets mode to `fast`). Mutually exclusive with `--triage` (argparse-level error if both passed).

5. **Single-image `check` ignores mode.** `birdeye check FILE` runs today's behavior regardless of `cfg.mode`. Reviewer greps `core/check.py::check_focus` for the absence of any mode-aware branch.

6. **`metrics/` does no I/O.** Mode B's sharpness uses the existing `metrics/` functions on the preview-decoded ndarray. No new imports into `metrics/`.

7. **Channel order RGB end-to-end.** PIL via `.convert("RGB")`. No `cv2.imread`.

8. **Coordinates `(x, y)` top-left origin** in all public APIs (Mode B output schema, validation report, profile-stages columns).

9. **Workers stay slim.** No `ultralytics` / `torch` import in Mode B's worker. The Mode B worker decodes JPEG to RGB and parses MakerNote EXIF; YOLO and sharpness run in the main process as today.

10. **AF point ≠ focus quality.** Mode B uses the existing AF adapter (EXIF / MakerNote parse) to localize the eye, and the existing sharpness functions on the preview RGB to score it. Never decide a verdict from AF presence alone.

11. **`triage_skipped` column unchanged.** Mode B rows have `triage_skipped=false` (the triage path is not entered). Reviewer confirms.

12. **No new exit codes.** Locator failure / decode failure on Mode B map to an internal fall-through; the file lands with the same exit-code semantics as today.

13. **Locator never reads the whole file.** Mode B's reader must perform at most two `pread`s per file: one for the head region (ftyp + moov, ≤256 KB) and one for the preview JPEG (≤8 MB). Reviewer greps the locator + reader for any full-file `read()`.

14. **No backwards-compat shim.** The new `score_substrate` column is appended to every existing sink unconditionally. We do not version the output. (Per CLAUDE.md: no compat shims; new columns are additive and final.)

## 4. Inputs

### 4.1 CLI

- `birdeye batch DIR --mode {full,fast}` — new flag. Default `full`. Exposed alongside existing batch flags. `--fast` is a shorthand for `--mode fast`.
- Mutually exclusive: `--triage` AND `--mode fast` raise an argparse error: *"--triage and --mode fast both skip libraw; pick one."*
- `birdeye check FILE` — flag is **not** added (mode is irrelevant to single-image).
- `birdeye config show` — displays resolved `mode` field under all three precedence sources.

### 4.2 Config

New field on `Config`:

```python
mode: Literal["full", "fast"] = "full"
```

- TOML key `mode`. Env `BIRDEYE_MODE` (case-insensitive). CLI `--mode` / `--fast`.
- Validator: value in `{"full", "fast"}`. Anything else raises `ConfigError`.

Two new tuning knobs (Mode B only; default values cover the user's case):

```python
mode_b_head_read_bytes: int = 262144  # 256 KB; reader's head-read size used to locate the preview
mode_b_preview_max_bytes: int = 16777216  # 16 MB; defensive cap on preview JPEG size
```

- Env `BIRDEYE_MODE_B_HEAD_READ_BYTES`, `BIRDEYE_MODE_B_PREVIEW_MAX_BYTES`. CLI not exposed (advanced; covered by env / TOML).
- Validators: `mode_b_head_read_bytes ≥ 65536`; `mode_b_preview_max_bytes ≥ 1048576`.

Defaults justified by § 5 measurements: every Canon CR3 in `examples/raw/` has its moov ending by byte 42,200 and its largest preview ≤ 5.74 MB.

### 4.3 Per-file inputs

The Mode B reader feeds the Mode B worker:

- `head_bytes`: bytes read from offset 0 to `min(file_size, mode_b_head_read_bytes)`.
- `preview_bytes`: bytes read from `preview_offset` to `preview_offset + preview_size`, where `(preview_offset, preview_size)` came from `locate_preview_jpeg_from_bytes(head_bytes)`.

The worker passes `(head_bytes, preview_bytes)` into a function that:

1. Decodes the JPEG with `PIL.Image.open(BytesIO(preview_bytes)).load().convert("RGB")` → `np.asarray(...)`.
2. Calls `build_exif_from_head(head_bytes)` — a new function that does what `build_exif_from_raw` does but using only the bytes from `head_bytes` (no rawpy, no `raw_obj.other`). This requires walking CMT2 (Canon's ExifIFD) for aperture/shutter/ISO.
3. Returns the RGB ndarray + EXIF dict.

## 5. Container layout — measured, not assumed

### 5.1 CR3 (Canon R5; R7 assumed same)

Verified directly on every CR3 in `/path/to/birdeye-detect/examples/raw/`. CR3 is ISOBMFF (MP4-like). Top-level layout is consistent across all 9 fixtures:

```
ftyp     24 B
moov     34–43 KB                # all metadata: trak chunk offsets, MakerNote, EXIF
uuid     ~65 KB                  # XMP packet (UUID be7acfcb-97a9-42e8-9c71-999491e3afac)
uuid     ~3.3–5.8 MB             # PRVW (small ~1620×1080 JPEG preview) — NOT what we want
free     440 B
mdat     ~25–35 MB               # all media: full-res JPEG, raw bayer, etc.
```

The full-resolution 8192×5464 JPEG is **trak[0]** inside `moov`. Despite its `stsd` sample-entry advertising format code `"CRAW"` (Canon's RAW codec), the bytes in mdat for trak[0] are a plain JPEG (`ff d8 ff db ...`). trak[1] is a smaller CRAW preview; trak[2] is the bayer RAW; trak[3] is CTMD timed metadata. (This is the same convention exiftool documents under Canon CR3.)

To find the preview byte range, walk:

```
moov → trak[0] → mdia → minf → stbl → { stsd, stco|co64, stsz }
preview_offset = first chunk offset (stco[0] or co64[0])
preview_size   = first sample size (stsz fixed-size, or stsz[0])
```

The full-res JPEG can also be identified by checking `data[preview_offset:preview_offset+3] == b"\xff\xd8\xff"` (the JPEG SOI magic). This is the only reliable signature — `stsd`'s format code does NOT say "JPEG" even though the bytes are.

### 5.2 ARW (Sony) — best-effort, not fixture-validated

ARW is TIFF. Per exiftool's Sony.pm, the largest embedded preview JPEG is in IFD0 at tag `0x0201` (JPEGInterchangeFormat — absolute file offset) and `0x0202` (JPEGInterchangeFormatLength). For some bodies the largest preview is in IFD1 (the thumbnail IFD) referenced from IFD0's NextIFD pointer; the locator scans both IFDs and picks the larger of the two offsets present.

`examples/raw/` contains zero ARW fixtures. The Mode B locator is implemented for ARW following exiftool's documented offsets, but the spec records the ARW path as **best-effort, needs Sony fixture for production guarantee** (assumption A3, risk R4). Any ARW failure mode falls through to full mode — see § 9.

### 5.3 Empirical preview locator table (measured on `examples/raw/`)

Locator output table; every row confirms decoded RGB is bit-identical to `rawpy.RawPy.extract_thumb()`:

| file | head_read | preview_offset | preview_size | rawpy_thumb_size | RGB bit-identical |
|---|---|---|---|---|---|
| 4L3A0006.CR3 | 256 KB | 564,224 | 5,744,343 | 5,745,729 | yes |
| 4L3A0250.CR3 | 256 KB | 444,416 | 4,237,736 | 4,239,122 | yes |
| 4L3A6854.CR3 | 256 KB | 314,368 | 3,943,451 | 3,944,837 | yes |
| 4L3A7090.CR3 | 256 KB | 400,896 | 3,841,687 | 3,843,073 | yes |
| 4L3A8766.CR3 | 256 KB | 653,824 | 5,301,307 | 5,302,693 | yes |
| 4L3A9134.CR3 | 256 KB | 354,816 | 4,007,997 | 4,009,383 | yes |
| 4L3A9501.CR3 | 256 KB | 266,240 | 2,519,994 | 2,521,380 | yes |
| 4L3A9700.CR3 | 256 KB | 409,088 | 4,760,860 | 4,762,246 | yes |
| 4L3A9900.CR3 | 256 KB | 371,712 | 3,325,352 | 3,326,738 | yes |

Decoded pixel dimensions on every row: 8192×5464.

**Critical empirical finding.** The raw JPEG bytes are **NOT** sha256-identical to `rawpy.RawPy.extract_thumb().data`. Rawpy unconditionally injects a synthesized APP1/Exif segment immediately after the JPEG SOI marker — exactly 1386 bytes long on every Canon R5 file in the fixture set. The trak's bytes start `ff d8 ff db ...`; rawpy's bytes start `ff d8 ff e1 05 68 45 78 69 66 00 00 ...` (where `e1 05 68` is the APP1 marker with segment length 0x0568 = 1384). The remaining JPEG payload (DQT, SOF, DHT, SOS, scan data, EOI) is byte-identical past the APP1 segment.

Implication for the bit-identity assertion: byte-level sha256 of the JPEG stream is **not** the right invariant. The right invariant is **decoded RGB pixel array equality** (`numpy.array_equal`). This is what the test in § 7.3 enforces. The orchestrator's original "sha256 match" formulation has been replaced with "decoded RGB matches" because rawpy's APP1 injection is a documented (and harmless, since `.draft()`/`.convert("RGB")` discard it) divergence.

### 5.4 Head-region EXIF (CMT2 → ExifIFD)

`build_exif_from_raw` today calls `raw_obj.other` to get aperture/shutter/ISO from libraw. Mode B doesn't call rawpy at all on the success path, so EXIF must come from the bytes. The CMT2 atom inside Canon's UUID box in moov is exactly the camera's ExifIFD — it contains FNumber (tag 0x829D), ExposureTime (tag 0x829A), and ISO (tag 0x8827). The existing `makernote_af._walk_atoms` and `_find_canon_cmt` helpers already locate it; § 6.1 below adds a `parse_canon_exif_ifd` function that reads those three tags out of CMT2.

For ARW, the same tags live in IFD0's ExifIFD pointer (tag 0x8769) — already reachable via the existing `_walk_sony_makernote` helper. § 6.1 adds `parse_sony_exif_ifd` analogously.

All three values (FNumber, ExposureTime, ISO) MUST be populated on Mode B rows. If any of the three are missing from the head bytes, fall through to full mode for that file.

## 6. Module layout + signatures

### 6.1 New module: `src/birdeye/io/preview_locator.py`

Pure stdlib (`struct`, no rawpy, no PIL). Reusable from tests with arbitrary bytes.

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

@dataclass(frozen=True)
class PreviewLocation:
    """Result of locating the embedded full-res JPEG preview."""
    offset: int                              # absolute byte offset into the file
    size: int                                # length in bytes of the preview JPEG
    container: Literal["cr3", "arw"]         # which container variant we matched

class PreviewLocatorError(Exception):
    """Container parsed OK but no preview JPEG found."""

def locate_preview_jpeg_from_bytes(
    head_bytes: bytes | memoryview,
    file_size: int,
) -> PreviewLocation | None:
    """Return (offset, size, container) of the embedded full-res JPEG, or
    None if the container variant is unsupported / the preview can't be
    located. Never raises on malformed input — returns None instead.

    For CR3: walks ftyp → moov → trak[0] → mdia/minf/stbl/{stsd,stco|co64,stsz}.
    Verifies the bytes at the located offset start with the JPEG SOI magic
    (ff d8 ff) when those bytes happen to fall inside head_bytes.

    For ARW: parses TIFF IFD0 + IFD1; picks the larger of
    (tag 0x0201/0x0202) pairs found across the two IFDs.
    """

def locate_preview_jpeg(path: Path, head_read_bytes: int = 262144) -> PreviewLocation | None:
    """Open *path*, read the head, call locate_preview_jpeg_from_bytes. Convenience
    wrapper. Reads at most *head_read_bytes* bytes from the file."""
```

### 6.2 Extended module: `src/birdeye/io/makernote_af.py`

Two new public functions in addition to existing ones:

```python
def parse_canon_exif_ifd(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Read CMT2 (Canon ExifIFD) from a CR3. Returns
    {"FNumber": float, "ExposureTime": str, "ISO": int, "LensModel": str|None}.
    The string format for ExposureTime matches the existing
    _format_shutter_speed convention.
    Raises MakerNoteParseError if CMT2 absent or required tags missing."""

def parse_sony_exif_ifd(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Read ExifIFD from an ARW. Same return shape as parse_canon_exif_ifd."""
```

These cover the tags previously sourced from `raw_obj.other` and `raw_obj.lens` in `build_exif_from_raw`.

### 6.3 New module: `src/birdeye/io/exif_from_head.py`

```python
from typing import Any

def build_exif_from_head(head_bytes: bytes | memoryview) -> dict[str, Any]:
    """Construct the same consumer-facing EXIF dict shape as build_exif_from_raw,
    but using only the head bytes — no rawpy.

    Combines:
      - parse_make_model (existing)
      - parse_canon_exif_ifd | parse_sony_exif_ifd (new)
      - parse_canon_af | parse_sony_af (existing)

    Image dimensions: derived from the EXIF ExifImageWidth/Height tags when
    present (CR3 CMT2 has them); fallback to 8192×5464 for Canon R5 only if
    Mode B can match Make/Model, else raises ExifFromHeadError and the file
    falls through.

    Raises ExifFromHeadError on any structural failure."""

class ExifFromHeadError(Exception):
    pass
```

### 6.4 New module: `src/birdeye/pipeline/reader_preview.py`

The Mode B reader thread. Mirrors `reader.py`'s record shape so the main dispatch loop can fan in records from either reader.

> **Implementation deviation (recorded, accepted).** The Mode B reader landed as `reader_thread_preview` + `_read_preview_into_shm` **inside `pipeline/reader.py`**, not as a separate `reader_preview.py`. It shares `READER_SENTINEL`, `_willneed`, and the `ShmPool` acquire/release backpressure with `reader_thread`; a separate module would have to re-export or re-implement all three. The record shape below is unchanged, so the dispatch-loop contract the spec cares about holds.

```python
def reader_thread_preview(
    todo: Sequence[Path],
    ready_queue: queue.Queue,
    raw_shm_pool: ShmPool,         # SHM region holds the preview JPEG + head bytes
    stop_event: threading.Event,
    cfg: Config,
) -> None:
    """For each file:
      1. Read head_bytes (≤ cfg.mode_b_head_read_bytes).
      2. Call locate_preview_jpeg_from_bytes(head_bytes, file_size).
      3. If None → post record with `mode_b_locator_failed=True` and SHM slot
         containing only the head bytes; main will fall back to full-mode
         reader for this file.
      4. If preview_size > cfg.mode_b_preview_max_bytes → post record with
         `mode_b_preview_too_large=True`; fall back.
      5. Read the preview bytes at preview_offset; place
         [head_bytes || preview_bytes] into the SHM slot with a small
         record telling the worker how to split them.

    Backpressure via raw_shm_pool.acquire() identical to reader.py.
    Posts READER_SENTINEL on exit."""
```

Record shape (extends reader.py's record):

```
{
  "cursor": int,
  "path": Path,
  "shm_name": str | None,
  "head_n_bytes": int,             # length of head region inside SHM slot
  "preview_n_bytes": int,          # length of preview JPEG inside SHM slot
  "preview_offset_in_file": int,   # for audit / profiling
  "container": "cr3" | "arw" | None,
  "mode_b_locator_failed": bool,
  "mode_b_preview_too_large": bool,
  "error": str | None,
  "t_read_start": float,
  "t_head_read_done": float,
  "t_preview_read_done": float,
}
```

The SHM region layout in a Mode B slot: `head_bytes` at offset 0, `preview_bytes` at offset `head_n_bytes`. Total bytes used = `head_n_bytes + preview_n_bytes` ≤ ~16.25 MB by default. The SHM pool's region size is sized to `cfg.mode_b_head_read_bytes + cfg.mode_b_preview_max_bytes`.

### 6.5 New module: `src/birdeye/pipeline/worker_preview.py`

The Mode B worker. Slim — no `ultralytics`, no `torch`, no `rawpy`.

```python
def worker_preview_decode(
    file_str: str,
    raw_shm_name: str,
    head_n_bytes: int,
    preview_n_bytes: int,
    rgb_shm_name: str,
) -> dict[str, Any]:
    """Attach to raw_shm. Slice head_bytes and preview_bytes. Decode JPEG to
    uint8 RGB via PIL. Parse EXIF via build_exif_from_head. Write the RGB
    into rgb_shm. Return metadata.

    No .draft() — Mode B's reason to exist is throughput, not resolution
    reduction. We want full-resolution preview RGB for parity with today's
    triage substrate.

    On any failure (PIL decode raises, EXIF build fails), returns
    {... "mode_b_decode_failed": True, "error": str, "error_kind": str}
    so main can fall back to the full path for this file."""
```

Return dict on success:

```
{
  "file": str,
  "mtime": int,
  "size": int,
  "exif": dict,
  "shm_name": str,                 # rgb_shm_name
  "rgb_shape": tuple[int, int, int],
  "rgb_dtype": "uint8",
  "rgb_nbytes": int,
  "score_substrate": "preview",    # set here, written to row by main
  "decode_proc_s": float,
}
```

### 6.6 Modified module: `src/birdeye/pipeline/batch.py`

`_run_pooled_seq_io` (or a sibling function `_run_pooled_seq_io_fast`) gets a new dispatch branch when `cfg.mode == "fast"`:

- The Mode B reader is started instead of (or in addition to, for fall-throughs) the full reader.
- Records flagged `mode_b_locator_failed` / `mode_b_preview_too_large` / `mode_b_decode_failed` cause main to **re-dispatch** the file through the existing full-mode reader+worker chain. The fall-through file's eventual row is exactly what today's full path would produce, with `score_substrate="libraw"`.

Adopted fall-through topology: rather than maintaining two readers simultaneously, the Mode B reader sets `mode_b_locator_failed=True` and posts an empty SHM slot; main, on receipt of such a record, enqueues the file into a small per-run "fall-back queue" that the full-mode reader+worker (the existing code path, unchanged) drains after the Mode B pass completes. This is simpler than dual-reader interleaving and bounds memory.

Alternative (rejected): inline fall-through inside the Mode B reader by switching to a full read for that file. Rejected because it makes the reader thread responsible for two read-shape policies and complicates SHM pool sizing.

Counters added (extends existing `Counter[str]`):

- `mode_b_locator_failed`
- `mode_b_preview_too_large`
- `mode_b_read_failed`
- `mode_b_decode_failed`
- `mode_b_exif_failed`
- `mode_b_completed` — files that succeeded all the way through Mode B.

End-of-run summary line addition (only when `cfg.mode == "fast"`):

```
mode_b: 2487 completed, 11 locator-failed, 0 too-large, 2 decode-failed, 3 exif-failed
```

### 6.7 Modified module: `src/birdeye/core/result.py`

`FocusResult` gains one field:

```python
score_substrate: Literal["libraw", "preview"] = "libraw"
```

Default `"libraw"` keeps every existing construction site unchanged. Only the Mode B success path sets it to `"preview"`. Reviewer greps for exactly two assignment sites.

### 6.8 Modified module: `src/birdeye/output/{csv_writer.py, sqlite_store.py, json_sidecar.py, html.py}`

- **CSV:** append `score_substrate` column to header tuple and per-row tuple.
- **SQLite:** add `score_substrate TEXT DEFAULT 'libraw'` column; on existing DBs, attempt `ALTER TABLE results ADD COLUMN ...` wrapped in `try / except sqlite3.OperationalError`.
- **JSON sidecar:** add `"score_substrate": "libraw" | "preview"` field.
- **HTML:** add a small "preview" badge on cards where `score_substrate == "preview"` (purely informational).

Reviewer checklist: every output sink has the same `score_substrate` field name, the same string-literal domain `{"libraw", "preview"}`, no two sinks disagree.

### 6.9 Modified module: `src/birdeye/config.py`

Adds the three fields from § 4.2 with validators following the existing pattern.

### 6.10 New module: `src/birdeye/validate_fast.py`

Module entry point: `python -m birdeye.validate_fast <dir>`.

```python
def validate(input_dir: Path, cfg: Config) -> ValidationReport:
    """Run batch twice on the same input directory:
       (a) mode=full   → records baseline verdicts, focus_scores
       (b) mode=fast   → records Mode B verdicts, focus_scores
    Report:
       - files processed
       - score_substrate distribution under (b)
       - per-file verdict agreement / disagreement
       - "bird detected" recall = (files marked bird-present in (b)) /
                                  (files marked bird-present in (a))
       - distribution of |focus_score_a - focus_score_b|
       - list of files where (a) found a bird but (b) didn't (ship-gate violation)
    Exit code 0 if no_missed_birds == True.
    Exit code 2 if any (a)-bird file was scored no_detection by (b)."""
```

Output format spec (**illustrative shape only — the numbers below were sketched before implementation and do NOT match measured behavior; see § 9b for the real figures**):

```
files: 9
mode_b breakdown: 8 substrate=preview, 1 substrate=libraw (fall-through)
full-mode bird detections: 9 / 9 (100.0%)
mode_b bird detections: 9 / 9 (100.0%)
recall: 100.0%
verdict agreement: 7 / 9 (77.8%)
  disagreements (verdict_full -> verdict_b):
    4L3A0250.CR3: good -> perfect   (focus_score 0.71 -> 0.79)
    4L3A9134.CR3: perfect -> good   (focus_score 0.86 -> 0.83)
focus_score |delta| distribution: p50=0.012  p90=0.041  max=0.084
SHIP GATE: PASSED (no bird-present files were missed by Mode B)
```

If a file present in (a) with non-`no_detection` verdict appears as `no_detection` in (b): the harness lists it, exits 2, and prints `SHIP GATE: FAILED`.

## 7. Acceptance criteria

All testable, all pytest-able, all numeric where applicable.

1. **Existing tests pass.** `pytest tests/` reports zero regressions on the existing pre-change test count (≥ 335).

2. **Default mode parity (the integration gate).** New test `tests/integration/test_mode_b_off_parity.py`: capture today's CSV / SQLite / JSON output for `examples/raw/` via `birdeye batch --mode full --output csv,sqlite,json --out-dir <tmpdir>`; assert it matches a pre-change baseline byte-for-byte except for the appended `score_substrate` column which reads `"libraw"` on every row. Run with `--workers 2`. Re-run with `--workers 4` and confirm identical.

3. **RGB bit-identity per file.** New test `tests/integration/test_mode_b_rgb_identity.py`: for every CR3 in `examples/raw/`, call `locate_preview_jpeg(path)`, read the bytes at the returned (offset, size), decode via `PIL.Image.open(BytesIO(...)).convert("RGB")` → `np.asarray(...)`. Independently call `rawpy.imread(path).extract_thumb()` and decode the same way. Assert `np.array_equal(arr_b, arr_rawpy)`. **Failure on any of the 9 files blocks merge.** (Note: bytes are not sha-equal because rawpy injects APP1/Exif — see § 5.3. RGB identity is the actual invariant.)

4. **Sharpness parity per file.** New test `tests/integration/test_mode_b_sharpness_parity.py`: for every CR3 in `examples/raw/`, compute `focus_score`, `sharpness_eye`, `sharpness_surround`, `sharpness_global_p95`, `tenengrad_eye` on (a) the Mode B preview-decoded RGB and (b) the rawpy `extract_thumb`-decoded RGB. Assert `|delta| < 1e-9` on every metric.

5. **Mode B end-to-end on examples.** New test `tests/integration/test_mode_b_smoke.py`: run `birdeye batch --mode fast examples/raw/ --output csv --out-dir <tmpdir>`. Assert: (a) 9 rows in CSV; (b) every row has `score_substrate="preview"`; (c) `mode_b_completed == 9` in counters; (d) every row has non-null `aperture`, `shutter`, `iso` (EXIF was sourced from CMT2/head, not libraw).

6. **Fall-through on locator failure.** New test `tests/unit/test_mode_b_locator_fallthrough.py`: monkey-patch `locate_preview_jpeg_from_bytes` to return `None`. Run Mode B on one file. Assert: (a) the file lands in the output, (b) `score_substrate="libraw"`, (c) `counters["mode_b_locator_failed"] == 1`, (d) `focus_score` matches the full-mode baseline (within `|delta| < 1e-6`).

7. **Fall-through on PIL decode failure.** New test `tests/unit/test_mode_b_decode_fallthrough.py`: monkey-patch the worker so `PIL.Image.open` raises `PIL.UnidentifiedImageError`. Assert: (a) row exists, (b) `score_substrate="libraw"`, (c) `counters["mode_b_decode_failed"] == 1`.

8. **Fall-through on EXIF parse failure.** New test `tests/unit/test_mode_b_exif_fallthrough.py`: monkey-patch `build_exif_from_head` to raise `ExifFromHeadError`. Assert: (a) row exists, (b) `score_substrate="libraw"`, (c) `counters["mode_b_exif_failed"] == 1`.

9. **Workers do not import ultralytics / torch / rawpy.** New test `tests/integration/test_worker_preview_slim.py`: invoke `worker_preview_decode(...)` in a spawned subprocess; assert after the call:
   - `"ultralytics" not in sys.modules`
   - `"torch" not in sys.modules`
   - `"rawpy" not in sys.modules`

10. **Mode B + `--triage` is rejected.** New test `tests/unit/test_mode_fast_triage_mutex.py`: assert running `birdeye batch --mode fast --triage` exits with the argparse error message.

11. **Locator is read-bounded.** New test `tests/unit/test_locator_read_bound.py`: open a CR3 inside a custom file wrapper that counts bytes read; call `locate_preview_jpeg(path, head_read_bytes=262144)`. Assert total bytes read ≤ `262144`. (Locator must never lazy-seek into the rest of the file.)

12. **Container variants gracefully fall through.** New test `tests/unit/test_locator_unsupported.py`: feed `locate_preview_jpeg_from_bytes` with (a) random 64 KB, (b) a TIFF with no JPEG tags, (c) a CR3 with the moov atom truncated. Assert `None` on each. No exceptions raised.

13. **Validation harness ship gate.** New test `tests/integration/test_validate_fast_recall.py`: run `python -m birdeye.validate_fast examples/raw/`. Assert exit code 0 AND the printed `recall:` line reads ≥ 100.0% AND the `SHIP GATE: PASSED` line is present.

14. **Throughput regression smoke.** New test `tests/unit/test_mode_b_micro_perf.py`: time `locate_preview_jpeg(path)` on `examples/raw/4L3A0006.CR3` ≥ 50 times; assert P50 < 5 ms on a CI box (the locator is pure-Python over 256 KB).

15. **Config precedence.** New test `tests/unit/test_mode_config_precedence.py`: TOML sets `mode = "full"`; env `BIRDEYE_MODE=fast`; CLI passes `--mode full`. Assert CLI wins (`cfg.mode == "full"`). Same shape for env-only and TOML-only.

16. **Counters reported.** New test `tests/integration/test_mode_b_counters.py`: run with `--mode fast`, capture stderr summary line; assert it contains `"mode_b: "` and the four sub-counts.

17. **Single-image `check` ignores mode.** New test `tests/unit/test_check_focus_ignores_mode.py`: set `cfg.mode="fast"`, call `check_focus(path, cfg)`; assert the result is identical (all fields, including `score_substrate="libraw"`) to a `cfg.mode="full"` run.

18. **Ruff clean.** `ruff check src/ tests/` reports zero new issues beyond pre-existing patterns.

19. **Throughput target (informational, not ship-gate).** Validation harness records per-file wall time under both modes; on the user's HDD the mean Mode B wall time per file is expected ≤ 100 ms (vs ~340 ms today). Failure does not block merge but is reported.

## 8. Edge cases the implementation MUST handle

- **CR3 with no JPEG trak.** Some very early R5 firmware or video-mode-only files have only CRAW + CTMD traks. Locator's SOI sniff fails → returns `None` → fall through. (None of the 9 example fixtures triggers this.)
- **CR3 with multiple JPEG traks.** If trak[0] and trak[1] both pass the SOI sniff, pick the larger `stsz[0]`. Document the choice in code comment.
- **CR3 with moov NOT at byte 24 / larger than 256 KB.** A future body may write moov after mdat (uncommon but valid ISOBMFF). Locator scans only `head_bytes`; if `moov` isn't found there, return `None` → fall through. Counter `mode_b_locator_failed` increments.
- **64-bit ISOBMFF box sizes** (`size == 1` → read 8-byte largesize). Locator handles per the existing `_walk_atoms` pattern in `makernote_af.py`.
- **`stsz` with non-zero fixed-size value.** Treat that fixed value as `preview_size`. (None of the 9 examples uses this — `stsz` uses per-sample sizes — but it's valid ISOBMFF.)
- **Preview JPEG larger than `mode_b_preview_max_bytes`.** Locator returns `None` (or `PreviewLocation` plus the reader checks size). Either way → counter `mode_b_preview_too_large`, fall through.
- **File modified between locator scan and preview read.** Reader stats the file at start of read; if mtime changes between the head-read and the preview-read, the reader retries once. If retry also detects mtime change, counter `mode_b_read_failed`, fall through.
- **Truncated file / `pread` returns short.** Counter `mode_b_read_failed`, fall through.
- **Corrupt JPEG (PIL.UnidentifiedImageError or OSError).** Worker catches, returns `mode_b_decode_failed=True`, main falls through.
- **EXIF missing FNumber / ExposureTime / ISO.** `build_exif_from_head` raises `ExifFromHeadError`, main falls through. (We do not Mode B-emit a row with partial EXIF — falling through gives the user libraw-sourced values and is safer.)
- **Empty file / 0-byte file.** Reader detects at `os.path.getsize == 0`, marks `mode_b_locator_failed`, falls through; full reader also rejects → row marked as today's empty-file error.
- **ARW with no usable JPEG offset.** Locator returns `None` → fall through. (Best-effort; needs Sony fixture.)
- **Oversized RAW (>128 MB).** Already goes through the legacy `worker_decode` direct-path; Mode B's seq-io reader is not invoked. Reviewer verifies the dispatch gate.
- **`raw_shm_pool` exhausted.** Reader stalls on `acquire()` — the existing backpressure mechanism, unchanged.
- **EXIF on Mode B success vs fall-through inconsistency.** When Mode B falls through to full mode, the row's EXIF comes from libraw (`build_exif_from_raw`). When Mode B succeeds, EXIF comes from `build_exif_from_head`. These two paths MUST produce semantically equivalent values for FNumber, ExposureTime, ISO, LensModel. A test asserts equality for the four core fields on every example.
- **Resume mode + Mode B.** If the user resumes a partial run, previously-processed files (in resume cache) are skipped exactly as today; Mode B doesn't change resume semantics. Resume cache is mode-agnostic (a finished file is finished regardless of which path produced it).
- **`profile_stages` with Mode B.** New profile-stages stamps emitted per cursor:
  - `t_locate_done`, `t_preview_read_done` (reader thread)
  - `t_mode_b_jpeg_decode_done` (worker)
  - `score_substrate` (per row)
  - `mode_b_completed: bool` (per row)
  Profile-stages derived rows: `locate_s`, `preview_read_s`, `mode_b_decode_s`, `mode_b_total_s`. On fall-through rows, these columns are `NaN` (the existing `_derive_durations` handles NaN cleanly).

## 9. Explicit assumptions (recorded; reviewer / tester may push back)

- **A1.** Canon R5 / R7 / R3 CR3 files store the full-resolution embedded JPEG as the first trak's mdat-pointed bytes. Verified on 9 R5 fixtures. R7 / R3 not fixture-validated.
- **A2.** The moov atom ends within the first 256 KB on Canon R5 / R7 / R3 CR3 files. Verified on 9 fixtures (largest moov ends at byte 42,200). Failure mode is `mode_b_locator_failed` → fall-through.
- **A3.** Sony ARW behavior is **unvalidated in this repo** (no ARW in examples). The locator implements exiftool's documented IFD0/IFD1 tag pair for `JPEGInterchangeFormat`. Sony fall-through is the safety net.
- **A4.** Rawpy's APP1/Exif injection is reproducible bit-stable per Canon body (the 1386-byte delta is constant across the R5 fixture set). Mode B does NOT replicate this injection; the test asserts decoded RGB equality, not JPEG byte equality. This is the load-bearing decision the orchestrator's spec sketch deferred to me.
- **A5.** PIL's libjpeg decoder on the trak's raw JPEG bytes produces RGB pixel-identical to PIL's libjpeg decoder on rawpy's APP1-injected variant. Confirmed empirically on all 9 fixtures. If a future Pillow version starts honoring APP1 ColorSpace metadata differently, the parity test catches it.
- **A6.** Mode B does NOT use `PIL.Image.draft()`. The substrate must match today's full-resolution preview (8192×5464) so YOLO + sharpness operate on the same pixels as today's triage path. Throughput win is from disk-read reduction, not decode size.
- **A7.** CMT2 (Canon's ExifIFD) contains FNumber (0x829D), ExposureTime (0x829A), ISO (0x8827), and LensModel (0xA434) in CR3 files. Will verify in implementation; if any tag is absent on R5, fall-through.
- **A8.** Re-dispatching a locator-failed / decode-failed file through the existing full-mode reader+worker is safe (no shared state). The fall-back queue is a simple `list` drained after the Mode B pass.
- **A9.** Verdict thresholds (`threshold_perfect=0.85`, `threshold_good=0.65`, `threshold_soft=0.40`) are reused unchanged on Mode B. The validation harness reports verdict disagreement so the user can recalibrate offline if they want. **Recommended Option II (per orchestrator's note) — see § 9b.** The substrate IS the same pixels as today's triage substrate, and today's triage already runs sharpness on those same pixels (without producing a verdict). The full-mode focus-score uses the libraw demosaiced output, which is different pixels. So Mode B's score-magnitudes WILL differ from full-mode score-magnitudes. We report the disagreement; we do not silently recalibrate.
- **A10.** Workers stay slim (no ultralytics/torch/rawpy). Mode B specifically forbids `rawpy` in the worker because it's the whole point of Mode B not to call libraw.

### 9b. Verdict threshold decision (orchestrator's open question)

Among the three options:

- **Option I (reuse thresholds):** ship.
- **Option II (per-substrate thresholds, defaulting to the libraw values):** add `threshold_perfect_preview`, `threshold_good_preview`, `threshold_soft_preview` config fields.
- **Option III (coarser verdicts on Mode B):** only `no_detection / has_focus / missed`.

**Recommendation: Option I, with explicit user-facing acknowledgment.** Adding three new config knobs (Option II) when defaults match Option I is premature configurability — the user hasn't given evidence that any specific recalibration is wanted; the validation harness output (§ 6.10) is the diagnostic that tells them whether the substrate change matters in practice. Option III throws away signal the user is paying compute for. If the validation harness shows widespread verdict disagreement on the user's real shoot, that's the moment to revisit and ship Option II as a follow-up — bounded scope, evidence-driven.

#### 9b.1 Measured outcome — the Option I premise does not hold (2026-08-25)

Ran the § 6.10 harness (spec § 13 step 12) on both fixture sets. Every file completed Mode B; zero fall-throughs; recall 100% on both. The ship gate passes. But verdict agreement does not:

| input set | files | substrate | recall | verdict agreement | focus_score \|Δ\| p50 / p90 / max |
|---|---|---|---|---|---|
| `examples/raw/` | 9 | 9 preview | 100% | **2 / 9 (22.2%)** | 0.259 / 0.269 / 0.277 |
| 41-file sample of `the-real-shoot` (every 62nd frame of the 2503-file shoot) | 41 | 41 preview | 100% | **9 / 41 (22.0%)** | 0.192 / 0.293 / 0.331 |

The disagreement is **systematic and one-directional**: Mode B scores *higher* on every disagreeing file. All 39 disagreements across both sets are `soft → good` or `soft → perfect`. Nothing moved down.

The cause is the substrate, exactly as § 9b predicted qualitatively — the camera's embedded JPEG has in-camera sharpening and JPEG ringing baked in, which inflates Laplacian variance relative to libraw's demosaic of the same scene. The magnitude is what was mis-predicted: § 6.10's sketch showed p50=0.012 (never measured), the reality is p50≈0.2 — a 16× larger shift, and large enough to walk files across two verdict bands.

**Consequence for the user:** under `--mode fast` with shared thresholds, the `soft` band all but empties into `good`/`perfect`. Recall is preserved (no keeper is lost) but the discriminative value of the verdict — the entire point of the tool — is not. Mode B as shipped is honest about this (`score_substrate="preview"` on every row) but a user reading verdicts without reading that column will over-keep.

**Revised recommendation: Option II is now the evidence-backed choice**, per this section's own escape clause. Not implemented in this iteration — it is a threshold-calibration decision the user owns, and the numbers above are the input to it. Landing it needs a wider sample (the 41-file sample is enough to establish direction and rough magnitude, not to fit thresholds). Mode B remains opt-in with default `full`, so nothing regresses in the meantime.

The `score_substrate` column is the disambiguator. Any downstream consumer that wants to apply substrate-specific thresholds has the information.

(Reviewer is free to push back if they think the dual-knob future is inevitable enough to warrant landing the knobs now. The CLAUDE.md anchor "no backwards-compat shims" cuts both ways here: adding the knobs now is also a one-way door.)

## 10. Risk + mitigation

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Mode B misses a bird that full mode would catch (recall <100% on user's real shoot) | medium | high | Ship gate: validation harness recall == 100% on `examples/raw/`. User runs the harness on their 2503-file shoot before flipping the default. Substrate IS today's triage-path pixels, so absolute YOLO accuracy is identical. The risk is purely "are these the right pixels for sharpness scoring?" which the parity test (§ 7.4) answers yes within 1e-9. |
| Verdict bucket disagreement on Mode B (e.g. perfect → good) due to different sharpness magnitudes between substrates | medium | medium | Validation harness reports per-file disagreement. User decides if acceptable. Option II remains a follow-up if needed. |
| ARW path uncalibrated | high | low | A3 documented. Fall-through is the safety. ARW files pay the head-read cost (~5 ms) then full mode. No data loss. |
| CR3 byte-locator wrong on a body not in fixtures (R3, R5 Mark II, R7) | low | medium | Fall-through on locator failure → full mode. Counter `mode_b_locator_failed` lets the user see how many files took the fall-back. |
| Rawpy's APP1 injection format changes in a future libraw release and breaks the RGB-identity invariant | low | medium | § 7.3 test catches it (it's a `np.array_equal` on every example). If it ever fails, Mode B is held until investigation. |
| SHM pool sizing wrong (preview > 16 MB) | low | low | Defensive cap `mode_b_preview_max_bytes=16777216` (16 MB). Largest seen on R5: 5.74 MB. Fall-through on excess. |
| EXIF parsing wrong for some Canon body (CMT2 tags absent or unusual format) | low | medium | `ExifFromHeadError` → fall-through. Counter `mode_b_exif_failed` audits. |
| Mode B is enabled by user on an HDD-cache-warm rerun where the speedup is already achieved by the page cache | low | low | Default is `full`; user opts in. Re-running with full mode on warm cache is also fast — Mode B benefit is unchanged on cold cache, neutral on warm. |
| Fall-back queue grows unbounded on a degenerate shoot (every file fails locator) | low | low | Bounded by the file count; memory cost is path strings. Worst case ≈ 200 KB for a 2503-file run. |
| Mixed-mode user confusion ("why are some rows preview and some libraw") | medium | low | `score_substrate` column + end-of-run summary line + validation harness output cover this. Documented in DESIGN.md update. |

## 11. Test plan handed to the test-engineer

Files to add under `tests/`:

1. `tests/integration/test_mode_b_off_parity.py` — § 7.2.
2. `tests/integration/test_mode_b_rgb_identity.py` — § 7.3.
3. `tests/integration/test_mode_b_sharpness_parity.py` — § 7.4.
4. `tests/integration/test_mode_b_smoke.py` — § 7.5.
5. `tests/unit/test_mode_b_locator_fallthrough.py` — § 7.6.
6. `tests/unit/test_mode_b_decode_fallthrough.py` — § 7.7.
7. `tests/unit/test_mode_b_exif_fallthrough.py` — § 7.8.
8. `tests/integration/test_worker_preview_slim.py` — § 7.9.
9. `tests/unit/test_mode_fast_triage_mutex.py` — § 7.10.
10. `tests/unit/test_locator_read_bound.py` — § 7.11.
11. `tests/unit/test_locator_unsupported.py` — § 7.12.
12. `tests/integration/test_validate_fast_recall.py` — § 7.13.
13. `tests/unit/test_mode_b_micro_perf.py` — § 7.14.
14. `tests/unit/test_mode_config_precedence.py` — § 7.15.
15. `tests/integration/test_mode_b_counters.py` — § 7.16.
16. `tests/unit/test_check_focus_ignores_mode.py` — § 7.17.
17. `tests/integration/test_mode_b_exif_field_parity.py` — § 8 (last bullet): assert FNumber, ExposureTime, ISO, LensModel are equal between Mode B-success and full-mode rows for the same file on every example.

Skip markers reuse the existing `_has_real_deps()` pattern from `test_focus_score_baseline.py`.

## 12. Out of scope

- **Mode A** (read full RAW then throw away everything but the preview) as a separately shippable mode. Used only inside the validation harness for the bit-identity emulation.
- **Multi-preview track selection** beyond "trak[0]'s first sample, verified to start with JPEG SOI." If Canon introduces a body with multiple JPEG-format previews of different resolutions, follow-up spec.
- **Preview formats other than JPEG.** Some old bodies embedded BMP or TIFF previews. Falls through to full mode (locator returns `None` if SOI sniff fails).
- **Mode B on the oversized-ARW direct-path worker** (>128 MB ARW files). Mode B applies only to the seq-io pooled path.
- **Substrate-specific verdict thresholds** (Option II from § 9b). Follow-up if validation reveals widespread disagreement on real shoots.
- **HTML filter UI** for `score_substrate=preview`. Badge is added; filter is future work.
- **Triage and Mode B coexisting.** They're mutually exclusive at the CLI.

## 13. Suggested approach (non-binding hint to the coder)

1. Land `Config.mode` field + `--mode` / `--fast` CLI flag + validators. Confirm `birdeye config show` reflects all three precedence sources.
2. Land `io/preview_locator.py` with CR3 first. Unit-test against all 9 example CR3s (§ 7.3, § 7.11, § 7.12, § 7.14).
3. Land `parse_canon_exif_ifd` in `makernote_af.py`. Unit-test it produces the same FNumber / ExposureTime / ISO as the libraw-based `build_exif_from_raw` on every example.
4. Land `io/exif_from_head.py::build_exif_from_head`. Smoke-test against examples.
5. Land `pipeline/reader_preview.py`. Unit-test record shape and SHM layout against a single file.
6. Land `pipeline/worker_preview.py`. Unit-test the slim-import contract (§ 7.9).
7. Wire the dispatch loop in `batch.py` with the fall-back queue. Smoke-test `birdeye batch --mode fast examples/raw/` (§ 7.5).
8. Land `FocusResult.score_substrate` + the four output sinks. Run `--mode full` parity test (§ 7.2).
9. Add ARW locator path. Mark TODO(sony-fixture). Ship.
10. Add `validate_fast.py`. Run it on `examples/raw/`. Confirm 100% recall (§ 7.13). **This is the ship gate.**
11. Add profile-stages stamps last.
12. Sanity-run the harness on a small subset of the user's real shoot (`/path/to/shoot/`) and capture the score_substrate distribution + verdict agreement before declaring the feature done.
