# Feature: birdeye Phase 2 — batch + multi-format output + conservative suggestions

## Goal

Take the shipped single-image `birdeye check` to a full-shoot triage tool: `birdeye batch DIR/` walks a directory of `.CR3`/`.ARW` RAWs, decodes them in parallel, reuses a single YOLO model across the whole run, writes a browsable HTML report alongside CSV / JSON / SQLite outputs, supports resume-after-interrupt, and emits **conservative** crop / exposure suggestions (silent for most photos).

The YOLO detector itself, `[ml]` extra, device handling, and `hybrid` / `detector-always` strategies are already shipped (see `.claude/specs/phase2_yolo.md`); this spec extends `check_focus` outward into the batch pipeline and adds new output / suggestion modules. The Phase 1 single-image CLI surface and exit-code contract are preserved.

## Inputs

### New CLI subcommand

```
birdeye batch DIR \
    [--output html,csv,json,sqlite] [--out-dir PATH] \
    [--workers N] [--force] [--recursive/--no-recursive] \
    [--strategy ...] [--device ...] [--model ...] [--imgsz ...] [--conf ...] \
    [--crop-radius ...] [--surround-inner ...] [--surround-outer ...] \
    [--af-trust ...] [--threshold-perfect ...] [--threshold-good ...] [--threshold-soft ...] \
    [--config PATH] [-v / -vv]
```

- **Positional `DIR`** — directory to scan. Must exist; if missing → exit 2 (bad usage), if not a directory → exit 2.
- **`--output`** — comma-separated subset of `{html, csv, json, sqlite}` (case-insensitive, order-insensitive). Default: `html,csv`. Empty / all-unknown → exit 2. Repeating the flag overrides previous values (last wins). Env var: `BIRDEYE_OUTPUT_FORMATS` (Phase 1's `BIRDEYE_OUTPUT` still controls `pretty|csv` semantics for `birdeye check`; the batch-only `BIRDEYE_OUTPUT_FORMATS` is a separate key so the two CLIs never collide).
- **`--out-dir`** — directory for `results.csv`, `report.html`, `thumbs/`, `birdeye.db`. Default: `DIR/.birdeye/`. Created if absent. Env var: `BIRDEYE_OUT_DIR`.
- **`--workers N`** — integer ≥ 1. Default: `max(1, os.cpu_count() - 1)`. `--workers 0` or negative → exit 2. `--workers 1` runs decoding in the main process (no `ProcessPoolExecutor`) so single-step debugging is possible. Env var: `BIRDEYE_WORKERS`.
- **`--force`** — re-process every file even if a row exists in `results.csv`. Default off.
- **`--recursive / --no-recursive`** — walk subdirectories. Default `--recursive`. Env var: `BIRDEYE_RECURSIVE` (`"true"`/`"false"`).
- All Phase 1 + YOLO flags accepted unchanged.

### File discovery

- Glob: `**/*.CR3` and `**/*.ARW` (case-insensitive) under `DIR`. With `--no-recursive`, only `DIR/*`.
- Hidden directories (leading `.`, including the `--out-dir` default `.birdeye/`) are skipped.
- Files in the input set are ordered by lexicographic path so iteration order is deterministic across runs.

### Vendor filter (same as Phase 1)

- EXIF `Make` must match Phase 1's supported set (`Canon` → R5/R7, `Sony` → A1/A1M2). Unsupported bodies are logged at WARNING and skipped — they do **not** abort the batch.
- Missing `exiftool` binary → exit 4 immediately, before any file is processed (the EXIF read on the first file would fail anyway; the discovery phase probes by attempting EXIF on file 0).

### New config fields (CLI > env > TOML > default)

| Field            | Type            | Default                             | Env var               |
|------------------|-----------------|-------------------------------------|-----------------------|
| `workers`        | `int`           | `max(1, os.cpu_count() - 1)`        | `BIRDEYE_WORKERS`     |
| `out_dir`        | `Path \| None`  | `None` (means `<input>/.birdeye/`)  | `BIRDEYE_OUT_DIR`     |
| `force`          | `bool`          | `False`                             | `BIRDEYE_FORCE`       |
| `recursive`      | `bool`          | `True`                              | `BIRDEYE_RECURSIVE`   |
| `output_formats` | `tuple[str,…]`  | `("html","csv")`                    | `BIRDEYE_OUTPUT_FORMATS` (parsed as comma list; renamed from `BIRDEYE_OUTPUT` to avoid colliding with Phase 1's `BIRDEYE_OUTPUT` = `pretty\|csv` for `birdeye check`) |
| `suggest_enable` | `bool`          | `True`                              | `BIRDEYE_SUGGEST_ENABLE` |
| `suggest_min_subject_frac` | `float` | `0.15`                            | `BIRDEYE_SUGGEST_SUBJECT_FRAC` |
| `suggest_edge_margin_frac` | `float` | `0.05`                            | `BIRDEYE_SUGGEST_EDGE_MARGIN` |
| `suggest_clip_frac`        | `float` | `0.02`                            | `BIRDEYE_SUGGEST_CLIP_FRAC` |
| `suggest_lum_low`          | `float` | `0.15`                            | `BIRDEYE_SUGGEST_LUM_LOW` |
| `suggest_lum_high`         | `float` | `0.85`                            | `BIRDEYE_SUGGEST_LUM_HIGH` |

(Tuning knobs are exposed because the project rule is "every operationally-relevant value is overridable.")

### New dependency

`tqdm>=4.65` added to base `[project] dependencies` in `pyproject.toml`.

## Outputs

### Directory layout

```
<out_dir>/
    results.csv              # always, when "csv" in output_formats
    report.html              # when "html"
    thumbs/<basename>.jpg    # when "html"; one JPEG per processed file
    birdeye.db               # when "sqlite"
<input_dir>/<rawname>.birdeye.json   # when "json" — sidecar next to RAW
```

### `FocusResult` extension

Add one field to the existing dataclass:

```python
suggestions: list[str] = field(default_factory=list)
```

`suggestions` is `[]` for any image where neither crop nor exposure heuristics fire (the common case). Each non-empty entry is a short human-readable English string. Suggestions never include the word "delete" — distant subjects are surfaced as crop suggestions only (see § Edge cases, "distant keepers").

### CSV format

- Path: `<out_dir>/results.csv`.
- Header written iff file is absent or empty (Phase 1 contract preserved).
- Columns (in order, extending Phase 1):

```
file, mtime, size, verdict, focus_score, confidence,
eye_x, eye_y, af_source,
sharpness_eye, sharpness_surround, sharpness_global_p95,
detection_bbox, detection_confidence,
camera, lens, aperture, shutter, iso,
suggestions, run_id, run_ts
```

- `mtime` is an integer (`int(os.path.getmtime(file))`, seconds since epoch, truncated). `size` is integer bytes. These form the resume key with `file`.
- `suggestions` is a `;`-delimited UTF-8 string (semicolons in a suggestion replaced with commas; this is the project's existing list-encoding convention used for `detection_bbox`).
- `run_id` is a UUIDv4 string identifying the batch invocation; rewritten on every resume.
- `run_ts` is the ISO-8601 UTC timestamp at batch start (e.g. `2026-05-31T12:34:56Z`).
- Rows are **append-flushed after each file** so Ctrl-C preserves completed work.

### HTML report

- Path: `<out_dir>/report.html` — self-contained HTML5 page that references `thumbs/*.jpg` via relative paths.
- One `<table>` with one row per processed file. Columns: thumbnail, filename, verdict, focus_score, confidence, camera/lens, ISO, suggestions, link to JSON sidecar (only when `json` in output formats).
- Sortable by clicking the header of any of: filename, verdict, focus_score, confidence. Implemented by inline vanilla JavaScript (no external CDN). Pre-sorted server-side by `focus_score` ascending (worst first — matches triage workflow).
- Thumbnails: at most 320 px on the long edge, JPEG quality 80. Source is `RawDecoded.preview_jpeg_rgb` (already extracted in Phase 1); if `preview_jpeg_rgb is None`, fall back to a downscale of the decoded full-resolution RGB. Filename: `<rawname_stem>.jpg` (collisions across input subdirectories: append `__<short-hash>` to disambiguate).
- HTML escapes filenames and all string fields with `html.escape`.
- File contains the literal substrings `"<table"` and one of `"data-sort"` / `"sortable"` (smoke-test hooks for the test engineer).

### JSON sidecars

- One `<rawname>.birdeye.json` written next to each RAW (NOT in `out_dir`). UTF-8, two-space indented.
- Schema: full `FocusResult` flattened to JSON. `eye_location` becomes `{"x": int, "y": int}` or `null`; `detection_bbox` becomes `{"x1":..,"y1":..,"x2":..,"y2":..}` or `null`; lists stay as JSON arrays.
- A `birdeye_version` field is added at top level (from `birdeye.__version__`).
- Atomic write (`<name>.birdeye.json.tmp` + rename) so a Ctrl-C never leaves a half-written sidecar.

### SQLite

- Path: `<out_dir>/birdeye.db`.
- Single table `results` with columns matching the CSV column list above (mtime/size INTEGER, focus_score/aperture/sharpness_* REAL, the rest TEXT). Primary key: `(file)`. On rerun, `INSERT OR REPLACE`.
- A second table `runs(run_id TEXT PRIMARY KEY, run_ts TEXT, n_files INTEGER, cfg_json TEXT)` records each invocation. `cfg_json` is the resolved `Config` serialized to JSON.
- Schema creation is idempotent (`CREATE TABLE IF NOT EXISTS`).

### Exit codes

| Code | Meaning (additions to Phase 1) |
|------|--------------------------------|
| 0    | Batch completed; ≥ 0 files processed; at least one result emitted, OR no files were found (empty directory). |
| 2    | Bad CLI usage (e.g. `--workers 0`, unknown output format, DIR does not exist, DIR not a directory). |
| 4    | `exiftool` missing (probed at start). |
| 130  | Cancelled via SIGINT mid-run. The partial CSV / DB / sidecars / report-so-far remain on disk. |

Per-file `RawDecodeError` (exit 3 in single-image mode) and `UnsupportedCameraError` (exit 5) become **per-file skips logged at WARNING** in batch mode. They do not abort the run.

### Console / progress output

- A `tqdm` progress bar to stderr; updates once per completed file.
- At end of run, one summary line to stdout:
  `processed N files: perfect=A good=B soft=C missed=D no_af_data=E no_detection=F skipped=G in T.Ts`.
- Empty input directory: stdout `"no .CR3/.ARW files found under <DIR>"`, exit 0.

## Architecture

### New modules

```
src/birdeye/
    pipeline/
        __init__.py
        batch.py            # orchestrator: discovery → pool → CSV/HTML/JSON/SQLite
        discovery.py        # walk DIR, filter by extension + (optionally) EXIF Make
        resume.py           # load existing results.csv → set of resume keys
    output/
        html.py             # report renderer + thumbnail writer
        json_sidecar.py
        sqlite_store.py
    suggest/
        __init__.py
        crop.py
        exposure.py
        engine.py           # composes crop + exposure into final list[str]
```

### Process model (RATIFIED — analyst's choice)

The user's proposed split is adopted:

- **CPU worker processes** (`ProcessPoolExecutor`, `mp_context='spawn'`) run RAW decode + EXIF read + preview extraction. They return a lightweight handoff dict `{file, mtime, size, rgb, preview_jpeg_rgb, exif}` to the main process. Workers do **not** import `ultralytics`, `torch`, or any GPU code.
- **Main process** holds the single `BirdDetector` instance (loaded once on first detection call) and runs `check_focus`'s sharpness + detection + verdict + suggestion steps sequentially as decoded payloads arrive.
- **Backpressure** — the main process keeps at most `workers + 2` futures in flight at any time. As one completes, one more is submitted. This caps decoded-array memory at `~134 MB * (workers + 2)`.
- **Submission order** — files submitted in the deterministic lexicographic order from discovery. Completion order is whatever the pool yields; results are written in completion order (no extra sort buffer).
- **Lazy imports in workers** — worker entrypoint imports `birdeye.io.raw` and `birdeye.io.exif` only. `birdeye.detect.*` must not be transitively imported by the worker. The coder must add an explicit unit test that pickling the worker function does not pull `ultralytics` in.
- **`--workers 1`** — bypasses the pool entirely and runs decode + inference inline in the main process (no fork/spawn overhead, easier debugging).

Alternative (each worker runs `check_focus` end-to-end with its own model) is **rejected** for this phase: on the user's 8 GB GTX 1080 it would either OOM or thrash, and would re-pay the ~2 s YOLO load N × workers times.

### Resumability

- `resume.py` reads `<out_dir>/results.csv` if it exists and builds `set[tuple[str, int, int]]` of `(file, mtime, size)`.
- Discovery filters out any candidate file whose `(abs_path, int(mtime), size)` is in that set, **unless** `--force` is set.
- A bumped-mtime file (re-saved, re-exported) is naturally re-processed; the new row is appended after the old row (CSV does not deduplicate in place — SQLite does via `INSERT OR REPLACE`). The HTML report reflects the **most recent** row per file (last write wins; rebuilt at end of run from the full CSV).
- After-fork CSV writes: writes happen only in the main process. There is no inter-process write contention.

### Suggestions (the load-bearing user requirement)

**Conservative default**: an image with no exposure or framing issues produces `[]`. The coder must verify this against the 9 ground-truth fixtures in `examples/ground_truth.yaml` (synthetic equivalents for unit tests; real fixtures for the manual validation checklist).

#### `suggest/crop.py — fires when EITHER:

1. **Subject too small** — bbox area / frame area < `suggest_min_subject_frac` (default 0.15).
   - Source of bbox: prefer `detection_bbox`. If `None` (no detection ran), fall back to the eye region defined as a square of side `2 * crop_radius` centered at `eye_location`. If neither is available → no crop suggestion.
   - Suggestion text: `"crop tighter — subject is N% of frame"` with N = `int(round(100 * frac))`.
2. **Bird heading off-frame**: any side of the bbox is within `suggest_edge_margin_frac` (default 0.05) of the frame edge AND the bbox center is on the same half of the frame as that edge.
   - Suggestion text: `"crop {left|right|top|bottom} — subject within {N}% of {edge}"`.
   - Multiple edges may fire; emit one suggestion per edge, capped at two edges (the two closest).

The two heuristics produce **independent** suggestions. A photo can have both (e.g. small AND heading off-frame).

#### `suggest/exposure.py` — fires when ANY:

1. **Highlight clipping**: fraction of pixels where `R >= 254 AND G >= 254 AND B >= 254` exceeds `suggest_clip_frac` (default 0.02). Computed on the decoded full RGB.
   - Text: `"exposure clipped N% of highlights"` (N rounded to 1 decimal).
2. **Eye region underlit**: mean luminance of the `eye_crop` (already computed in `check_focus`) is in the bottom 10% of the frame's per-tile luminance distribution (compare against the 10th percentile of tile means, tiles 64 px).
   - Text: `"eye is underlit relative to frame; +EV may help"`.
3. **Frame mean luminance out of range**: mean normalized luminance < `suggest_lum_low` (0.15) → `"frame underexposed — consider +EV"`; > `suggest_lum_high` (0.85) → `"frame overexposed — consider -EV"`.

Luminance is computed as ITU-R BT.601 luma scaled to [0, 1] (uint8/255).

#### `suggest/engine.py`

```python
def compute_suggestions(result: FocusResult, rgb: np.ndarray, cfg: Config) -> list[str]: ...
```

- Called from `check_focus` immediately before constructing `FocusResult` (so the field is populated on the dataclass for all callers, batch and single-image alike).
- Disabled when `cfg.suggest_enable is False` (returns `[]`).
- Never includes the word `delete` in any suggestion string. The reviewer / tester must enforce this with a literal substring assertion.

## Acceptance criteria

All testable with synthetic NumPy fixtures, fake `exiftool` output, mocked `ultralytics`, and a tmp directory. No real RAW files required.

### Discovery / CLI

1. **Empty directory exits 0.** `birdeye batch <empty-tmpdir>` exits 0, prints `"no .CR3/.ARW files found"` to stdout, creates no `out_dir` artifacts.
2. **Non-existent DIR exits 2.** `birdeye batch /nonexistent/path` exits 2, stderr names the missing path.
3. **DIR is a file, not directory → exit 2.** Same error pattern.
4. **`--workers 0` exits 2.** Stderr mentions `workers must be >= 1`. Same for negative.
5. **`--workers 1` runs inline.** With `--workers 1` and mocked I/O, no `ProcessPoolExecutor` is instantiated (assertable via mock).
6. **Recursive walk finds both extensions.** Given a tree with `a/x.CR3`, `b/y.ARW`, and `b/c/z.cr3`, all three are discovered. Lower- and uppercase extensions both match.
7. **`--no-recursive` ignores subdirectories.** Same tree → only top-level RAWs discovered.
8. **Hidden directories skipped.** `.birdeye/old.CR3` is not discovered.
9. **Unsupported camera body is skipped, not aborted.** Three files, one from a Nikon body → run completes with 2 rows + 1 WARNING log; exit 0.
10. **Missing exiftool → exit 4.** Mocked `ExifToolMissingError` on first file → exit 4 with stderr containing `"exiftool"`.

### Process model

11. **Model loaded exactly once for an N-file batch.** With 5 synthetic RAWs and a `BirdDetector` whose `__init__` increments a counter, the counter equals 1 after the run (under `--strategy detector-always` or `hybrid`).
12. **In-flight cap holds.** With `--workers 4` and 10 files, the main process never has more than `workers + 2 = 6` futures pending simultaneously (assertable by inspecting the `ProcessPoolExecutor` wrapper).
13. **Workers do not import ultralytics.** A unit test patches `sys.modules` to raise on `import ultralytics`, runs the worker function directly (decoding only), and asserts the worker still succeeds.
14. **Submission order is lexicographic.** Given files named `z.CR3`, `a.CR3`, `m.CR3`, the submission order to the pool is `a`, `m`, `z`.

### Resumability

15. **Idempotent re-run.** Given a results.csv with rows for files A, B, C and the same DIR re-scanned, `birdeye batch DIR` adds **zero** new rows and prints `"resuming: 3 already done, 0 to process"`.
16. **`--force` reprocesses everything.** Same setup with `--force`: 3 new rows appended; CSV ends with 6 data rows (3 original + 3 new). HTML report reflects the new rows.
17. **mtime bump re-processes.** Touch file B to bump its mtime; rerun without `--force`. Result: one new row appended for B only. A and C are skipped.
18. **SIGINT mid-run preserves rows.** Run a batch of 5 files; simulate SIGINT after the 3rd completes. Resulting CSV has header + 3 data rows. Exit code is 130.
19. **Resume after SIGINT.** Re-run the same command; only the 2 missing files are processed. CSV ends with 5 data rows.

### Output formats

20. **CSV header is the documented column list.** Exact line 1 equals the column order in this spec's CSV section.
21. **`run_id` and `run_ts` populated.** Every appended row has a non-empty `run_id` (valid UUIDv4) and `run_ts` (ISO-8601 UTC ending in `Z`). Rows from a single invocation share the same `run_id`.
22. **HTML report exists with sort markers.** After a successful batch of 3 files, `report.html` exists, contains `"<table"` and `"data-sort"` (or `"sortable"`), and contains three `<img src="thumbs/`-prefixed references.
23. **HTML rows pre-sorted by score ascending.** First data row in the HTML's `<tbody>` is the worst-scoring file; last is the best.
24. **Thumbs directory is populated.** `out_dir/thumbs/` exists with one JPEG per processed file, all ≤ 320 px on the long edge.
25. **JSON sidecar is valid JSON conforming to FocusResult.** When `--output json` is included, each input RAW gets a `<rawname>.birdeye.json` next to it; `json.loads` succeeds; the dict has all `FocusResult` field names plus `birdeye_version`.
26. **JSON sidecar is omitted when `json` is not in output formats.** Default `html,csv` invocation produces zero `*.birdeye.json` files.
27. **SQLite DB has one row per file.** When `--output sqlite` is included, `birdeye.db` exists; `SELECT COUNT(*) FROM results` equals the number of processed files; `SELECT cfg_json FROM runs WHERE run_id = ?` returns valid JSON.
28. **SQLite is omitted when not requested.** No `birdeye.db` produced by the default invocation.
29. **Append-with-header-once preserved.** Run twice without `--force`: file has exactly one header line, total data rows = number of unique processed files (0 added on second run).

### Suggestions

30. **Well-framed well-exposed → zero suggestions.** Synthetic 1000×1000 RGB image with mean luminance 0.50, no clipped pixels, bird bbox `(300, 300, 700, 700)` (16% subject fraction, no edge proximity), AF at `(500, 500)`. `result.suggestions == []`.
31. **Underframed bird → exactly one crop suggestion.** Same image but bbox `(450, 450, 550, 550)` (1% subject fraction). `len(result.suggestions) == 1`, the entry contains the substring `"crop tighter"` and `"1%"`.
32. **Bird heading off-frame → edge crop suggestion.** Bbox `(800, 400, 990, 600)` on a 1000×1000 frame (right edge within 1%, bbox center x=895 > 500). Result contains a suggestion with substring `"crop right"`.
33. **Overexposed → one exposure suggestion.** All-white 1000×1000 image (all pixels 255). `len(result.suggestions) == 1`, contains `"clipped"` and `"100"` (or `"100.0"`).
34. **Underexposed → underexposure suggestion.** All-dark 1000×1000 image (all pixels 10). Suggestion contains `"underexposed"`.
35. **Distant subject → crop, NOT delete.** Synthetic image with bbox covering 3% of frame and the literal ground-truth equivalent of the `4L3A9900` fixture: `suggestions` contains a `"crop tighter"` entry; **no suggestion** contains the substring `"delete"`. Assert with `assert all("delete" not in s for s in result.suggestions)`. This is the load-bearing user-feedback criterion.
36. **`--suggest-enable false` → always empty.** All synthetic cases above with `cfg.suggest_enable=False` produce `suggestions == []`.
37. **Suggestions appear in CSV / JSON / HTML.** After a batch with one bird that fires a crop suggestion, the CSV row's `suggestions` column contains the suggestion text; the corresponding JSON sidecar's `suggestions` list contains it; the HTML row's suggestion cell contains it (HTML-escaped).

### Integration / config

38. **Full happy-path integration.** Tmp DIR with 3 synthetic RAWs (mocked decode), `birdeye batch DIR` exits 0, produces `out_dir/results.csv` (3 data rows + header), `out_dir/report.html` (3 thumbnails), `out_dir/thumbs/*.jpg` (3 files), zero JSON sidecars, zero `birdeye.db`. Run finishes in under 5 s (mocks are fast).
39. **Phase 1 single-image behavior is unchanged.** `birdeye check FILE` on a synthetic fixture produces a `FocusResult` byte-identical to Phase 1 in every field **except** the new `suggestions` field, which is `[]` for a well-framed well-exposed test fixture.
40. **Config precedence applies to new fields.** `BIRDEYE_WORKERS=2` in env, CLI `--workers 4` → `cfg.workers == 4`, `provenance["workers"] == "cli"`. Same pattern works for `out_dir`, `recursive`, `suggest_*`.
41. **`birdeye config show` lists new fields.** Output includes rows for `workers`, `out_dir`, `force`, `recursive`, `output_formats`, `suggest_enable`, and each `suggest_*` threshold.

## Edge cases the implementation MUST handle

- **Per-file decode failure.** `RawDecodeError` for one file → log at WARNING with the path, increment `skipped` counter, continue. CSV / HTML omit that row entirely.
- **Per-file detection failure.** Detector raises mid-run → log at WARNING, complete the result with `detection_bbox=None, detection_confidence=None`, continue batch. Do not re-throw, do not abort.
- **CSV column drift between runs.** If an existing `results.csv` has a different header than this spec's column list, the run aborts with exit 2 and stderr `"results.csv header mismatch; pass --force or delete the file"`. Silent column merging would corrupt downstream sinks.
- **Distant keepers (user requirement from `feedback_distant_photos.md`).** Subjects under 15% of frame trigger a crop suggestion, never a delete suggestion. Enforced by criterion 35 and the substring guard in `suggest/engine.py`.
- **Multiple birds → use detection_bbox from the highest-confidence detection** for suggestion math (consistent with the YOLO spec's existing eye_localizer logic).
- **No bird detected → fall back to eye-region square** for crop suggestion math (handled in `crop.py`). If `eye_location` is also `None`, skip crop suggestions entirely (image gets exposure-only suggestions if any).
- **Thumbnail collision across subdirectories.** Two files `a/sparrow.CR3` and `b/sparrow.CR3` would produce `thumbs/sparrow.jpg` twice; second write must disambiguate by appending `__<first-8-hex-of-md5(abs_path)>` to the stem. HTML references use the disambiguated name.
- **Out-dir inside the input dir.** Default `<DIR>/.birdeye/` is a subdirectory of `DIR`; discovery must skip it so `report.html`'s sidecar JPEGs are not re-discovered as RAWs (they're not, but a paranoid user might point `--out-dir` somewhere weird — discovery skips hidden-prefixed dirs and explicitly skips the resolved `out_dir`).
- **Symlinks.** Followed if they point inside the same filesystem and the target is a regular file; otherwise skipped with a DEBUG log.
- **Read-only out_dir.** Failure to create or write `results.csv` → exit 2 with stderr naming the path.
- **Mixed CR3 + ARW directory.** Both vendors process correctly in the same batch (Phase 1 adapters do their own dispatch).
- **Worker crash (OOM, segfault).** `ProcessPoolExecutor` raises `BrokenProcessPool`. Batch logs the loss, records skipped count for the in-flight files, exits with exit 0 after writing what it has (or exit 130 if SIGINT was the trigger). It does NOT automatically restart the pool.
- **TOML config file with new keys missing.** Each new field falls back to the documented default; `provenance[name] == "default"`.
- **`--output xml` (unknown format).** Exit 2 with stderr listing valid formats.
- **Duplicate output formats** (`--output csv,csv,html`). Deduplicated silently — equivalent to `csv,html`.
- **Sidecar JSON in read-only RAW directory.** When the input RAW's directory is not writable but `json` is requested, that one sidecar write fails → log WARNING per affected file, the batch continues (CSV / HTML still produced).

## Explicit assumptions

1. **Configurability is project-wide.** New CLI flags follow the existing CLI > env > TOML > default chain. No new precedence semantics introduced.
2. **Conservative suggestions are the default.** Per `DESIGN.md` § 3.2 and the user's explicit feedback, the goal is to under-suggest. Thresholds are configurable but not advertised — most users will never touch them. Criterion 30 is the load-bearing guard.
3. **"Distant" is a crop hint, never a delete hint.** Encoded in criterion 35 and a runtime substring guard. This is the load-bearing user feedback from `feedback_distant_photos.md`.
4. **Model-load-once is achieved by the main-process-runs-inference split.** This is the analyst's ratification of the user-proposed architecture. The alternative ("each worker has its own model") is explicitly rejected for this phase.
5. **Worker IPC payload is the decoded `rgb` ndarray, not the raw bytes.** Decoding-in-worker is the whole reason workers exist. Memory cost is bounded by the in-flight cap (`workers + 2 ≈ 6–8` × ~134 MB on a typical R5 RAW).
6. **`tqdm` is now a base dependency**, added to `[project] dependencies` (not optional). It is small and Phase 1's "no progress bar in single-image mode" is preserved — `birdeye check` does not import or use tqdm.
7. **HTML sortability uses inline vanilla JS** — no external CDN, no jQuery, no React. The report file must work when opened directly from disk (`file://`) on a machine with no network.
8. **Thumbnails are extracted from `RawDecoded.preview_jpeg_rgb`** (already wired in Phase 1). When unavailable, a downscale of the full RGB is used. We do not re-decode the RAW for thumbnails.
9. **JSON sidecars are co-located with the RAW** to mirror the photography convention (XMP / DNG sidecars sit next to the RAW). This was a deliberate user-supplied choice in the ROADMAP.
10. **SQLite is one DB per batch output directory, not one DB per file.** Cross-shoot queries are a Phase 2 nice-to-have, not a Phase 4 thing.
11. **The CSV column drift check is strict** (exact header match required, no merge). Silent column drift would corrupt downstream pandas / SQLite consumers; a clean failure with `--force` as the escape hatch is safer.
12. **Detection is opportunistic in batch mode for `af-first`** — same rule as the YOLO phase: if `[ml]` is available AND AF is present, the detector runs to constrain peak search; if AF is absent in `af-first`, the detector does not run (preserves the Phase 1 no-decode-without-AF optimization on a per-file basis).
13. **`run_id` rotates on every batch invocation** (including resumes). The CSV / SQLite then record which rows came from which invocation. This is for audit, not for resume key — the resume key is `(file, mtime, size)`.
14. **Suggestion thresholds derived from `DESIGN.md` § 3.2 verbatim** (15% subject area, 5% edge margin, 2% highlight clip, bottom-decile eye luminance, 0.15 / 0.85 frame luminance bounds). The coder must not invent additional heuristics.
15. **Worker start method is `spawn`** (not `fork`) on Linux, to guarantee no inherited file descriptors or model handles and to keep behavior consistent with macOS. Costs ~0.3 s per worker startup; amortized over thousands of files.

## Out of scope

- ML hardware install subcommands (`birdeye install ml` / `birdeye uninstall ml`) — already auto-detected by the YOLO phase.
- Phase 4 fine-tuned keypoint model.
- Lightroom / Capture One plugin integration (beyond the JSON sidecar, which is enough for a downstream script).
- Preview-image / cropped-JPEG generation for suggestions — text suggestions only.
- Inter-process queue for inference (single inference process serving N decode workers via a queue). The simple "workers decode, main runs YOLO" pattern is sufficient until profiling proves otherwise.
- Real-time / streaming / watchdog ("re-run when DIR changes"). Batch is one-shot per invocation; resumability handles interruption.
- Cross-batch deduplication / shoot-level analytics (count keepers per session, etc.). The SQLite store enables this downstream but the CLI does not surface it.
- Per-worker GPU model loading or multi-GPU sharding.
- Auto-restart of crashed worker pools.
- Per-image error rows in the CSV (failed files are skipped silently with a WARNING log; an "errors.csv" sidecar would be a future addition).
- Generating an OS notification / email at batch completion.

## Suggested approach (non-binding)

1. **Start in `pipeline/discovery.py`** — pure walker returning a sorted list of paths. Easy to unit-test with `tmp_path` fixtures.
2. **`pipeline/resume.py`** next — pure CSV-read returning `set[tuple[str, int, int]]`. Schema-mismatch detection lives here.
3. **`suggest/*`** — pure NumPy, no I/O, no `cv2` requirement. Unit-test each heuristic independently before composition.
4. **Extend `core/check.py`** to call `suggest.engine.compute_suggestions(result, rgb, cfg)` and populate the new `suggestions` field. Single-image CLI now ships suggestions for free.
5. **`pipeline/batch.py`** — the orchestrator. Recommended structure:
   ```python
   def run_batch(input_dir: Path, cfg: Config) -> int:
       out_dir = resolve_out_dir(input_dir, cfg)
       out_dir.mkdir(parents=True, exist_ok=True)
       files = discovery.discover(input_dir, recursive=cfg.recursive)
       done = resume.load_done(out_dir / "results.csv") if not cfg.force else set()
       todo = [f for f in files if resume.key(f) not in done]
       run_id = str(uuid4())
       run_ts = utcnow_iso()
       sinks = build_sinks(out_dir, cfg.output_formats, run_id, run_ts)
       detector = None  # lazy on first detection call
       with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=get_context("spawn")) as pool:
           # bounded in-flight submission loop, tqdm progress, sigint handler
           ...
       finalize_html(sinks, out_dir)  # re-renders from final CSV
       return summary_exit_code(...)
   ```
6. **HTML rendering**: a single-template renderer in `output/html.py` using `string.Template` or an f-string (no Jinja dep). Inline `<script>` for the sort.
7. **Thumbnails**: write JPEGs via `PIL.Image.fromarray(rgb).save(path, "JPEG", quality=80)` after resizing with `PIL.Image.thumbnail((320, 320))`.
8. **SIGINT**: install a `signal.signal(SIGINT, handler)` in `batch.py` that sets a `should_stop` flag; the submission loop exits, the pool is `shutdown(wait=False, cancel_futures=True)`, the partial state is rendered into the report, exit 130 returned.
9. **Per-worker leanness**: the worker function imports only `birdeye.io.raw` and `birdeye.io.exif`. Add a `tests/unit/test_worker_imports.py` asserting `ultralytics` is not in `sys.modules` after a worker call.
10. **Tests**: mock `decode_raw`, `read_exif`, and `BirdDetector.detect`. The 5 acceptance criteria for the process model (11–14) are the highest-risk; write those first.
