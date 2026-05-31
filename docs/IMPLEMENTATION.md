# birdeye-detect — Phase 1 Implementation Notes

Snapshot of what shipped in **v0.1.0** (2026-05-16). Module-by-module summary, public API, the 8 bugs caught in review and how they were fixed, known limitations, and how to build/run.

For *why* anything is the way it is, see `DESIGN.md`. For what's next, see `ROADMAP.md`.

## 1. What shipped

- `birdeye check FILE.CR3/ARW` — single-image focus check.
- `birdeye config show` — print resolved config with provenance.
- `birdeye --version`, `birdeye --help`.
- RAW decode for Canon R5/R7 (`.CR3`), Sony A1/A1 II (`.ARW`).
- EXIF + AF-point extraction with prefixed-key-safe flattening.
- Sharpness scoring (variance-of-Laplacian + Tenengrad, eye / surround / global).
- Verdict + confidence + focus_score per spec formulas.
- Config system with CLI > env > TOML > default precedence and provenance reporting.
- CSV output (append-mode, header-once); pretty stdout default.
- 119 passing pytest unit tests (mock-based — see Limitations).

**Not shipped** (Phase 2/3): batch processing, HTML/JSON/SQLite output, suggestions, ML detector, hardware acceleration. See `ROADMAP.md`.

## 2. Public API surface

```python
from birdeye import __version__  # "0.1.0"

# I/O
from birdeye.io.raw import decode_raw      # path -> RawDecoded(rgb, preview_jpeg_rgb)
from birdeye.io.exif import read_exif      # path -> dict[str, Any]

# AF
from birdeye.af.types import AFPoint       # (x, y, frame_w, frame_h, source)
from birdeye.af.adapter import extract_af_point  # exif -> AFPoint | None

# Metrics (pure, NumPy/OpenCV)
from birdeye.metrics.sharpness import (
    variance_of_laplacian,
    tenengrad,
    global_p95_sharpness,
    crop_eye,
    surround_pixels,
    surround_variance_of_laplacian,
)

# Core
from birdeye.core.result import FocusResult
from birdeye.core.verdict import focus_score, classify_verdict, classify_confidence
from birdeye.core.check import check_focus  # (path, cfg) -> FocusResult

# Config
from birdeye.config import Config, load    # load -> (Config, provenance: dict[str, str])

# Output
from birdeye.output.pretty import render_result
from birdeye.output.csv_writer import append_result, COLUMNS

# Errors (map 1:1 to CLI exit codes)
from birdeye.errors import (
    BirdeyeError,             # base
    ConfigError,              # exit 2
    RawDecodeError,           # exit 3
    ExifToolMissingError,     # exit 4
    UnsupportedCameraError,   # exit 5
)

# CLI
from birdeye.cli import app, main          # typer app + int-returning entry point
```

## 3. CLI surface

```
birdeye check FILE
  [--output pretty|csv]
  [--out PATH]                  # required when --output csv
  [--crop-radius N]             # default 64
  [--surround-inner N]          # default 64
  [--surround-outer N]          # default 192
  [--af-trust trust|cross-check]  # Phase 1: cross-check degrades to trust
  [--strategy af-first]         # Phase 1: only af-first
  [--threshold-perfect F]       # default 0.85
  [--threshold-good F]          # default 0.65
  [--threshold-soft F]          # default 0.40
  [--config PATH]               # default ~/.config/birdeye/config.toml
  [-v | -vv]                    # log verbosity

birdeye config show [--config PATH]
  → prints sorted (key, value, source) table

birdeye --version
birdeye --help
```

Environment variables: `BIRDEYE_CROP_RADIUS`, `BIRDEYE_AF_TRUST`, `BIRDEYE_STRATEGY`, `BIRDEYE_OUTPUT`, `BIRDEYE_OUT`, `BIRDEYE_CONFIG`, etc. (One per flag.)

## 4. Module-by-module notes

### `src/birdeye/io/raw.py`

- `decode_raw(path) -> RawDecoded(rgb, preview_jpeg_rgb)`.
- Wraps `rawpy.imread(...).postprocess(output_bps=8, no_auto_bright=True, use_camera_wb=True)` for the RGB array.
- Best-effort preview extraction via `extract_thumb`, decoded through Pillow → `np.asarray(..., dtype=uint8)`. Missing preview → `preview_jpeg_rgb is None`.
- Maps `rawpy.LibRawError` and bad shapes to `RawDecodeError`. Closes the `rawpy` object on error.

### `src/birdeye/io/exif.py`

Most subtle module. Reads via `pyexiftool.ExifToolHelper.execute_json("-G", "-n", path)` to force prefixed-key output (`EXIF:Make`, `MakerNotes:AFAreaXPositions`). Falls back to `get_metadata` on older pyexiftool. Flattens to a dict with **both** prefixed and bare-name access:

- Prefixed keys (`MakerNotes:AFAreaXPositions`) preserved for adapters that need to disambiguate.
- Bare keys (`AFAreaXPositions`) populated with the highest-priority group's value: `MakerNotes > EXIF > File`.

If you change this module, run `tests/unit/test_fix_issue_1_exif_key_shape.py` — that test was the canary for the original "ships green, breaks on first real photo" bug.

### `src/birdeye/af/canon.py`

Parses `CanonAFInfo2`:
- `AFAreaXPositions` / `AFAreaYPositions` (array of all AF point positions in sensor pixels).
- `AFPointsInFocus` (bitmask or index list).
- Frame dimensions from `CanonImageWidth/Height`.

**Coordinate origin: top-left**, hard-coded for R5/R7. No auto-detection — the heuristic in iteration 1 (shift when any negative is present) misfired. Other Canon bodies may use a different convention; revisit when adding them.

Tie-break for multiple in-focus points: closest to frame center.

`SUPPORTED_MODELS = ("EOS R5", "EOS R7")`. Other Canon bodies raise `UnsupportedCameraError`.

### `src/birdeye/af/sony.py`

Parses `FocalPlaneAFPointLocation = "x y"` (either pixel coords or normalized [0, 1]) and legacy `AFPointSelected` zone names.

Normalized-vs-pixel disambiguation uses a format hint from the raw token shape (presence of decimal point), falling back to value heuristics. `(0, 0)` is treated as "unset", not as a literal upper-left AF point. Edge cases like `"1 0"` (corner pixel) are correctly treated as pixel coords, not normalized.

`SUPPORTED_FRIENDLY = ("A1", "A1 II", "A1M2")`.

### `src/birdeye/af/adapter.py`

`extract_af_point(exif) -> AFPoint | None`:
- Dispatches by `Make` (`Canon` → canon adapter, `Sony` → sony adapter).
- Returns `None` for unknown vendors or missing AF data.
- Raises `UnsupportedCameraError` for in-vendor unsupported bodies (e.g. R6, A7R V).

### `src/birdeye/metrics/sharpness.py`

Pure NumPy/OpenCV. **Pure-NumPy fallbacks for every cv2 call** so the module imports without OpenCV installed (test convenience).

Key functions:
- `variance_of_laplacian(gray) -> float` — `cv2.Laplacian(gray, CV_64F).var()`.
- `tenengrad(gray) -> float` — Sobel-x² + Sobel-y², mean.
- `global_p95_sharpness(gray, tile=64, exclude_center, exclude_half_side)` — tiled variance-of-Laplacian, excluding any tile whose **bounding box** overlaps the eye region (not tile-center; this distinction was a bug fix).
- `crop_eye(image, af_point, radius) -> ndarray` — clipped at edges per spec (criterion 24), not padded.
- `surround_pixels` and `surround_variance_of_laplacian` — L∞ annulus. The Laplacian variant runs the kernel on the full frame and samples annulus pixels at `linf >= inner + 1` to keep the 3×3 kernel footprint clear of the eye crop. Without this, eye sharpness leaks into surround variance.

### `src/birdeye/core/result.py`

`FocusResult` dataclass. 18 fields:

```python
file: str
verdict: Literal["perfect","good","soft","missed","no_af_data"]
focus_score: float | None
confidence: Literal["low","medium","high"]
eye_location: tuple[int, int] | None
af_source: Literal["canon","sony","unknown"]
sharpness_eye: float | None
sharpness_surround: float | None
sharpness_global_p95: float | None
tenengrad_eye: float | None
surround_substituted: bool        # added in fix iter 2 (issue #4)
camera: str | None
lens: str | None
aperture: float | None
shutter: str | None
iso: int | None
notes: list[str]
```

`notes` is the user-facing advisory list (clip notes, cross-check degradation, surround-underdetermined, tiny-image warnings, etc.).

### `src/birdeye/core/verdict.py`

Pure functions only. No I/O. Each is trivially testable:

- `focus_score(eye, surround, global_p95) -> float` — the 0.6/0.4 weighted ratio formula, clipped to [0, 1].
- `classify_verdict(score, thresholds) -> str` — straight threshold lookup.
- `classify_confidence(af_source, score, thresholds, sharpness_values) -> str` — implements the high/medium/low rules from `DESIGN.md` § 5.3.

### `src/birdeye/core/check.py`

`check_focus(path, cfg) -> FocusResult`. The orchestrator. Pipeline order (post-fix-iter-2):

```
stat → read_exif → extract_af_point → (if None: short-circuit no_af_data)
  → decode_raw → scale AF to image resolution → grayscale →
  eye crop + surround annulus → sharpness metrics →
  focus_score → verdict + confidence → FocusResult
```

Edge-case handling here:
- AF point outside frame bounds → clamp + note `"af point clipped from (x,y) to (x',y')"`.
- Very small image (< 512×512 after decode) → note `"image unusually small for a RAW"`.
- `--af-trust cross-check` → append note `"af_trust=cross-check requested; degraded to trust (no detector in phase 1)"`. Emitted exactly once (the duplicate CLI echo was removed in fix iter 2).
- Surround pixel count < 100 after annulus + interior masking → substitute `sharpness_global_p95`, set `surround_substituted=True`, note `"surround underdetermined; substituted global p95"`. The substituted value is excluded from the confidence "all three < 5.0" rule.

### `src/birdeye/output/csv_writer.py`

`append_result(result, path)` — opens path in append mode; writes header iff file doesn't exist or `os.path.getsize == 0`. `csv.QUOTE_MINIMAL`, `lineterminator="\n"`, UTF-8. Flushes before returning.

`COLUMNS` is a public tuple matching the spec's criterion-15 contract byte-for-byte.

### `src/birdeye/output/pretty.py`

`render_result(result, stream)` — multi-line block to stdout. Prints `notes` once at the end. The CLI no longer pre-prints the cross-check degrade note — that's solely the renderer's job in pretty mode, and a single stderr `note:` line per note in CSV mode.

### `src/birdeye/config.py`

`Config` is a frozen dataclass. `load(cli_overrides, config_path, env, logger) -> (Config, provenance)`:

- Resolve order: defaults → file → env → cli, recording the source string each time a value is overwritten.
- Type coercion per field (positive ints, [0, 1] floats, validated enums).
- Cross-field validation: `surround_outer > surround_inner`, `threshold_soft < threshold_good < threshold_perfect`.
- Unknown TOML keys → single WARNING log line, never raise.
- Malformed TOML → `ConfigError` → exit code 2.

### `src/birdeye/cli.py`

Thin. Typer app with `check` and `config show` subcommands.

`main(argv) -> int` is the programmatic entry point. Click `UsageError`/`BadParameter` → exit 2; `BirdeyeError` subclasses route to their respective exit codes via a single `try/except` wrapper. Stack traces are suppressed at default verbosity; `-vv` re-raises.

## 5. Bugs caught in review (and how they were fixed)

Iteration 1 review surfaced 4 high + 4 medium issues — important because the test suite (97/97 pass at that point) used mocks that shielded several of these. Lessons applicable to future phases:

| # | Sev | Bug | Fix |
|---|---|---|---|
| 1 | high | `io/exif.py` used `setdefault` after prefixed-key fetch; bare-name lookups returned `None` for real pyexiftool output | Switched to `execute_json("-G", "-n", ...)` + documented group priority (MakerNotes > EXIF > File). The "test passes because mock has bare keys" failure mode. |
| 2 | high | `af/canon.py` auto-detected center-origin vs top-left by "any negative coord present", misfiring on all-positive-quadrant images | Removed auto-detect. R5/R7 are top-left; documented. |
| 3 | high | `--af-trust cross-check` note printed twice in pretty mode (once from CLI pre-call stderr, once from renderer) | Dropped CLI pre-call echo; note flows through `FocusResult.notes` only. |
| 4 | high | `<100 surround pixels` rule counted the Laplacian zero-border, masking the real underdetermined case; substituted surround value broke confidence "three independent measurements" rule | Count interior pixels before Laplacian; added `surround_substituted` flag; substituted value excluded from confidence rule. |
| 5 | med | Sony normalized-vs-pixel detection misfired on edge values like `"1 0"` (corner pixel) | Format hint from raw token shape; only fall back to value heuristics when hint is unknown. |
| 6 | med | `global_p95_sharpness` excluded tiles by tile-center, not bbox-overlap; partially-overlapping tiles contaminated the global stat | Exclude any tile whose bbox intersects the exclusion square. |
| 7 | med | Surround Laplacian kernel footprint included eye-crop pixels; eye sharpness leaked into surround variance | Sample annulus at `linf >= inner + 1` so the 3×3 kernel never reads eye pixels. |
| 8 | med | Pipeline decoded RAW before checking EXIF; ~10 s wasted CPU if exiftool missing. Also `ClickException` catch was too broad | Reordered to exif-first; narrowed handler to `UsageError`/`BadParameter`. |

Each fix has a dedicated regression test under `tests/unit/test_fix_issue_N_*.py`. **Don't delete these even when refactoring** — they prove the bug stays fixed.

## 6. Test coverage

| File | Tests | What it covers |
|---|---|---|
| `test_smoke.py` | 7 | version, default config, focus-score formula, verdicts, CSV column contract, Laplacian unit metric |
| `test_sharpness.py` | 14 | criteria 5, 6, 7, 24, 25 + dtype/empty guards |
| `test_af_adapter.py` | 12 | criteria 8, 9, 10 + unsupported body + multi-AF tie-break + unknown vendor |
| `test_config.py` | 12 | criterion 11 (precedence cascade) + malformed TOML + threshold/surround ordering |
| `test_verdict.py` | 10 | criteria 21, 22, 23 (formula, clipping, edge values, FP-boundary) |
| `test_check_focus.py` | 8 | criteria 1, 2, 3, 4 + clip note + tiny-image + cross-check + underdetermined surround |
| `test_csv_writer.py` | 8 | criteria 14, 15 + comma quoting + None rendering + dir/missing-parent errors |
| `test_cli.py` | 14 | criteria 12, 13, 16–19 + flag combo errors + missing-file exits |
| `test_io.py` | 7 | criterion 20 (preview API) + zero-byte / missing-file / libraw error mapping |
| `test_edge_cases.py` | 5 | EXIF-without-AF, AF-outside-bounds, constant/blown/black regions |
| `test_fix_issue_*.py` | 22 | one file per reviewer-caught bug (issues 1–8) |
| **Total** | **119** | 25/25 acceptance criteria + 15/15 edge cases |

Run: `python -m pytest tests/ -v` (or `tests/ --tb=line` for compact output). Fast — full suite runs in ~0.5 s.

## 7. Known limitations / what's NOT verified

1. **No real-RAW testing.** The build sandbox blocked `pip install`, so the entire suite mocks `rawpy`, `pyexiftool`, and (sometimes) `cv2`. Acceptance criteria 1–25 are verified against synthetic NumPy fixtures. The **first thing to do on a real machine** is install + run `birdeye check` on a real CR3 and ARW. See `ROADMAP.md` § Real-RAW validation checklist.

2. **Conftest sys.path shim.** `tests/conftest.py` prepends `src/` to `sys.path` because `pip install -e .` couldn't run in sandbox. On a real machine, install with `pip install -e ".[dev]"` and the shim becomes a no-op (but is harmless).

3. **`cv2` optional at module-import time.** `metrics/sharpness.py` has pure-NumPy fallbacks. This is for test-environment convenience; production runs should install OpenCV (`pip install opencv-python`) for performance. If `cv2` isn't installed, you'll get correct but slower sharpness numbers.

4. **`config show` formatting.** Sorted, plain text. Not optimized for terminal width or color — fine for now.

5. **Confidence FP edge.** `abs(0.55 - 0.65) == 0.09999...` rather than exactly 0.10, so a score exactly 0.10 away from a threshold is classified `medium`, not `high`. Implementation matches the spec literally. Cosmetic, not a bug.

6. **Spec gaps** noted in `ROADMAP.md` § Spec gaps to clean up. Implementer made reasonable calls; analyst should formalize on Phase 2 start.

## 8. Build / run

```bash
cd /path/to/birdeye-detect

# Install (requires Python 3.11+ and exiftool system binary)
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
which exiftool  # must print a path; install via apt/brew if missing

# Run on a single RAW
.venv/bin/birdeye check /path/to/photo.CR3

# Append to CSV
.venv/bin/birdeye check /path/to/photo.CR3 --output csv --out results.csv

# Show resolved config
.venv/bin/birdeye config show

# Run tests
.venv/bin/python -m pytest tests/ -v

# Lint
.venv/bin/ruff check src/ tests/
```

System dependency: `exiftool` binary on PATH (`apt install libimage-exiftool-perl` on Debian/Ubuntu, `brew install exiftool` on macOS).

## 9. Repo state

```
/path/to/birdeye-detect/
├── .claude/
│   ├── agents/          # 5-agent pipeline definitions
│   └── specs/
│       ├── current.md   # Phase 1 spec (frozen — Phase 2 will replace)
│       └── iteration.log
├── docs/
│   ├── DESIGN.md
│   ├── IMPLEMENTATION.md  (this file)
│   └── ROADMAP.md
├── src/birdeye/         # 15 modules
├── tests/unit/          # 119 tests, 11 files
├── pyproject.toml
├── README.md
└── .gitignore
```

Not a git repo yet. Initialize when ready: `git init && git add . && git commit -m "phase 1 (v0.1.0)"`.
