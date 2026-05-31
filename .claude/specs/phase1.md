# Feature: birdeye Phase 1 — single-image focus check CLI

## Goal
A Python CLI tool `birdeye` that ingests a single Canon `.CR3` or Sony `.ARW` RAW file, uses the in-camera AF point as a hint for *where* the eye is, scores how sharp that location is relative to its surround and the full frame, and emits a verdict (`perfect|good|soft|missed|no_af_data`) with a 0.0–1.0 focus score. Phase 1 ships only the `birdeye check` and `birdeye config show` subcommands; batch, sidecars, suggestions, and ML detectors are explicitly later phases.

## Inputs
- **Image source:** a single file path passed as a positional argument to `birdeye check FILE`.
- **Accepted formats:** Canon `.CR3` (R5, R7), Sony `.ARW` (A1, A1 Mark II). Case-insensitive extension match; vendor is derived from EXIF `Make`/`Model`, not the extension.
- **Expected dimensions / channel layout:** native RAW resolution (R5 ≈ 8192×5464, R7 ≈ 6960×4640, A1 ≈ 8640×5760, A1m2 similar). Decoded as RGB uint8 ndarray, shape `(H, W, 3)`. Embedded JPEG preview also extractable as RGB uint8.
- **Other inputs (config, with precedence CLI > env `BIRDEYE_*` > `~/.config/birdeye/config.toml` > built-in defaults):**
  - `--crop-radius` / `BIRDEYE_CROP_RADIUS` / `crop_radius` (int px, default `64`): half-side of square eye crop.
  - `--surround-inner` / `BIRDEYE_SURROUND_INNER` / `surround_inner` (int px, default `64`): inner radius of annulus.
  - `--surround-outer` / `BIRDEYE_SURROUND_OUTER` / `surround_outer` (int px, default `192`): outer radius of annulus.
  - `--af-trust` / `BIRDEYE_AF_TRUST` / `af_trust` (`trust|cross-check`, default `trust`): in Phase 1 `cross-check` degrades to `trust` with a printed note (no detector yet).
  - `--strategy` / `BIRDEYE_STRATEGY` / `strategy` (`af-first`, default `af-first`): only `af-first` is implemented in Phase 1; other values rejected with a clear error.
  - `--output` / `BIRDEYE_OUTPUT` / `output` (`pretty|csv`, default `pretty`).
  - `--out` / `BIRDEYE_OUT` / `out` (path, default unset): destination file when `output=csv`.
  - `--threshold-perfect` / `--threshold-good` / `--threshold-soft` (floats, defaults below): verdict cutoffs on `focus_score`.
  - `--config` (path, default `~/.config/birdeye/config.toml`): override config file location.

## Outputs

### Return type
A `FocusResult` dataclass (or equivalent dict) produced by the core API and rendered by the CLI.

### Schema (`FocusResult`)
- `file: str` — absolute path of input.
- `verdict: Literal["perfect","good","soft","missed","no_af_data"]`.
- `focus_score: float | None` — `[0.0, 1.0]`, `None` only when `verdict == "no_af_data"`.
- `confidence: Literal["low","medium","high"]`.
- `eye_location: tuple[int, int] | None` — `(x, y)` in original image coordinates, `None` when `verdict == "no_af_data"`.
- `af_source: Literal["canon","sony","unknown"]`.
- `sharpness_eye: float | None` — variance-of-Laplacian on the eye crop.
- `sharpness_surround: float | None` — variance-of-Laplacian on the annular surround.
- `sharpness_global_p95: float | None` — 95th percentile of a tiled variance-of-Laplacian map over the full frame.
- `tenengrad_eye: float | None` — secondary metric on eye crop.
- `camera: str | None`, `lens: str | None`, `aperture: float | None`, `shutter: str | None`, `iso: int | None` — from EXIF; `None` if missing.
- `notes: list[str]` — human-readable advisories (e.g. `"af_trust=cross-check requested; degraded to trust (no detector in phase 1)"`).

### Public API surface
- `birdeye.io.raw.decode_raw(path: Path) -> RawDecoded` where `RawDecoded` has `.rgb: np.ndarray` and `.preview_jpeg_rgb: np.ndarray | None`.
- `birdeye.io.exif.read_exif(path: Path) -> dict` (raw pyexiftool output).
- `birdeye.af.adapter.extract_af_point(exif: dict) -> AFPoint | None` with `AFPoint(x: int, y: int, frame_w: int, frame_h: int, source: Literal["canon","sony","unknown"])`. Internally dispatches to `canon_adapter` / `sony_adapter` based on EXIF `Make`.
- `birdeye.metrics.sharpness.variance_of_laplacian(gray: np.ndarray) -> float`.
- `birdeye.metrics.sharpness.tenengrad(gray: np.ndarray) -> float`.
- `birdeye.metrics.sharpness.global_p95_sharpness(gray: np.ndarray, tile: int = 64) -> float`.
- `birdeye.core.check.check_focus(path: Path, cfg: Config) -> FocusResult`.
- `birdeye.config.load(cli_overrides: dict, config_path: Path | None) -> tuple[Config, dict[str, str]]` — returns resolved config plus a `provenance` map `field_name -> "cli"|"env"|"file"|"default"`.

### CLI surface
- `birdeye check FILE [--output pretty|csv] [--out PATH] [--crop-radius N] [--surround-inner N] [--surround-outer N] [--af-trust trust|cross-check] [--strategy af-first] [--threshold-perfect F] [--threshold-good F] [--threshold-soft F] [--config PATH]`.
- `birdeye config show [--config PATH]` — prints resolved key/value/provenance table.
- `birdeye --version`, `birdeye --help`.

### Side effects
- `pretty` output: prints a multi-line block to stdout (file, verdict, score, confidence, eye location, key sharpness numbers, EXIF summary, notes).
- `csv` output: appends one row to `--out` path. Header row is written iff the file does not yet exist or is empty. Columns in fixed order: `file, verdict, focus_score, confidence, eye_x, eye_y, af_source, sharpness_eye, sharpness_surround, sharpness_global_p95, camera, lens, aperture, shutter, iso`. UTF-8, `\n` line endings, RFC 4180 quoting via `csv.writer`.
- Logs go to stderr (default level `WARNING`, `-v` raises to `INFO`, `-vv` to `DEBUG`).
- No files written other than the CSV when `--out` is supplied; no network calls; no temp files left behind.

### Exit codes
- `0` — verdict produced (any of the five verdicts, including `no_af_data`).
- `2` — bad CLI usage (unknown flag, missing file, unsupported `--strategy`).
- `3` — unreadable / corrupt RAW file.
- `4` — missing `exiftool` binary on PATH.
- `5` — unsupported camera body (RAW decoded but vendor adapter rejects it).

## Acceptance criteria

Each criterion is independently testable in pytest using synthetic NumPy fixtures and/or mocked EXIF. No real RAW files are required for unit tests; integration tests against the real RAW pipeline are out of scope for Phase 1 acceptance and will live in a separate `tests/integration/` skip-by-default suite.

1. **Sharp-at-AF → perfect.** Given a synthetic 1000×1000 RGB image where a 256×256 patch centered at `(500, 500)` is white-noise (uniform in `[0, 255]`) and the rest is that same image Gaussian-blurred with `sigma=4`, and a mocked AF point at `(500, 500)`, `check_focus` returns `focus_score >= 0.8`, `verdict == "perfect"`, `confidence == "high"`, and `eye_location == (500, 500)`.
2. **Sharp-elsewhere → missed/soft.** Same 1000×1000 image but with the sharp 256×256 patch centered at `(200, 200)` and the mocked AF point at `(500, 500)`, `check_focus` returns `focus_score < 0.5` and `verdict in {"soft", "missed"}`.
3. **No AF data → no_af_data.** With `extract_af_point` mocked to return `None`, `check_focus` returns `verdict == "no_af_data"`, `eye_location is None`, `focus_score is None`, `af_source == "unknown"`, and exit code `0`.
4. **Uniform image → missed with low confidence.** Given a 1000×1000 image filled with a constant gray value and a mocked AF point at `(500, 500)`, `check_focus` returns `verdict == "missed"` and `confidence == "low"` (sharpness_eye ≈ 0, surround ≈ 0, global ≈ 0).
5. **Variance-of-Laplacian unit metric.** `variance_of_laplacian(noise_patch)` on a 64×64 uniform-random uint8 patch returns a value `> 1000.0`; on a 64×64 patch of constant value returns `< 1.0`.
6. **Tenengrad unit metric.** `tenengrad(step_edge_64x64)` (left half 0, right half 255) returns a value `> 100.0`; on a constant patch returns `< 1.0`.
7. **Global p95 ignores the eye region.** On a 1000×1000 image whose only sharp content is the 256×256 patch at the AF point, `sharpness_global_p95` is computed *excluding* a 1.5×crop_radius square around the AF point; result is approximately equal to the surround tile sharpness (within 10%).
8. **Canon AF adapter normalization.** Given a fixture EXIF dict mimicking a Canon R5 with `CanonAFInfo2` listing one in-focus AF point at sensor coords (3000, 2000) on an 8192×5464 frame, `extract_af_point` returns `AFPoint(x=3000, y=2000, frame_w=8192, frame_h=5464, source="canon")`.
9. **Sony AF adapter normalization.** Given a fixture EXIF dict mimicking a Sony A1 with `FocalPlaneAFPointLocation="0.5 0.5"` (normalized 0–1) on an 8640×5760 frame, `extract_af_point` returns `AFPoint(x=4320, y=2880, frame_w=8640, frame_h=5760, source="sony")`.
10. **AF adapter gracefully returns None.** Given an EXIF dict with no AF fields at all, `extract_af_point` returns `None` and does not raise.
11. **Config precedence — CLI beats env beats file beats default.** With `~/.config/birdeye/config.toml` containing `crop_radius = 80`, env `BIRDEYE_CROP_RADIUS=96`, and CLI `--crop-radius 128`, resolved `cfg.crop_radius == 128` and `provenance["crop_radius"] == "cli"`. Removing the CLI flag yields `96` / `"env"`; removing env yields `80` / `"file"`; removing the file yields `64` / `"default"`.
12. **`birdeye config show` reports provenance.** Running `birdeye config show` prints a table containing one row per config key with columns `key`, `value`, `source`, where `source` is one of `cli|env|file|default`. Output is deterministic (keys sorted alphabetically).
13. **`--af-trust cross-check` degrades with a note.** In Phase 1, invoking `birdeye check FILE --af-trust cross-check` succeeds with `verdict` produced as if `--af-trust trust` had been passed, and the printed output (pretty or CSV `notes`-equivalent stderr line) contains the substring `"degraded to trust"`. `birdeye config show` also shows the degradation note in stderr.
14. **CSV append, header-once.** With a non-existent path `results.csv`, `birdeye check a.CR3 --output csv --out results.csv` (with `check_focus` mocked) produces a file with exactly two lines: header + one data row. Re-running with `b.CR3` produces three lines (header + two data rows) — the header is NOT duplicated. Column order matches the spec exactly.
15. **CSV column contract.** The first line of any CSV written by Phase 1 is exactly `file,verdict,focus_score,confidence,eye_x,eye_y,af_source,sharpness_eye,sharpness_surround,sharpness_global_p95,camera,lens,aperture,shutter,iso`.
16. **Pretty output is the default.** `birdeye check FILE` with no `--output` flag prints to stdout, writes nothing to disk, and exits `0`.
17. **Unsupported strategy is rejected.** `birdeye check FILE --strategy hybrid` exits with code `2` and an stderr message naming `hybrid` and listing `af-first` as the only Phase 1 option.
18. **Missing exiftool surfaces a clean error.** When `pyexiftool` raises because the system `exiftool` binary is absent (mocked), `birdeye check FILE` exits with code `4` and stderr contains the substring `"exiftool"`.
19. **Corrupt RAW surfaces a clean error.** When `rawpy.imread` raises `rawpy.LibRawError` (mocked), `birdeye check FILE` exits with code `3` and stderr contains the substring `"could not decode"` (or similar) along with the path.
20. **Embedded preview API exposed.** `decode_raw(path).preview_jpeg_rgb` is a `numpy.ndarray` of dtype `uint8` and shape `(h, w, 3)` whenever the RAW contains a preview; the unit test mocks `rawpy` to confirm the wiring (real RAW parsing is integration-only).
21. **Verdict thresholds are configurable and documented.** Default thresholds: `perfect >= 0.85`, `good >= 0.65`, `soft >= 0.40`, else `missed`. Overriding `--threshold-perfect 0.95` causes a result that previously scored `0.86` to be classified `good` instead of `perfect`.
22. **Confidence rules.** `confidence == "high"` iff `af_source != "unknown"` AND `focus_score` is at least `0.10` away from the nearest verdict threshold. `confidence == "medium"` iff `af_source != "unknown"` AND within `0.10` of a threshold. `confidence == "low"` iff `af_source == "unknown"` OR all three sharpness measurements are below an absolute floor of `5.0` (variance-of-Laplacian units).
23. **Focus-score formula is deterministic.** `focus_score = clip(0.6 * eye_vs_surround + 0.4 * eye_vs_global, 0.0, 1.0)` where `eye_vs_surround = sharpness_eye / (sharpness_eye + sharpness_surround + eps)` and `eye_vs_global = sharpness_eye / (sharpness_eye + sharpness_global_p95 + eps)`, with `eps = 1e-6`. Given hand-picked `sharpness_eye=900, sharpness_surround=100, sharpness_global_p95=300`, `focus_score == pytest.approx(0.6*0.9 + 0.4*0.75, abs=1e-6)` i.e. `0.84`.
24. **Crop near image edge is clipped, not padded.** With an AF point at `(10, 10)` on a 1000×1000 image and `crop_radius=64`, the eye crop used for sharpness is `image[0:74, 0:74]` (shape `(74, 74)`), and no exception is raised.
25. **Annular surround excludes the eye crop.** The pixels used for `sharpness_surround` are those at L∞ distance in `[surround_inner, surround_outer]` from the AF point, intersected with image bounds, and the eye crop pixels are not double-counted.

## Edge cases the implementation MUST handle

- Empty file or zero-byte RAW → exit code `3` with clear message.
- Path does not exist → exit code `2` with clear message.
- File extension matches but `Make`/`Model` is a body not in the Phase 1 list (e.g. Canon R6, Sony A7R V) → exit code `5`; do not silently fall through to `source="unknown"`.
- RAW with no embedded preview → `decode_raw(...).preview_jpeg_rgb is None`; `check_focus` still works (it uses the full decoded RGB).
- EXIF present but AF fields missing or zero → `verdict == "no_af_data"`.
- AF point reported in coordinates outside frame bounds → clamp to bounds, append a note `"af point clipped from (x,y) to (x',y')"`, continue.
- Canon EXIF reports multiple AF points in focus → pick the one with the highest `InFocus` flag priority; if tied, pick the one closest to frame center.
- AF point at exact image corner → clipping (criterion 24) covers this; surround annulus is still computed from whatever pixels remain in bounds. If fewer than 100 surround pixels remain, set `sharpness_surround = sharpness_global_p95` and add a note `"surround underdetermined; substituted global p95"`.
- Constant / blown-out / fully-black region → `sharpness_eye` near zero; verdict `missed`, confidence `low`.
- Very small RAW (< 512×512 after decode) → decode still works; emit note `"image unusually small for a RAW; results may be unreliable"`; continue.
- Config file present but malformed TOML → exit code `2` with stderr pointing at the file and the parser error.
- Config file present but contains keys this Phase 1 build does not know (e.g. `batch_workers`) → ignore with a single `WARNING` log line; do not error.
- `--out` set without `--output csv` → exit code `2` ("--out requires --output csv").
- `--output csv` set without `--out` → exit code `2` ("--output csv requires --out PATH").
- CSV target path is a directory or unwritable → exit code `2` with stderr naming the path.

## Explicit assumptions

1. **Configurability everywhere** is a project-wide rule. Phase 1 exposes only the flags listed under "Inputs"; later phases will extend the same CLI > env > TOML > default precedence to new options (strategy variants, ML device, suggestion sensitivity, batch workers, etc.).
2. **AF point ≠ focus quality.** AF metadata answers *where to measure*; sharpness measurements answer *whether it is in focus*. The verdict is driven by sharpness ratios, never by AF presence alone.
3. **Relative sharpness, not absolute.** All thresholds in the verdict logic are ratios (eye vs surround, eye vs global p95). No raw variance-of-Laplacian number is compared against an absolute "in focus" cutoff except as a low-signal floor in the `confidence` rule.
4. **Conservative suggestion philosophy** applies project-wide. Phase 1 produces no suggestions; this note is recorded so Phase 2 implementers do not invent aggressive heuristics. Most images will get NO suggestion when that phase ships.
5. **Cameras in Phase 1:** Canon R5, R7 (`.CR3`) and Sony A1, A1 Mark II (`.ARW`). The vendor adapter pattern is `birdeye/af/canon.py`, `birdeye/af/sony.py`, dispatched by `birdeye/af/adapter.py` keyed on EXIF `Make`. Adding bodies is "register a model string and confirm field mapping" — no architectural change required.
6. **Strategy in Phase 1 is `af-first` only.** `--strategy` is accepted for forward compatibility but rejects anything else with exit code `2`.
7. **`--af-trust cross-check` is accepted but degrades to `trust`** in Phase 1, emitting a one-line note both at `check` time and in `config show`. This is by user direction so the flag is wired end-to-end before the Phase 3 detector exists.
8. **CSV is the only structured output in Phase 1.** JSON sidecars, HTML reports, and SQLite are deferred to Phase 2.
9. **Single-image only.** No directory traversal, no glob expansion, no parallelism, no resumability. `birdeye check` accepts exactly one path.
10. **`tomllib` (Python 3.11+ stdlib) is used for config parsing.** Minimum Python version is 3.11. Recorded so the implementer pins `requires-python = ">=3.11"` in `pyproject.toml`.
11. **Stack pin:** `rawpy`, `numpy`, `opencv-python`, `Pillow`, `pyexiftool`, `typer`. Dev: `pytest`, `ruff`. No `torch`, no `ultralytics`, no `scikit-image` in Phase 1.
12. **`exiftool` is a system dependency.** Documented in README (to be written by the coder); absence at runtime surfaces as exit code `4`, not a stack trace.
13. **Test fixtures are synthesized in NumPy.** No `.CR3` or `.ARW` binaries are committed to the repo. Integration tests against real RAW files (if added) live in `tests/integration/` and are skipped by default (`pytest -m integration` to opt in).
14. **Coordinates are `(x, y)` everywhere in the public API,** with origin at top-left, matching how AF points are typically reported and how the user thinks about them. Internal NumPy slicing is the implementer's concern.
15. **Focus-score formula is fixed in this spec** (criterion 23) so reviewer and tester have a single target. If a later phase changes the formula, a new spec revision must record it.
16. **Verdict thresholds and confidence band widths** (criteria 21, 22) are baked in as defaults but configurable via CLI/env/TOML. The defaults are deliberately conservative — better to say `soft` and be wrong than to say `perfect` and be wrong.

## Out of scope

- `birdeye batch` and any directory / glob input (Phase 2).
- HTML report rendering, SQLite store, JSON sidecars (Phase 2).
- Crop / exposure / "delete-this" suggestions (Phase 2).
- Resumable runs, progress bars, parallel workers (Phase 2).
- ML eye detector (YOLO, Mediapipe, custom) and the `hybrid` / `detector-first` strategies (Phase 3).
- GPU / MPS / CUDA device handling (Phase 3).
- Cross-checking AF metadata against a detected eye (Phase 3).
- Camera bodies beyond Canon R5/R7 and Sony A1/A1m2 (later phases — adapter pattern is in place).
- Lens-aware or aperture-aware normalization of sharpness numbers (later, if needed).
- Color science, white-balance correction, exposure analysis beyond reading EXIF (later phases).
- Any GUI, web UI, or API server.

## Suggested approach (non-binding hint to the coder)

- **Package layout:**
  ```
  src/birdeye/
    __init__.py
    cli.py                  # typer app: `check`, `config show`
    config.py               # Config dataclass + load() with precedence + provenance
    io/
      raw.py                # rawpy wrapper; returns RawDecoded(rgb, preview_jpeg_rgb)
      exif.py               # pyexiftool wrapper
    af/
      adapter.py            # dispatch on EXIF Make
      canon.py              # CanonAFInfo2 parsing
      sony.py               # AFPointSelected / FocalPlaneAFPointLocation parsing
      types.py              # AFPoint dataclass
    metrics/
      sharpness.py          # variance_of_laplacian, tenengrad, global_p95_sharpness
    core/
      check.py              # check_focus() orchestrator
      verdict.py            # score -> verdict + confidence
      result.py             # FocusResult dataclass
    output/
      pretty.py             # stdout renderer
      csv_writer.py         # append-with-header-once CSV
  tests/
    unit/                   # all Phase 1 acceptance criteria live here
    fixtures/               # numpy synth helpers; NO RAW binaries
  pyproject.toml
  ```
- **CLI:** use `typer` with one app and two subcommands. Keep `cli.py` thin — it parses args, builds `Config`, calls `check_focus`, hands result to a renderer.
- **Config:** a single `Config` dataclass; `load()` returns `(Config, provenance_dict)`. Resolve in order defaults → file → env → CLI, recording the source string each time a value is overwritten. `config show` prints the provenance dict.
- **RAW decode:** `rawpy.imread(path).postprocess(output_bps=8, no_auto_bright=True, use_camera_wb=True)` for the RGB array; `rawpy.imread(path).extract_thumb()` for the preview JPEG, decoded via `PIL.Image.open(BytesIO(...)).convert("RGB")` then `np.asarray`. Wrap both in a try/except that maps `LibRawError` to exit code 3.
- **EXIF:** one `ExifTool` instance per process (context manager). Read once, cache the dict, hand to the AF adapter and to `FocusResult` population in one pass.
- **AF normalization:** the canon adapter must handle the `CanonAFInfo2` array layout (NumAFPoints, AFAreaWidth/Height, AFAreaXPositions, AFAreaYPositions, AFPointsInFocus bitmask); the sony adapter must handle both pixel-coordinate (`FocalPlaneAFPointLocation` as `"x y"`) and normalized (`"0.5 0.5"`) variants, plus the older `AFPointSelected` zone-name form (map zone names to approximate frame fractions in a lookup table). Return `None` for unknown / empty data rather than guessing.
- **Sharpness:**
  - `variance_of_laplacian(gray)`: `cv2.Laplacian(gray, cv2.CV_64F).var()`.
  - `tenengrad(gray)`: `gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)`, `gy = cv2.Sobel(..., 0, 1, ...)`, return `np.mean(gx**2 + gy**2)`.
  - `global_p95_sharpness(gray, tile=64)`: tile the (eye-region-masked) grayscale into non-overlapping `tile×tile` blocks, compute variance-of-Laplacian per block, return `np.percentile(values, 95)`.
- **Verdict / confidence:** pure function `(focus_score, af_source, sharpnesses, thresholds) -> (verdict, confidence)`. No I/O. Easy to unit-test.
- **CSV writer:** open path in append mode; if `os.path.getsize(path) == 0` (or file does not exist), write the header first. Use `csv.writer` with `quoting=csv.QUOTE_MINIMAL`. Flush before returning so a crashed downstream process does not lose the row.
- **Errors:** define a small exception hierarchy (`BirdeyeError`, `RawDecodeError`, `ExifToolMissingError`, `UnsupportedCameraError`, `ConfigError`) and map them to exit codes in `cli.py` via a single `try/except` wrapper. Keep stack traces off stdout/stderr at default verbosity; `-vv` re-raises.
- **Linting / tests:** `ruff` with the default `[E, F, I, B]` ruleset plus `UP`; `pytest` with `pytest-cov` optional. Mark integration tests with `@pytest.mark.integration` and configure `addopts = "-m 'not integration'"` so the default `pytest` run is fast and hermetic.
