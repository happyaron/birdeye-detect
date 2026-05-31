# Feature: birdeye Phase 2 — YOLO bird detection integration

## Goal

Integrate YOLOv8 bird detection into the existing single-image focus check pipeline so that:
1. When AF data is missing, the detector finds the bird and measures sharpness there (replacing the `no_af_data` dead-end).
2. When AF data is present, the detector constrains peak search to within a detected bird bounding box (preventing lock-on to sharp bark/branches).
3. Two new strategies become available: `hybrid` (AF + detector cross-check) and `detector-always`.
4. All ML dependencies are optional -- base install remains lightweight.

This is a scoped pull-forward of the Phase 3 ML detector plan from `docs/ROADMAP.md` and `docs/DESIGN.md` sections 2.5, 3.4, and 4.1. Batch processing, HTML reports, and suggestions remain deferred.

## Inputs

All existing Phase 1 inputs remain unchanged. New inputs:

### New CLI flags
- `--strategy af-first|hybrid|detector-always` (default: `af-first`). When `[ml]` extra is not installed, `hybrid` and `detector-always` emit a stderr note and fall back to `af-first`.
- `--device cuda|mps|cpu|auto` (default: `auto`). Passed to the detector. `auto` resolves via `detect/device.py`. Env var: `BIRDEYE_DEVICE`.
- `--model PATH_OR_NAME` (default: `yolov8n.pt`). Model name or path passed to ultralytics. Env var: `BIRDEYE_MODEL`.
- `--imgsz INT` (default: `640`). Input resolution for YOLO inference. Env var: `BIRDEYE_IMGSZ`.
- `--conf FLOAT` (default: `0.25`). YOLO confidence threshold for detections. Env var: `BIRDEYE_CONF`.

### New config fields (same precedence: CLI > env > TOML > default)
- `device: str = "auto"`
- `model: str = "yolov8n.pt"`
- `imgsz: int = 640`
- `conf: float = 0.25`

### New optional dependency group
```toml
[project.optional-dependencies]
ml = [
    "ultralytics>=8.0",
    "torch>=2.0",
]
```

## Outputs

### FocusResult changes
- `af_source` type widens: `Literal["canon", "sony", "detector", "hybrid", "unknown"]`.
  - `"detector"` -- eye location came purely from YOLO detection.
  - `"hybrid"` -- AF point was present AND confirmed inside a detected bird bbox.
- `detection_bbox: tuple[int, int, int, int] | None` -- `(x1, y1, x2, y2)` of the bird bounding box in image coordinates. `None` when no detection ran or no bird found.
- `detection_confidence: float | None` -- YOLO confidence score for the selected bird detection. `None` when no detection.

### Verdict changes
- `no_af_data` verdict is still possible: when strategy is `af-first` AND AF data is missing AND detector is not available.
- When strategy is `hybrid` or `detector-always` and the detector finds a bird, the pipeline measures sharpness at the sharpest point within the bird bbox. Verdict is computed normally (`perfect|good|soft|missed`).
- When strategy is `hybrid` or `detector-always` and the detector finds NO bird, verdict is `no_detection` (new verdict value).
- `no_detection` is added to the Verdict literal. Exit code remains `0` (verdict produced).

### New notes strings
- `"ml extra not installed; falling back to af-first"` -- when hybrid/detector-always requested but ultralytics not importable.
- `"detector found N bird(s); using highest-confidence detection"` -- informational, when N >= 2.
- `"af point outside detected bird region; using detector eye location"` -- hybrid mode, AF disagrees with detection.
- `"af point confirmed inside detected bird region"` -- hybrid mode, AF agrees.
- `"no bird detected; verdict set to no_detection"` -- detector ran but found nothing.
- `"peak search constrained to bird bbox (x1,y1)-(x2,y2)"` -- when detection bbox constrains peak search.
- `"model load failed; falling back to af-first"` -- model file not found / download failed.
- `"requested device <dev> unavailable; using cpu"` -- device fallback.
- `"detection bbox smaller than crop radius"` -- when bbox area < crop_radius^2.

### Exit codes
No new exit codes. All detection outcomes (including `no_detection`) exit `0`.

## Architecture

### New modules

```
src/birdeye/
  detect/
    __init__.py
    bird_detector.py    # BirdDetector class, lazy ultralytics import
    eye_localizer.py    # combines AF + detection -> final eye coordinate
    device.py           # auto-detect cuda/mps/cpu
```

### Module responsibilities

#### `detect/device.py`
Pure function `resolve_device(requested: str = "auto") -> str`. Logic:
- `"auto"`: try `torch.cuda.is_available()` -> `"cuda"`, then `torch.backends.mps.is_available()` -> `"mps"`, else `"cpu"`.
- Explicit value: validate against `{"cuda", "mps", "cpu"}` and return as-is.
- Lazy-imports `torch`. If `torch` not installed, returns `"cpu"` (detector won't run anyway).
- No I/O. No side effects beyond the import.

#### `detect/bird_detector.py`
Class `BirdDetector`:
- `__init__(self, model: str, device: str, imgsz: int, conf: float)` -- stores params, does NOT load model yet.
- `detect(self, rgb: np.ndarray) -> list[Detection]` -- lazy-loads model on first call, runs inference, filters to bird class (COCO class 14), returns detections sorted by confidence descending.
- `Detection` dataclass: `bbox: tuple[int, int, int, int]` (x1, y1, x2, y2 in image coords), `confidence: float`, `class_id: int`, `class_name: str`.
- The `detect` method accepts RGB uint8 ndarray directly -- no BGR conversion. ultralytics accepts RGB ndarrays.
- Lazy import: `ultralytics` and `torch` are imported inside `detect()` on first call. Module-level import of `detect/bird_detector.py` must succeed without ML deps installed.
- `ml_available() -> bool` module-level function: returns `True` if `ultralytics` is importable.

#### `detect/eye_localizer.py`
Pure function `localize_eye(af_point: AFPoint | None, detections: list[Detection], gray: np.ndarray, cfg: Config) -> EyeLocalization`.

`EyeLocalization` dataclass:
- `eye_xy: tuple[int, int] | None`
- `source: Literal["canon", "sony", "detector", "hybrid", "unknown"]`
- `detection: Detection | None` -- the selected bird detection (if any)
- `notes: list[str]`

Logic by strategy:

**`af-first`** (default, no detector needed):
- If AF present AND detections non-empty: use AF point as seed, constrain `find_sharpest_peak` to best bird bbox. Source preserves AF source (`"canon"` / `"sony"`).
- If AF present AND no detections: use AF point with blind search_radius as today. Source preserves AF source.
- If AF absent: return `source="unknown"`, `eye_xy=None` (same as Phase 1).

**`hybrid`** (requires detector):
- Run detector. If no bird detected: `source="unknown"`, `eye_xy=None`, note `"no bird detected; verdict set to no_detection"`.
- If bird detected AND AF present:
  - If AF point is inside the best bird bbox: `source="hybrid"`, use AF as seed, constrain peak search to bbox. Note `"af point confirmed inside detected bird region"`.
  - If AF point is outside all bird bboxes: `source="detector"`, use bbox center as seed, constrain peak search to bbox. Note `"af point outside detected bird region; using detector eye location"`.
- If bird detected AND AF absent: `source="detector"`, use bbox center as seed, constrain peak search to bbox.

**`detector-always`**:
- Always run detector, ignore AF entirely.
- If bird detected: `source="detector"`, use bbox center as seed, constrain peak search to bbox.
- If no bird detected: `source="unknown"`, `eye_xy=None`.

### Changes to existing modules

#### `config.py`
- Add fields: `device`, `model`, `imgsz`, `conf`.
- Widen `Strategy` literal: `Literal["af-first", "hybrid", "detector-always"]`.
- Update `_SUPPORTED_STRATEGIES`, `_ENV_KEYS`, `_coerce`.
- `search_radius` coercion must also accept `0` (not just positive) since it can be disabled.

#### `core/result.py`
- Add `Verdict` value `"no_detection"`.
- Widen `AFSource` literal to include `"detector"` and `"hybrid"`.
- Add fields `detection_bbox` and `detection_confidence`.

#### `core/check.py`
- After EXIF/AF extraction and RAW decode, if strategy requires detector OR (strategy is `af-first` AND ML is available AND AF is present):
  - Lazy-check `ml_available()`.
  - If available: resolve device, instantiate `BirdDetector(cfg.model, device, cfg.imgsz, cfg.conf)`, run `detect(rgb)`.
  - Call `localize_eye(af, detections, gray, cfg)` to get the final eye coordinate and source.
- If strategy is `hybrid` or `detector-always` and ML not available: append fallback note, downgrade to af-first logic.
- When `eye_localizer` returns a detection bbox, pass it to `find_sharpest_peak` as a constraint (new `bbox` parameter).
- When no eye found (af absent, no detection): return appropriate verdict (`no_af_data` for af-first, `no_detection` for hybrid/detector-always).
- Important: for `af-first` without AF data, the RAW is still not decoded (preserve Phase 1 optimization). Detection only runs when the RAW is already being decoded.

#### `core/verdict.py`
- `classify_confidence` must handle the new `af_source` values. `"detector"` and `"hybrid"` are treated as non-`"unknown"` for the confidence classification (they are legitimate eye-location sources).

#### `metrics/sharpness.py`
- `find_sharpest_peak` gains an optional `bbox: tuple[int, int, int, int] | None` parameter. When set, the grid search is clipped to the bbox region instead of the blind `search_radius` circle. The `search_radius` parameter is still used for step size calculation.

#### `cli.py`
- Add `--strategy`, `--device`, `--model`, `--imgsz`, `--conf` options to `check_cmd`.
- Update help text. Remove the "Phase 1 only" note from strategy help.
- Pass new fields through `cli_overrides`.

#### `output/pretty.py`
- Print `detection_bbox` and `detection_confidence` when present.
- Print `af_source` values `"detector"` and `"hybrid"` cleanly.

#### `output/csv_writer.py`
- Add columns `detection_bbox`, `detection_confidence` after `sharpness_global_p95`.
- `detection_bbox` serialized as `"x1;y1;x2;y2"` (semicolon-delimited within the CSV field).

## Acceptance criteria

All testable with synthetic NumPy fixtures and mocked ultralytics. No real RAW files or GPU required.

### Detection module tests

1. **`ml_available()` reflects import state.** When `ultralytics` is importable, returns `True`. When not (mocked `ImportError`), returns `False`.

2. **`BirdDetector.detect()` lazy-imports.** Importing `birdeye.detect.bird_detector` does not import `ultralytics` or `torch`. The import happens inside `detect()`.

3. **`BirdDetector.detect()` filters to birds.** Given a mocked YOLO model that returns detections for classes `[0 (person), 14 (bird), 14 (bird), 15 (cat)]`, `detect()` returns exactly 2 `Detection` objects, both with `class_id=14`, sorted by confidence descending.

4. **`BirdDetector.detect()` maps bbox to image coords.** Given a mocked model returning a bird detection with xyxy `[100, 200, 300, 400]` at the inference resolution, `detect()` returns `Detection` with `bbox=(100, 200, 300, 400)` in original image coordinates (ultralytics handles scaling via `orig_shape`).

5. **`resolve_device("auto")` returns correct device.** Mock `torch.cuda.is_available() -> True`: returns `"cuda"`. Mock only `torch.backends.mps.is_available() -> True`: returns `"mps"`. Neither: returns `"cpu"`. `torch` not importable: returns `"cpu"`.

6. **`resolve_device` validates explicit values.** `resolve_device("cuda")` returns `"cuda"`. `resolve_device("invalid")` raises `ConfigError`.

### Eye localizer tests

7. **`af-first` with AF and no detector.** `localize_eye` with strategy `af-first`, AF at `(500, 500)`, no detections, returns `eye_xy` based on AF point, `source` preserving AF source (e.g. `"canon"`), `detection=None`.

8. **`af-first` with AF and a bird detection.** AF at `(500, 500)`, one bird detection bbox `(400, 400, 600, 600)`. Returns `eye_xy` from peak search constrained to bbox, `source` preserves AF source, `detection` is set, note contains `"peak search constrained"`.

9. **`hybrid` with AF inside bird bbox.** AF at `(500, 500)`, bird bbox `(400, 400, 600, 600)`. Returns `source="hybrid"`, note contains `"confirmed inside"`.

10. **`hybrid` with AF outside bird bbox.** AF at `(100, 100)`, bird bbox `(400, 400, 600, 600)`. Returns `source="detector"`, `eye_xy` is within the bbox, note contains `"outside detected bird"`.

11. **`hybrid` with AF but no bird detected.** AF at `(500, 500)`, empty detections list. Returns `source="unknown"`, `eye_xy=None`, note contains `"no bird detected"`.

12. **`hybrid` with no AF and bird detected.** AF is `None`, bird bbox `(400, 400, 600, 600)`. Returns `source="detector"`, `eye_xy` is within bbox.

13. **`detector-always` ignores AF.** AF at `(500, 500)`, bird bbox `(400, 400, 600, 600)`. Returns `source="detector"`, `eye_xy` is within the bbox (not at the AF point).

14. **`detector-always` with no bird.** AF at `(500, 500)`, empty detections. Returns `source="unknown"`, `eye_xy=None`.

### Pipeline integration tests

15. **ML fallback note.** With `ml_available()` mocked to `False` and `--strategy hybrid`, `check_focus` returns a result as if `af-first` was used, `af_source` is from AF adapter (not `"detector"`), and notes contain `"ml extra not installed; falling back to af-first"`.

16. **No-AF + detector-always finds bird.** AF mocked to `None`, detector mocked to return one bird at `(400, 400, 600, 600)` with conf 0.92 on a synthetic image with sharp patch at `(500, 500)` inside the bbox. `check_focus` with `strategy="detector-always"` returns `verdict in {"perfect", "good"}`, `af_source="detector"`, `eye_location` within bbox, `detection_bbox=(400, 400, 600, 600)`, `detection_confidence=pytest.approx(0.92)`.

17. **No-AF + no-detector -> no_af_data.** AF mocked to `None`, ML not available, strategy `af-first`. Returns `verdict="no_af_data"` (same as Phase 1).

18. **No-AF + detector finds nothing -> no_detection.** AF mocked to `None`, detector returns empty list, strategy `detector-always`. Returns `verdict="no_detection"`, exit code `0`.

19. **Peak search constrained by bbox.** On a 1000x1000 image with sharp bark texture at `(200, 200)` and a moderately sharp bird eye at `(500, 500)`, AF at `(480, 480)`, bird bbox `(400, 400, 600, 600)`: with bbox constraint, `eye_location` is within `(400, 400, 600, 600)`. Without constraint (Phase 1 behavior), peak search would have drifted to `(200, 200)`.

20. **`find_sharpest_peak` respects bbox parameter.** Call with `center=(500, 500)`, `search_radius=384`, `bbox=(400, 400, 600, 600)`. All evaluated grid points must have x in [400, 600] and y in [400, 600].

### Config tests

21. **New strategies accepted.** `load(cli_overrides={"strategy": "hybrid"})` succeeds. `load(cli_overrides={"strategy": "detector-always"})` succeeds.

22. **Device/model/imgsz/conf in config precedence.** `BIRDEYE_DEVICE=cuda` in env, no CLI override: `cfg.device == "cuda"`, `provenance["device"] == "env"`.

23. **`config show` displays new fields.** `birdeye config show` output includes rows for `device`, `model`, `imgsz`, `conf` with correct defaults.

### Output tests

24. **Pretty output includes detection info.** When `detection_bbox` is set, pretty output contains a line with the bbox coordinates and confidence.

25. **CSV columns extended.** CSV header includes `detection_bbox,detection_confidence` after `sharpness_global_p95`. `detection_bbox` value is formatted as `"x1;y1;x2;y2"`.

26. **Backward compatibility.** Phase 1 behavior is preserved: `birdeye check FILE` with no ML installed and default `--strategy af-first` produces identical output to Phase 1 for the same input (except for the two new CSV columns, which are empty).

## Edge cases

- **Multiple birds detected.** Use the highest-confidence bird detection. If strategy is `hybrid` and AF is inside a lower-confidence bird but not the highest-confidence one, prefer the bird containing the AF point (the photographer pointed there intentionally).
- **Bird bbox covers entire frame.** Treat as if no detection constraint (the bbox doesn't help narrow the search). Threshold: bbox area > 80% of frame area.
- **Bird bbox partially outside image bounds.** Clip bbox to image dimensions before constraining peak search.
- **YOLO model file not found.** ultralytics auto-downloads stock models on first use. If offline and model missing, the `detect()` call will raise -- catch and fall back to af-first with a note `"model load failed; falling back to af-first"`.
- **Very small bird bbox (< crop_radius^2 px area).** Still use it for constraining; peak search step will be small. Append note `"detection bbox smaller than crop radius"`.
- **`--device cuda` but no CUDA available.** `torch` will raise. Catch in `BirdDetector.detect()`, fall back to CPU, append note `"requested device cuda unavailable; using cpu"`.
- **`af-first` with ML available but no AF data.** Do NOT run detector in af-first mode when AF is absent -- preserve Phase 1 behavior exactly. The user must explicitly request `hybrid` or `detector-always` to get detection-based fallback.
- **`search_radius=0` with bbox constraint.** When peak search is disabled, use the bbox center (or AF point) directly as the eye coordinate without searching.

## Explicit assumptions

1. **COCO class 14 is "bird".** YOLOv8 pretrained on COCO uses class index 14 for birds. This is hard-coded in `bird_detector.py`.
2. **ultralytics handles input scaling.** We pass the raw RGB ndarray and `imgsz`; ultralytics resizes internally and maps bbox coordinates back to original resolution.
3. **Model weights auto-download.** Stock YOLOv8 models (`yolov8n.pt`, etc.) are downloaded by ultralytics on first use. This is the only network access the tool makes.
4. **No new exit codes.** Detection-related failures (model load, device mismatch) are handled gracefully with fallbacks and notes, not new exit codes.
5. **RGB end-to-end.** ultralytics YOLO accepts RGB ndarrays natively. No BGR conversion needed.
6. **`af-first` remains the default.** Users without ML installed see zero behavior change.
7. **Peak search within bbox uses the same grid mechanics** as the current `find_sharpest_peak`, just with the search bounds clipped to the detection bbox instead of a radius around center.
8. **`no_detection` is a new verdict distinct from `no_af_data`.** `no_af_data` means we never tried detection (af-first, no ML). `no_detection` means we ran the detector and it found no bird.
9. **Confidence classification treats `"detector"` and `"hybrid"` as legitimate sources** (not `"unknown"`), so they can produce `"high"` or `"medium"` confidence.
10. **For `af-first` strategy, detection is opportunistic.** When ML is available AND AF data is present, run detection to constrain peak search. When AF is absent, do NOT run detection -- return `no_af_data` as in Phase 1.

## Out of scope

- Batch processing, HTML reports, suggestions (separate Phase 2 features, not this spec).
- Custom/fine-tuned models -- ship with stock COCO YOLOv8 weights only.
- Batched GPU inference pipelining.
- `birdeye install ml` / `birdeye uninstall ml` subcommands (convenience, not required).
- Per-GPU precision tuning (FP16 vs FP32 on Pascal vs Ampere) -- use ultralytics defaults.
- Species identification.
- Changes to the `no_af_data` path in `af-first` mode (preserved exactly from Phase 1).

## Suggested approach (non-binding)

1. Start with `detect/device.py` (pure, no deps) and `detect/bird_detector.py` (lazy imports).
2. Build `detect/eye_localizer.py` as a pure function that takes AF + detections + config and returns the resolved eye coordinate.
3. Modify `metrics/sharpness.py` `find_sharpest_peak` to accept optional bbox constraint.
4. Wire detection into `core/check.py`: after EXIF read and RAW decode, conditionally run detector, call eye_localizer, pass bbox to peak search.
5. Extend `config.py` with new fields and strategy values.
6. Update CLI, pretty output, and CSV with new fields.
7. Tests: mock ultralytics model to return canned detections; test each strategy path through `check_focus`.
