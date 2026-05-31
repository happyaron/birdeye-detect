# birdeye-detect — Design Doc

This doc captures the load-bearing design decisions and their rationale, not what got shipped (see `IMPLEMENTATION.md` for that) or what's next (see `ROADMAP.md`). Read this first if you're picking up the project.

## 1. Project goal

A Python CLI tool, `birdeye`, that ingests Canon `.CR3` and Sony `.ARW` RAW files, locates each bird's eye, scores how well-focused that eye is, and (eventually) suggests crop/exposure adjustments. Works on a single image or on a directory of 2000+, with resumable batch processing.

Primary user is a bird photographer triaging a shoot — looking for the question "did the camera nail focus on the eye?" answered fast and accurately across hundreds of files.

## 2. Domain constraints driving design

### 2.1 RAW formats

- Canon R5/R7 → `.CR3` (libraw via `rawpy`).
- Sony A1/A1m2 → `.ARW` (libraw via `rawpy`).
- Decoded image dimensions can differ from sensor resolution stored in EXIF (postprocessing, crop modes). AF coordinates must be **scaled** from sensor space to decoded space — easy to forget.
- RAW decode is the wall-clock bottleneck (~0.5–2 s per 45 MP file, libraw is CPU-bound). EXIF read is cheap (~tens of ms). Order operations accordingly.

### 2.2 AF point semantics

The single most important design realization:

> The AF point in EXIF tells you **WHERE** the camera tried to focus, not **WHETHER** the image is in focus.

Three failure modes the AF point cannot detect:
1. **AF missed the target** — locked onto a branch/wing/bokeh the algorithm mistook for the subject.
2. **AF found the target but didn't converge** — shutter fired before focus locked (fast bird + slow lens + low light).
3. **AF correct, motion blur during exposure** — eye sharpness destroyed regardless of focus.

Implication: AF point gives you a *candidate location*. Sharpness measurement at that location is the actual verdict. AF point alone is never sufficient.

### 2.3 Focus quality is relative, not absolute

A 600mm f/2.8 photo has razor-thin DOF. A 100mm f/8 photo has deep DOF. An absolute "sharpness > X = in focus" threshold fails across this range. The metric must self-calibrate:

- **Eye vs surround** — is the eye sharper than its immediate neighborhood?
- **Eye vs global** — is the sharpest region in the frame on the eye, or somewhere else?

Both ratios. Both bounded [0, 1]. No raw variance-of-Laplacian numbers compared against absolute thresholds (except as a low-signal floor for confidence reporting).

### 2.4 Vendor metadata differences

Canon and Sony store AF data differently:
- **Canon `CanonAFInfo2`** — array of AF point positions, `AFPointsInFocus` bitmask, coordinates in sensor pixels (top-left origin for R5/R7).
- **Sony `FocalPlaneAFPointLocation`** — string `"x y"`, either pixel coords or normalized [0, 1] depending on body/firmware. `AFPointSelected` is a legacy zone name on older firmware.

Adapter pattern is mandatory. Hardcoding either vendor's quirks into the core would be a maintenance disaster.

### 2.5 The detector vs AF tradeoff

We considered three eye-localization strategies:

| Strategy | When AF data present | When absent | Cost |
|---|---|---|---|
| **af-first** | trust AF point, score sharpness there | fall back to detector | light deps, fast |
| **detector-always** | run model on every image | same | adds ~2 GB torch+ultralytics |
| **hybrid** | both; agree=high confidence, disagree=flag | detector only | heaviest |

We landed on: **hybrid as default when ML extra is installed; af-first otherwise**, with all three selectable at runtime. Phase 1 ships af-first only (no detector yet).

## 3. Design philosophy

### 3.1 Configurability at every level

Every operationally-relevant value is overridable. Precedence:

```
CLI flag > env var (BIRDEYE_*) > ~/.config/birdeye/config.toml > built-in default
```

`birdeye config show` prints the resolved config with per-field `provenance` (`cli|env|file|default`) so users can debug precedence.

This applies to thresholds, crop radii, strategy, AF-trust, ML device, output format, sensitivity — everything. New features must use the same precedence chain.

### 3.2 Conservative suggestion thresholds

The user explicitly asked: *"do not be too sensitive, it's fine to not mention that for most cases unless a heavier crop / other tune are needed."*

Phase 2 must honor this. Defaults:
- Crop suggestion only if subject occupies < ~15% of frame area, OR sits with < 5% edge margin on the active side.
- Exposure suggestion only if > 2% pixels clipped in highlights, OR eye region in bottom decile of histogram, OR mean luminance < 0.15 / > 0.85 in linear space.

Mid-cases stay silent. Better to under-suggest than nag.

### 3.3 Phased, end-to-end-usable releases

Each phase ships a tool the user can actually use on real photos:
- **Phase 1** (shipped): single image, AF-point + sharpness, CSV output. Works for ~95% of in-camera-AF shots without any ML.
- **Phase 2**: batch + HTML report + suggestions. Still no ML.
- **Phase 3**: ML detector + hybrid strategy + GPU/MPS/CUDA support.

This phasing was a deliberate user choice. Don't merge them.

### 3.4 Specialized > scaled (for the ML detector)

For bird detection, YOLOv8n at 640 px is ~88% mAP. YOLOv8x is ~93% — 20× the compute for 5%. Bird is an easy class.

Higher leverage upgrades (in order):
1. **Increase input resolution** (640 → 1280) for better small-object recall. Cheap and effective for finding eyes.
2. **Task-specialized model** — a YOLOv8n *fine-tuned on bird-eye keypoints* beats YOLOv8x off-the-shelf at our task.
3. **Scaling the generic model** is the *last* lever, not the first.

Phase 3 default: YOLOv8n @ 640. Expose `--imgsz` and `--model` as user-tunable. Treat custom keypoint models as a Phase 4 option, not a v1 requirement.

## 4. Architecture

### 4.1 Package layout (Phase 1, will grow)

```
src/birdeye/
  __init__.py           # __version__
  cli.py                # typer app: check, config show
  config.py             # Config dataclass + load() with precedence + provenance
  errors.py             # exception hierarchy (one class per exit code)
  io/
    raw.py              # rawpy wrapper → RawDecoded(rgb, preview_jpeg_rgb)
    exif.py             # pyexiftool wrapper with prefixed-key flattening
  af/
    types.py            # AFPoint(x, y, frame_w, frame_h, source)
    adapter.py          # dispatch on EXIF Make
    canon.py            # CanonAFInfo2 parsing (top-left origin)
    sony.py             # FocalPlaneAFPointLocation + AFPointSelected
  metrics/
    sharpness.py        # variance_of_laplacian, tenengrad,
                        # global_p95_sharpness, surround_*
  core/
    result.py           # FocusResult dataclass
    verdict.py          # focus_score, classify_verdict, classify_confidence (pure)
    check.py            # check_focus() orchestrator
  output/
    pretty.py           # stdout renderer
    csv_writer.py       # append-with-header-once
```

Phase 2 adds `pipeline/batch.py`, `output/html.py`, `suggest/{crop,exposure}.py`.
Phase 3 adds `detect/bird_detector.py`, `detect/eye_localizer.py`, device handling under `ml/`.

### 4.2 Module responsibilities

- **`io/*`** — only place that touches the filesystem and external binaries. Validates at boundary (file exists, decodable). Maps third-party exceptions to our `BirdeyeError` subclasses.
- **`af/*`** — pure transformation from EXIF dict to `AFPoint | None`. No I/O.
- **`metrics/*`** — pure NumPy/OpenCV. No I/O. Pure-NumPy fallbacks for every cv2 call so the module imports without OpenCV (test convenience).
- **`core/verdict.py`** — pure functions `(score, sharpnesses, af_source, thresholds) → (verdict, confidence)`. Trivially unit-testable.
- **`core/check.py`** — the orchestrator. Composes io → af → metrics → verdict.
- **`output/*`** — render-only. Never compute.
- **`cli.py`** — thin: parse args, build `Config`, call `check_focus`, route exceptions to exit codes.

This layering matters. Future phases must preserve it — if you find yourself doing I/O in `metrics/`, stop.

## 5. Key formulas (load-bearing)

### 5.1 Focus score

```
eye_vs_surround = sharpness_eye / (sharpness_eye + sharpness_surround + eps)
eye_vs_global   = sharpness_eye / (sharpness_eye + sharpness_global_p95 + eps)
focus_score     = clip(0.6 * eye_vs_surround + 0.4 * eye_vs_global, 0.0, 1.0)
eps             = 1e-6
```

Worked example: `eye=900, surround=100, global=300 → 0.84`.

The 60/40 weighting prioritizes local sharpness (the dominant signal) but uses global as a sanity check ("is something *else* sharper than the eye?").

### 5.2 Verdict thresholds (defaults, configurable)

```
focus_score >= 0.85 → perfect
focus_score >= 0.65 → good
focus_score >= 0.40 → soft
else                → missed
no AF data          → no_af_data (focus_score=None, eye_location=None)
```

### 5.3 Confidence rules

```
high   = af_source != "unknown" AND focus_score is >= 0.10 from the nearest threshold
medium = af_source != "unknown" AND within 0.10 of a threshold
low    = af_source == "unknown" OR all three sharpness measurements < 5.0
```

The "all three" matters — `sharpness_eye`, `sharpness_surround`, `sharpness_global_p95` must independently fall below the floor. (If `surround` is substituted with `global_p95` due to underdetermined annulus, that substituted value is **excluded** from the "all three" check — only truly independent signals count.)

### 5.4 Surround geometry

- **Eye crop**: square of half-side `crop_radius` (default 64 px), clipped at image bounds, NOT padded.
- **Surround annulus**: L∞ distance from AF point in `[surround_inner+1, surround_outer]` (default `[65, 192]`). The `+1` keeps the 3×3 Laplacian kernel footprint clear of the eye crop — without it, eye sharpness leaks into surround variance.
- **Global p95 exclusion**: tiles whose bounding box **intersects** the `1.5 × crop_radius` square around the AF point are excluded. Tile-center-based exclusion was a bug — tiles partially overlapping the eye region contaminated the global stat.

## 6. Conventions

### 6.1 Coordinates: (x, y), top-left origin

All public APIs use `(x, y)` with origin at top-left. NumPy slicing internally flips to `(y, x)` — implementer's concern, not the user's.

### 6.2 Channel order: RGB end-to-end

`rawpy.postprocess(...)` returns RGB. `PIL.Image.convert("RGB")` returns RGB. We never use `cv2.imread` (which returns BGR). Grayscale conversion uses `cv2.COLOR_RGB2GRAY`, not `cv2.COLOR_BGR2GRAY`.

Future code: if you reach for cv2's image I/O, **stop** and ask why.

### 6.3 Dtype/range: uint8 [0, 255] at boundaries, float64 inside math

- RAW decode and preview extraction → uint8 ndarray.
- Laplacian and Sobel operations → cast to float64 internally (overflow risk on uint8).
- Verdict / score math → Python float.

### 6.4 Pipeline order

Inside `check_focus`:
```
stat path → read EXIF (cheap, fails fast on missing exiftool) →
extract AF point → if None: return no_af_data, skip RAW decode →
decode RAW → scale AF coords → eye crop + surround annulus →
sharpness metrics → score → verdict + confidence → FocusResult
```

The exif-before-raw ordering was a fix in iteration 2 — saves ~10s of unnecessary RAW decode when exiftool is missing or AF data is absent.

### 6.5 Exit codes (stable contract)

| Code | Meaning |
|---|---|
| 0 | verdict produced (any of the five verdicts including `no_af_data`) |
| 2 | bad CLI usage (unknown flag, missing file, unsupported strategy) |
| 3 | unreadable / corrupt RAW |
| 4 | missing `exiftool` binary on PATH |
| 5 | unsupported camera body (RAW decoded but vendor adapter rejects it) |

`BirdeyeError` subclasses map 1:1 to these. Don't add new exit codes lightly — if you need to, document them here.

## 7. What we are NOT doing (intentional non-goals)

- **No GUI / web UI / API server.** CLI only.
- **No color science / white balance / RAW editing.** We read EXIF for context; we don't reprocess pixels for output.
- **No lens-aware normalization.** Relative sharpness handles aperture/focal length implicitly; we don't apply per-lens correction curves.
- **No species identification.** Future option, not core.
- **No cloud / network calls.** Everything runs locally. (Phase 3 may download model weights once at install/first-use — that's the only network access.)
- **No silent fallbacks.** If we can't find an eye, we say so. If AF data is missing, we report `no_af_data`. We don't make up plausible-looking results.

## 8. Pipeline / development workflow

This project is built using the 5-agent pipeline in `.claude/agents/`:

```
requirements-analyst → python-image-coder → (code-reviewer ∥ test-engineer) → fix loop (≤3 iter)
```

Driven by the **orchestrator** subagent. Each phase's spec lives at `.claude/specs/current.md`; phase transitions are logged to `.claude/specs/iteration.log`.

For Phase 2/3, start the new orchestrator with a fresh spec covering only that phase's scope. Don't try to spec multiple phases at once — Phase 1's spec was ~200 lines as a single phase and that's near the cognitive limit.

See `ROADMAP.md` for what each future phase covers.
