# birdeye-detect — Roadmap

What's next. Living doc — update as phases ship.

For design rationale, see `DESIGN.md`. For Phase 1 actuals, see `IMPLEMENTATION.md`.

## Status

| Phase | Status | What |
|---|---|---|
| 1 | ✅ Shipped 2026-05-16 (v0.1.0) | Single-image RAW focus check, no ML, no batch |
| 2 | 📋 Planned | Batch + HTML report + suggestions |
| 3 | 📋 Planned | ML detector + hybrid strategy + hardware support |
| 4+ | 💡 Ideas | Specialized keypoint model, species ID, lens-aware tuning |

## Immediate next step before Phase 2 starts

### Real-RAW validation checklist

Phase 1 ships fully tested but mock-based. Before assuming v0.1.0 is production-ready, run this on a real machine with real RAW files:

- [ ] `pip install -e ".[dev]"` succeeds in a clean venv (Python 3.11+).
- [ ] `which exiftool` returns a path. If not: `apt install libimage-exiftool-perl` or `brew install exiftool`.
- [ ] `birdeye --version` prints `0.1.0`.
- [ ] `birdeye config show` prints a sorted table; values match defaults.
- [ ] `birdeye check <real.CR3>` on a known-sharp R5 photo:
  - exits 0
  - prints `verdict: perfect` (or at worst `good`)
  - `eye_location` is plausible (visually corresponds to the bird's eye)
  - `af_source: canon`
  - `camera`, `lens`, `aperture`, `shutter`, `iso` all populated from EXIF
- [ ] `birdeye check <real.ARW>` on a known-sharp A1 photo: same as above with `af_source: sony`.
- [ ] `birdeye check <known-soft.CR3>` (a photo you know missed focus): `verdict in {soft, missed}`, `focus_score < 0.65`.
- [ ] `birdeye check <photo-with-no-AF-data.CR3>` (e.g. manual focus): `verdict: no_af_data`, exit 0.
- [ ] `birdeye check <corrupt-file.CR3>`: exit 3, clean error message.
- [ ] CSV append: `birdeye check a.CR3 --output csv --out r.csv && birdeye check b.ARW --output csv --out r.csv` → 3 lines (header + 2 rows), no duplicate header.
- [ ] `BIRDEYE_CROP_RADIUS=128 birdeye config show` shows `crop_radius=128 source=env`.

If any of these fail, file as Phase 1.x bugs and fix before starting Phase 2.

### Spec gaps to clean up (analyst, before Phase 2)

The reviewer flagged these as spec ambiguities — implementer made reasonable calls; spec should formalize:

1. **Criterion 13 wording** — "the printed output … contains `degraded to trust`". Spec is ambiguous whether stderr counts as "printed output" for the CSV path. Implementer routes notes to stderr in CSV mode to keep the CSV row clean and machine-parseable. Spec should explicitly say "stdout or stderr."
2. **Edge case "AF point clipped" note ordering** — spec doesn't say whether the clip happens before or after AF coords are scaled from sensor to decoded image resolution. Implementation clips after scaling (correct in spirit). Spec should clarify.
3. **Canon AF coordinate origin** — spec implicitly assumes top-left (criterion 8 uses positive coords on an 8192×5464 frame). Implementation hard-codes top-left for R5/R7. Spec should make this explicit and call out that adding new Canon bodies requires confirming their origin convention.
4. **Criterion 25 surround geometry** — spec says the surround starts at L∞ = `surround_inner`. Implementation samples at L∞ ≥ `surround_inner + 1` for the Laplacian variant to keep the 3×3 kernel footprint clear of the eye crop. Either spec or test should acknowledge this 1-px gap.

When you start Phase 2, the analyst should fold these into a revised `.claude/specs/current.md` (renaming Phase 1's spec to `.claude/specs/phase1.md` for archival).

## Phase 2 — Batch + HTML report + suggestions

### Goal

Take Phase 1 from "works on one photo" to "triage a full shoot of 2000+ in a coffee break, with a browsable HTML report and conservative suggestions."

### Scope

**IN:**
- `birdeye batch DIR/` — process all `.CR3` and `.ARW` in a directory.
- Parallel decoding via `concurrent.futures.ProcessPoolExecutor` (`workers = CPU - 1` default).
- **Resumability** — if results.csv already has rows for files in the input set, skip them (`--force` to re-process). The user should be able to ctrl-C a long run and re-run without losing progress.
- **Progress bar** via `tqdm`.
- **Multi-format output**, simultaneous: `--output html,csv,json,sqlite` (comma-separated, repeatable).
  - **HTML report** with embedded RAW-preview thumbnails (extracted via `rawpy.extract_thumb`, no re-render cost). Sortable by score / verdict / filename. Default output.
  - **CSV**: extended Phase 1 format, one row per image.
  - **JSON sidecar**: `<name>.birdeye.json` next to each RAW (opt-in).
  - **SQLite**: single `.db` for cross-shoot queries (opt-in).
- **Suggestions** (`suggest/crop.py`, `suggest/exposure.py`) — text-only, conservative thresholds (see `DESIGN.md` § 3.2). Emitted in a new `suggestions: list[str]` field on `FocusResult`.

**OUT (still deferred):**
- ML detector — Phase 3.
- GPU/MPS/CUDA — Phase 3 (Phase 2 is CPU-only; RAW decode is the bottleneck, not metrics).
- Preview-image generation for crop suggestions (text suggestion only).
- Lightroom plugin / external integration beyond JSON sidecar.

### Architecture additions

```
src/birdeye/
  pipeline/
    batch.py            # ProcessPoolExecutor + tqdm + resumability
    discovery.py        # walk dir, filter by extension+EXIF Make
  output/
    html.py             # report template + thumbnail extraction
    json_sidecar.py
    sqlite_store.py
  suggest/
    crop.py             # subject fraction + composition heuristic
    exposure.py         # histogram + RAW-headroom analysis
```

### Key technical considerations

- **Per-worker model imports.** Each worker process imports `birdeye.*` fresh. Keep imports lazy where possible to minimize fork-start latency.
- **Memory.** A 45 MP RAW decoded to float32 RGB is ~540 MB. Don't hold more than `workers + 1` RAWs in memory at once. Don't `return` the full ndarray from worker functions — return the `FocusResult` only.
- **HTML thumbnails.** Use `rawpy.extract_thumb()` for the embedded preview (already proven in Phase 1 — `RawDecoded.preview_jpeg_rgb`). Re-encode to base64 inline in the HTML or write to a sibling `thumbs/` directory. Inline-base64 makes the report a single shareable file; sidecar dir keeps it leaner. Recommended: sidecar dir with relative `<img>` paths.
- **Resumability key.** Use `(file path, file mtime, file size)` as the dedup key in `results.csv`. Recomputing on a re-saved RAW should re-run; recomputing on the same file should skip.
- **Suggestion gating.** Suggestions need to be SILENT in the common case. Don't suggest "+0.3 EV" on every shot — only when histogram clearly indicates under/over-exposure. Threshold defaults documented in `DESIGN.md`.

### Phase 2 acceptance criteria sketches (analyst will refine)

- `birdeye batch tests/fixtures/shoot/` (synthesized 5-image dir) produces `results.csv` (5 data rows) + `report.html` (5 thumbnail tiles) + exit 0.
- Re-running the same command produces no new rows (idempotent).
- Re-running with one file's mtime bumped re-processes that file only.
- Ctrl-C mid-run leaves `results.csv` with all completed-so-far rows intact.
- A perfectly-framed, well-exposed photo produces ZERO suggestions.
- A photo with bird occupying < 10% of frame area produces exactly one crop suggestion.
- HTML report is sortable by score (client-side JS or pre-sorted server-side).

## Phase 3 — ML detector + hardware support

### Goal

Replace the "AF data missing → no_af_data verdict" path with a real fallback: a model that finds the bird's eye when EXIF can't tell us where it is. Add hybrid mode for cross-checking AF point against detection.

### Scope

**IN:**
- `--strategy hybrid` (default when ML extra installed), `--strategy detector-always`.
- `birdeye install ml` subcommand — pip-installs the `[ml]` extra into the running env with auto-detected device.
- `birdeye uninstall ml` — reverse.
- Detector: `ultralytics` YOLOv8 (default model `yolov8n`, default `imgsz=640`).
- Device auto-detection: `mps` on macOS, `cuda` on Linux+NVIDIA, `cpu` otherwise.
- Per-GPU adjustments:
  - Pascal (1080) → FP32 (FP16 is slower on Pascal — no tensor cores).
  - Ampere+ (3070/4070/4090) → FP16 enabled.
  - Apple Silicon M2+ → FP16 on MPS.
- `--device cuda|mps|cpu|cuda:1` override; `BIRDEYE_DEVICE` env var.
- `--model yolov8n|s|m|l|x`, `--imgsz 640|1280|1600` — pass-through to ultralytics.
- `--af-trust cross-check` finally has a detector to cross-check against. AF point must land inside a detected bird/head region or it gets flagged for review.

**OUT:**
- Custom-trained / fine-tuned models. Ship with stock YOLOv8 weights. Specialized weights are Phase 4.
- Batched GPU inference pipelining (single inference process serving N decode workers). Stays "each worker loads its own model" until profiling shows GPU starvation on real workloads.

### Architecture additions

```
src/birdeye/
  detect/
    bird_detector.py     # ultralytics wrapper, lazy import
    eye_localizer.py     # AF point + detection → final eye coord
    device.py            # detect mps / cuda / cpu, per-GPU tuning
  cli.py                 # new commands: install ml, uninstall ml
```

`detect/bird_detector.py` must do a **lazy import** of `ultralytics` / `torch`. The base install doesn't have these. Importing `birdeye` with no ML extra must not fail.

### Install / device matrix

| OS | Hardware | Torch wheel | Default device |
|---|---|---|---|
| macOS | Apple Silicon (M1+) | default `pip install torch` | `mps` |
| Linux/Win | NVIDIA Ampere+ (3070/4070/4090) | CUDA 12.x wheel, FP16 | `cuda` |
| Linux/Win | NVIDIA Pascal/Turing (1080/2070) | CUDA 12.x wheel, FP32 | `cuda` |
| Any | No GPU | CPU torch wheel | `cpu` |

`birdeye install ml` auto-detects and installs the right wheel; `--device cuda121|cuda118|cpu|mps` overrides.

### Phase 3 acceptance criteria sketches

- `birdeye install ml` on a macOS M-series box installs torch with MPS support; subsequent `birdeye check FILE` logs `device: mps` on first inference.
- `birdeye install ml` on a Linux+1080 box installs CUDA 12.x torch; `birdeye check FILE` logs `device: cuda, precision: fp32` (FP32 forced on Pascal).
- `birdeye check no-af-data.CR3 --strategy hybrid` succeeds where Phase 1 returned `no_af_data` — detector finds the bird, `eye_location` is non-None.
- `birdeye check ambiguous.CR3 --af-trust cross-check`: AF point lands outside detected bird → falls back to detector-derived eye → note `"af point outside detected bird; using detector eye location"`.
- Without ML extra installed: `birdeye check FILE --strategy hybrid` prints one stderr line `"hybrid requires [ml] extra; install with 'birdeye install ml'. Falling back to af-first."` and continues.
- Batch performance: 2000 RAWs on an 8-core box with a 4070 → completes in < 20 minutes (decode-bound, GPU under 30% util).

## Phase 4 and beyond (ideas, not committed)

These came up in design discussion but are explicitly deferred:

- **Specialized bird-eye keypoint model.** Fine-tune YOLOv8n on a few hundred labelled bird-eye keypoints; this beats YOLOv8x off-the-shelf at our task and runs ~5x faster. Real accuracy unlock for the no-AF-data and manual-focus cases.
- **Species identification.** Where bigger generic models help. Add `species` field to `FocusResult`. Could chain to eBird/iNaturalist for downstream tooling.
- **Lens-aware sharpness normalization.** Per-lens correction curves to compensate for known soft-wide-open / sharp-stopped-down characteristics. Probably overkill — relative sharpness already self-calibrates well — but might help in edge cases.
- **Crop preview generation.** Produce a suggested crop as a separate JPEG alongside the source RAW. Useful for one-look review.
- **Pipelined GPU inference.** Single inference process serving N CPU decode workers via a queue. Worthwhile only if profiling shows GPU starvation on real workloads (unlikely — RAW decode dominates).
- **Lightroom plugin / Capture One integration.** Hook the JSON sidecar into a star-rating workflow.
- **More camera bodies.** Canon R3, R6, R6 II; Sony A9 III, A7R V; Nikon Z9. Each requires an AF adapter — the pattern is in place.

## How to start the next phase

The 5-agent pipeline lives in `.claude/agents/`. The pattern:

1. Tell Claude: *"Kick off Phase 2"* (or 3, 4...).
2. The **orchestrator** subagent receives the goal, calls the **requirements-analyst** to write the next phase spec.
3. The analyst writes `.claude/specs/current.md`. Move the old one to `.claude/specs/phaseN.md` first for archival.
4. The analyst may ask 1–4 focused clarifying questions. Phase 1's reusable decisions are in [agent pipeline preferences memory](../../.claude/projects/-home-aron-testing-birdeye-detect/memory/feedback_agent_pipelines.md) — analyst should not re-ask about configurability, AF semantics, etc.
5. **python-image-coder** implements against the spec.
6. **code-reviewer** + **test-engineer** run in parallel.
7. Up to 3 fix iterations.
8. Final summary to the user.

Each new phase's spec should:
- Reference this roadmap doc.
- Inherit the design philosophy from `DESIGN.md` (configurability, AF semantics, conservative suggestions, RGB end-to-end, relative-not-absolute).
- Add new acceptance criteria specific to that phase's scope.
- Update `IMPLEMENTATION.md` (or write `IMPLEMENTATION_PHASE2.md`) when shipped.
