# birdeye-detect

Python CLI that scores bird-eye focus on Canon `.CR3` and Sony `.ARW` RAW files. Phased build — Phase 1 (single-image focus check) shipped; Phase 2 (batch + HTML + suggestions) and Phase 3 (ML + hardware) planned.

## Read first

- **`docs/DESIGN.md`** — architecture, design philosophy, key formulas, conventions. Read before non-trivial changes.
- **`docs/ROADMAP.md`** — what's next, spec gaps, real-RAW validation checklist.
- **`docs/IMPLEMENTATION.md`** — Phase 1 module-by-module notes (frozen at v0.1.0).
- **`docs/PERFORMANCE.md`** — batch pipeline topology, `--profile-stages` instrumentation, bottleneck analysis, what didn't work (avoid the same dead ends), methodology gotchas. Read before any "make batch faster" branch.
- **`.claude/specs/current.md`** — active phase spec.

## Building new features

Use the agent pipeline in `.claude/agents/` rather than coding directly. Invoke the **orchestrator** with the feature ask; it dispatches `requirements-analyst → python-image-coder → (code-reviewer ∥ test-engineer)`, with up to 3 fix iterations.

For a new phase: archive the current spec (`.claude/specs/current.md` → `.claude/specs/phaseN.md`) before the analyst writes the new one.

## Anchor conventions (easy to miss)

- **Channel order is RGB end-to-end.** Never `cv2.imread` (returns BGR). `rawpy.postprocess(...)` and `PIL.Image.convert("RGB")` are the only image entry points.
- **Coordinates are `(x, y)` with top-left origin** in all public APIs. NumPy `(y, x)` slicing is internal.
- **`metrics/` does no I/O.** Pure NumPy/OpenCV. Pure-NumPy fallbacks for every cv2 call are intentional (lets the module import without OpenCV for test-environment convenience).
- **Exit codes are a stable contract** (see `docs/DESIGN.md` § 6.5). Don't add new ones without documenting.
- **AF point ≠ focus quality.** AF point says WHERE to measure; sharpness measurement says WHETHER it's focused. Never use AF presence alone to decide the verdict.

## Commands

```
pytest tests/                  # full suite (~0.5s)
ruff check src/ tests/         # lint
.venv/bin/birdeye check FILE   # run on a RAW
.venv/bin/birdeye config show  # show resolved config + provenance
```

Setup: `python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"`. Requires `exiftool` binary on PATH.
