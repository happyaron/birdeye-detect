# birdeye-detect

A single-image focus check CLI for Canon (`.CR3`) and Sony (`.ARW`) RAW files.
It reads the in-camera AF point from EXIF, measures sharpness at that location
relative to its surround and the full frame, and emits a verdict
(`perfect | good | soft | missed | no_af_data`) with a `0.0`–`1.0` focus score.

This is **Phase 1**: `birdeye check FILE` and `birdeye config show` only. No
batch, no ML detector, no suggestions, no HTML/JSON/SQLite output.

## Requirements

- Python `>=3.11` (uses the stdlib `tomllib`).
- A working `exiftool` binary on `PATH` (used via `pyexiftool`).

On Debian/Ubuntu: `sudo apt install libimage-exiftool-perl`.
On macOS (Homebrew): `brew install exiftool`.

## Install

```
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Usage

```
# Pretty output to stdout
birdeye check path/to/image.CR3

# Append one row to a CSV (header written once, on first run)
birdeye check path/to/image.CR3 --output csv --out results.csv

# Show resolved config and where each value came from
birdeye config show
```

### Config precedence

`CLI flag` > `BIRDEYE_*` env var > `~/.config/birdeye/config.toml` >
built-in default. `birdeye config show` prints the resolved value and
provenance for every configurable field.

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Verdict produced (including `no_af_data`). |
| 2 | Bad CLI usage (missing file, unknown flag, unsupported strategy). |
| 3 | RAW file unreadable or corrupt. |
| 4 | `exiftool` binary missing from `PATH`. |
| 5 | RAW decoded but the camera body is not supported in Phase 1. |

## Docs

- [`docs/DESIGN.md`](docs/DESIGN.md) — design philosophy, key formulas, conventions, why decisions were made.
- [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) — Phase 1 module-by-module notes, public API, test coverage, the 8 bugs caught in review and their fixes.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Phase 2 (batch + HTML + suggestions), Phase 3 (ML + hardware), spec gaps for the analyst, real-RAW validation checklist.
- [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) — batch pipeline topology, `--profile-stages`, bottleneck analysis, and the optimizations that didn't work.
- [`docs/PLATFORM-TESTING.md`](docs/PLATFORM-TESTING.md) — building the artifact and running it on Windows 11 (NVIDIA) and Apple Silicon, plus the platform-specific risks.

Pick this up in a future session by reading `DESIGN.md` first.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
