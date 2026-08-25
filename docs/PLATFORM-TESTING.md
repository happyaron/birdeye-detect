# Testing birdeye-detect on Windows 11 and macOS

Everything in this repo has only ever run on Linux. This guide covers what to
ship to a Windows 11 (NVIDIA) box and an Apple Silicon Mac, how to set each one
up, what to run, and what to report back.

Read § 5 first if something fails — several failures listed there are *expected
findings*, not bugs to fix on the spot.

## 1. The artifact

Build on the Linux box (`python -m build`), which produces two files in `dist/`:

| file | what it's for |
|---|---|
| `birdeye_detect-0.1.0-py3-none-any.whl` | the install. Pure Python — the same wheel works on both targets; only the dependencies are platform-specific. |
| `birdeye_detect-0.1.0.tar.gz` | the **test** artifact. Carries `tests/` and `docs/` (see `MANIFEST.in`), so the target machine can run the suite against the code it installed. |

Copy **three** things to each target machine:

1. Both files from `dist/`.
2. A handful of RAWs — `examples/raw/*.CR3` is **not in git** (binaries aren't
   committed), so the fixtures have to travel out of band. Send all 9 of the
   files named in `tests/unit/test_focus_score_baseline.py`; they're the ones
   every integration test and the focus-score baseline are keyed to.
   Without them ~35 tests skip and the ship-gate harnesses can't run.
3. A directory of ~50 real shoot RAWs if you want throughput numbers that mean
   anything (9 files is too few to leave the pipeline ramp-up).

Unpack the sdist on the target; run tests from inside the unpacked directory.
`tests/conftest.py` puts the in-tree `src/` on `sys.path`, so the suite tests
the unpacked source. To be sure you're testing the *installed* wheel instead,
run from a directory that has no `src/` next to it.

## 2. Windows 11 + NVIDIA

### 2.1 Prerequisites

**Python.** Install 3.12 from python.org (not the Microsoft Store build — it
sandboxes paths in ways that confuse `%PATH%` lookups for `exiftool`). 3.13
works too; 3.12 has the widest wheel coverage for `rawpy` / `opencv-python`.
Tick "Add python.exe to PATH" in the installer.

**exiftool.** Required — `birdeye check` and the oversized-RAW path shell out
to it, and exit code 4 exists specifically for "it's missing".

- Reliable route: download the Windows package from
  <https://exiftool.org>, unzip, rename `exiftool(-k).exe` to `exiftool.exe`,
  and put its folder on `%PATH%`.
- Convenience route: `winget install --id OliverBetz.ExifTool` or
  `choco install exiftool`. I have not verified either package ID on a live
  machine — if the ID doesn't resolve, use the download.

Confirm before going further:

```powershell
exiftool -ver
python --version
```

**NVIDIA driver.** A current GeForce/Studio driver. CUDA Toolkit is *not*
needed — the PyTorch wheels bundle their own runtime.

### 2.2 Install, in this order

Order matters. `ultralytics` depends on `torch`, and on Windows the default
PyPI `torch` wheel is **CPU-only**. Install the CUDA build first so the
`[ml]` extra finds its dependency already satisfied:

```powershell
python -m venv C:\birdeye\venv
C:\birdeye\venv\Scripts\activate

# 1. CUDA torch FIRST — pick the cuXXX tag from https://pytorch.org/get-started/locally/
#    for your driver. cu124 is the example, not necessarily the current default.
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Then the app with the ML extra.
pip install "birdeye_detect-0.1.0-py3-none-any.whl[ml]"

# 3. Test runner.
pip install pytest
```

Verify CUDA actually landed — if this prints `False`, you got the CPU wheel
and everything below will silently run on CPU:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0))"
birdeye config show   # `device  auto  default`
```

### 2.3 Windows-specific settings

**UTF-8.** Your shoot directories have CJK names (`the-real-shoot`). Console
output handles them, but *redirecting* stdout to a file uses the legacy code
page and raises `UnicodeEncodeError`. Set this in the session before any run
whose output you plan to capture:

```powershell
$env:PYTHONUTF8 = "1"
```

**Memory.** The batch pipeline reserves shared memory up front:
`(workers + 2) x 128 MB` for RAW bytes plus `(workers + 3) x 168 MB` for
decoded RGB — about 3.1 GB at `--workers 8`. On Windows these are pagefile-
backed. Start with `--workers 4` and raise it once a run completes.

**Long paths.** If your RAW directories nest deeply, enable Win32 long paths
(`Computer Configuration → Administrative Templates → System → Filesystem →
Enable Win32 long paths`) or keep the test directory near the drive root.

## 3. macOS (Apple Silicon, M4)

### 3.1 Prerequisites

```bash
brew install exiftool
brew install python@3.12     # or python.org 3.12
exiftool -ver
python3.12 -c "import platform; print(platform.machine())"   # must print arm64
```

If that last command prints `x86_64` you're inside Rosetta — the wheels will
be Intel builds and MPS won't be available. Start a native terminal.

### 3.2 Install

No index gymnastics here: the default PyPI `torch` wheel for macOS arm64 is
the one you want, with MPS support built in.

```bash
python3.12 -m venv ~/birdeye/venv
source ~/birdeye/venv/bin/activate
pip install "birdeye_detect-0.1.0-py3-none-any.whl[ml]"
pip install pytest

python -c "import torch; print(torch.backends.mps.is_available())"   # expect True
```

`resolve_device("auto")` picks `mps` and sets FP16 on. **Test that explicitly**
— ultralytics on MPS has a history of half-precision quirks, and if it bites,
`--device cpu` is the comparison run that proves it (§ 4, step 6).

## 4. What to run

Same sequence on both machines. Stop and report if a step fails; later steps
build on earlier ones.

```bash
# 1. Unit suite — no fixtures needed. A minimal Linux install (no [ml], no
#    RAWs) gives 324 passed / 35 skipped; with the [ml] extra and the
#    fixtures present, most of those skips turn into passes. What matters
#    is that nothing FAILS.
cd birdeye_detect-0.1.0
python -m pytest -q

# 2. Same suite in a fixed order. Order-dependent failures are real bugs;
#    this repo has already produced two of them.
python -m pytest -q -p no:randomly

# 3. Copy the 9 CR3s into examples/raw/, then the integration suite.
python -m pytest -q -m integration

# 4. Single image. (`check` takes only pretty|csv; the JSON sidecar is a
#    batch output format.)
birdeye check examples/raw/4L3A0006.CR3
birdeye check examples/raw/4L3A0006.CR3 --output csv --out check.csv

# 5. Batch, default (full) mode.
birdeye batch examples/raw --output csv,html --out-dir out-full --workers 4

# 6. Device comparison. Verdicts should match; wall time should not.
birdeye batch examples/raw --output csv --out-dir out-gpu --device cuda   # or mps
birdeye batch examples/raw --output csv --out-dir out-cpu --device cpu

# 7. The two paths that force the sequential-IO reader — this is the code
#    that was Linux-only until now (see § 5.1). The most important step here.
birdeye batch examples/raw --output csv --out-dir out-triage --triage --workers 4
birdeye batch examples/raw --output csv --out-dir out-fast --mode fast --workers 4

# 8. Ship-gate harnesses. Exit 0 = pass, 2 = a bird-present file was missed.
python -m birdeye.validate_triage examples/raw
python -m birdeye.validate_fast examples/raw

# 9. Throughput, on the ~50-file directory. Writes profile.csv next to the CSV.
birdeye batch <shoot-dir> --output csv --out-dir out-perf --profile-stages --workers 4
```

### What to send back

- OS build, CPU, RAM, GPU; `python --version`; `pip freeze`.
- `torch.cuda.is_available()` / `torch.backends.mps.is_available()` output.
- The pytest summary line from steps 1–3, plus full tracebacks for any failure.
- Exit codes from steps 8.
- `out-perf/profile.csv` and the stderr summary table from step 9, with the
  file count and whether the run was cold- or warm-cache.
- The `results.csv` from steps 5 and 7 — comparing them against a Linux run of
  the same files is the real cross-platform correctness check.

## 5. Known risks, in the order they're likely to bite

### 5.1 The POSIX-only calls (fixed, but never executed on the targets)

The sequential-IO reader is the only module that touches raw file descriptors,
and it used four calls that don't exist everywhere:

| call | missing on | was |
|---|---|---|
| `os.major` / `os.minor` | Windows | `AttributeError` out of `is_rotational` → **every** `birdeye batch` run dies at dispatch |
| `os.posix_fadvise` | Windows **and** macOS | `AttributeError` out of the reader thread on `--triage` / `--mode fast` |
| `os.O_CLOEXEC` | Windows | same |
| `os.pread` | Windows | same |

All four are now probed at import (`pipeline/reader.py`, `pipeline/io_hints.py`)
with a seek+read fallback for `pread`, and `tests/unit/test_reader_portability.py`
simulates each absence on Linux. `os.O_BINARY` is also set where it exists —
without it the Windows CRT opens in text mode and silently mangles `0x1A` and
CRLF sequences inside RAW bytes, which would look like a decode bug, not an
I/O bug.

That said: **these paths have been reasoned about and unit-tested, not run.**
Step 7 above is the one that actually exercises them. Treat it as the highest-
value test in the list.

### 5.2 `--mode fast` / `--triage` force the sequential-IO pipeline

`is_rotational` is Linux-only and returns "unknown" elsewhere, so the HDD
pipeline is never *auto*-selected on Windows or macOS. But both `--triage` and
`--mode fast` force it regardless of disk type (they depend on the reader-owned
SHM slot lifetime). So the Linux-only code runs on the targets only via step 7.

### 5.3 Shared memory on Windows

`multiprocessing.shared_memory` is pagefile-backed on Windows, and `unlink()`
is a no-op there — segments die when the last handle closes. The pool holds
every handle in the parent for the run's duration, so this *should* be fine.
Symptom if it isn't: `FileNotFoundError` naming an `wnsm_*` segment, or workers
reading zeroed RGB. The multiprocessing start method is already `spawn`
everywhere, so there are no fork-inherited-state surprises.

### 5.4 The focus-score baseline may fail by a hair

`tests/unit/test_focus_score_baseline.py` pins 9 focus scores to **1e-6**,
captured on Linux. Those numbers come out of libraw's demosaic and OpenCV's
Laplacian — different SIMD paths and different library builds can move the last
few digits. A failure with a delta around 1e-9 to 1e-7 is a platform
floating-point finding, **not** a regression: record the deltas and send them,
don't relax the tolerance. A delta above ~1e-3 is a real difference in decode or
AF-point selection and needs investigating.

### 5.5 `typer` vendors its own click

Fixed while preparing this, and worth knowing because it only shows on a fresh
install: `typer >= 0.27` vendors its Click fork as `typer._click` and dropped
the standalone dependency, so `cli.main()`'s `import click` raised
`ModuleNotFoundError` on any new environment. `_click_exceptions()` now asks
typer first and falls back to standalone click. If usage errors ever stop
returning exit code 2, look there first.

### 5.6 Verdicts from `--mode fast` are not comparable to full mode

Not a portability issue, but don't let it confuse a cross-platform diff: the
preview substrate scores ~0.2 focus-score higher than libraw's demosaic, so
`soft` frames read as `good` / `perfect`. See `.claude/specs/current.md` § 9b.1.
Compare `--mode fast` output across platforms, never against full mode.

## 6. If you want a smaller first pass

Steps 1, 4, 5, and 7 in that order answer "does it work at all on this
machine" in about ten minutes. Everything else is depth.
