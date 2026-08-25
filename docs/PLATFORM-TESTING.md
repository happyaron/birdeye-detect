# Testing birdeye-detect on Windows 11, WSL2, and macOS

Everything in this repo has only ever run on Linux. This guide covers what to
ship to a Windows 11 (NVIDIA) box and an Apple Silicon Mac, how to set each one
up, what to run, and what to report back.

Three runtimes, answering different questions:

| runtime | what a green run proves |
|---|---|
| **native Windows** (§ 2) | the Windows code path works. Nothing else does this. |
| **WSL2** (§ 3) | the *Linux* path works on your NVIDIA hardware. Fastest route to a usable GPU pipeline; proves nothing about Windows. |
| **macOS arm64** (§ 4) | the macOS path works, and MPS inference behaves. |

Read § 6 first if something fails — several failures listed there are *expected
findings*, not bugs to fix on the spot.

## 1. The artifact

Build on the Linux box (`python -m build`), which produces two files in `dist/`:

| file | what it's for |
|---|---|
| `birdeye_detect-0.1.0-py3-none-any.whl` | the install. Pure Python — one wheel for all three runtimes; only the dependencies are platform-specific. |
| `birdeye_detect-0.1.0.tar.gz` | the **test** artifact. Carries `tests/` and `docs/` (see `MANIFEST.in`), so the target machine can run the suite against the code it installed. |

Copy **three** things to each target machine (for WSL, copy them into the
distro's own filesystem, not `/mnt/c` — see § 3.3):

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

## 3. WSL2 on the same Windows box

WSL2 gets you the host NVIDIA card with none of the Windows-specific setup, and
it is the better place to actually *use* the tool on that machine. It is not a
substitute for § 2.

**What a green WSL run does not tell you.** WSL2 is a real Linux kernel:
`os.pread`, `posix_fadvise`, `os.major`/`os.minor`, `O_BINARY`, POSIX shared
memory and process spawning all behave exactly as they do on the dev box. Every
shim in § 6.1 goes unexercised. WSL validates the Linux path *on your GPU* —
useful in its own right, since that's what proves `device.py`'s FP16 choice and
ultralytics' CUDA behaviour on your specific card — but a Windows verdict it is
not.

### 3.1 Prerequisites

Install a current NVIDIA **Windows** driver (the WSL GPU stack rides on it) and
a WSL2 distro:

```powershell
wsl --install -d Ubuntu-24.04
wsl --version          # confirm WSL 2, not WSL 1
```

**Do not install an NVIDIA Linux driver inside the distro.** That is the single
step that breaks GPU passthrough — the driver comes from the Windows side and is
projected in via `/usr/lib/wsl/lib`. Inside WSL, check:

```bash
nvidia-smi             # should list the host card
```

### 3.2 Install

```bash
sudo apt update
sudo apt install -y python3.12-venv libimage-exiftool-perl
exiftool -ver

python3.12 -m venv ~/birdeye/venv
source ~/birdeye/venv/bin/activate

# Linux CUDA wheels — same index selection as native Windows; check
# https://pytorch.org/get-started/locally/ for the current cuXXX tag.
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "birdeye_detect-0.1.0-py3-none-any.whl[ml]"
pip install pytest

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3.3 Put the RAWs inside the distro, not on `/mnt/c`

This is the one that will quietly ruin your numbers. Files under `/mnt/c` or
`/mnt/d` are reached through the 9p bridge to the Windows filesystem, which
carries per-operation overhead that native ext4 in the distro's VHDX does not.
For a workload that reads 30 MB per file, thousands of times, that tax dominates
everything `docs/PERFORMANCE.md` measures — the reader-thread analysis there
assumes reads land on a block device.

Options, best first:

1. Copy the test RAWs into the distro (`~/shoot/`) and run against that.
2. `wsl --mount \\.\PHYSICALDRIVE<n>` to attach the physical disk to WSL
   directly, bypassing 9p.
3. If you must read from `/mnt/*`, say so when reporting numbers — and expect
   `--mode fast` to look *better* than it does on Linux, because reading 5 MB
   instead of 30 MB is a bigger win when every byte pays a bridge tax.

### 3.4 Two limits to check before a big run

**Shared memory.** The pipeline reserves `(workers + 2) x 128 MB` plus
`(workers + 3) x 168 MB` of POSIX shared memory — about 3.1 GB at
`--workers 8`, allocated from `/dev/shm`. Check it has room:

```bash
df -h /dev/shm
free -m
```

WSL2 also caps the VM's RAM (roughly half the host's by default). Both the VM
memory and `/dev/shm` are adjustable — VM memory in `%UserProfile%\.wslconfig`
(`[wsl2]` / `memory=16GB`), `/dev/shm` by remounting the tmpfs. Undersized, the
failure looks like a shared-memory allocation error part-way into a run, not a
clean up-front rejection.

**Disk-type detection doesn't work.** `is_rotational` reads `/sys/block`, which
under WSL describes the *virtual* disk — it reports non-rotational even when
your photos sit on a spinning drive, so the sequential-IO pipeline never
auto-engages. `--triage` and `--mode fast` force it regardless, so those two
still exercise the reader; plain `birdeye batch` will take the SSD path.

### 3.5 What to run

The § 5 sequence, unchanged. When reporting, mark the results as WSL and say
where the RAWs lived (`/mnt/*` vs in-distro) — without that the throughput
numbers can't be compared to anything. Steps 1–3 and 8 are the transferable
ones; steps 7 and 9 measure a stack that is neither Linux-on-metal nor Windows.

## 4. macOS (Apple Silicon, M4)

### 4.1 Prerequisites

```bash
brew install exiftool
brew install python@3.12     # or python.org 3.12
exiftool -ver
python3.12 -c "import platform; print(platform.machine())"   # must print arm64
```

If that last command prints `x86_64` you're inside Rosetta — the wheels will
be Intel builds and MPS won't be available. Start a native terminal.

### 4.2 Install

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
`--device cpu` is the comparison run that proves it (§ 5, step 6).

## 5. What to run

Same sequence on all three runtimes (on Windows use PowerShell, otherwise a
shell; the commands are otherwise identical). Stop and report if a step fails;
later steps build on earlier ones.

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
#    that was Linux-only until now (see § 6.1). The most important step here.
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

## 6. Known risks, in the order they're likely to bite

### 6.1 The POSIX-only calls (fixed, but never executed on the targets)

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

### 6.2 `--mode fast` / `--triage` force the sequential-IO pipeline

`is_rotational` is Linux-only and returns "unknown" elsewhere, so the HDD
pipeline is never *auto*-selected on Windows or macOS. But both `--triage` and
`--mode fast` force it regardless of disk type (they depend on the reader-owned
SHM slot lifetime). So the Linux-only code runs on the targets only via step 7.

Under WSL the detection is worse than unavailable — it answers confidently and
wrongly, because `/sys/block` describes the virtual disk rather than the drive
your photos are on (§ 3.4).

### 6.3 Shared memory on Windows

`multiprocessing.shared_memory` is pagefile-backed on Windows, and `unlink()`
is a no-op there — segments die when the last handle closes. The pool holds
every handle in the parent for the run's duration, so this *should* be fine.
Symptom if it isn't: `FileNotFoundError` naming an `wnsm_*` segment, or workers
reading zeroed RGB. The multiprocessing start method is already `spawn`
everywhere, so there are no fork-inherited-state surprises.

### 6.4 The focus-score baseline may fail by a hair

`tests/unit/test_focus_score_baseline.py` pins 9 focus scores to **1e-6**,
captured on Linux. Those numbers come out of libraw's demosaic and OpenCV's
Laplacian — different SIMD paths and different library builds can move the last
few digits. A failure with a delta around 1e-9 to 1e-7 is a platform
floating-point finding, **not** a regression: record the deltas and send them,
don't relax the tolerance. A delta above ~1e-3 is a real difference in decode or
AF-point selection and needs investigating.

### 6.5 `typer` vendors its own click

Fixed while preparing this, and worth knowing because it only shows on a fresh
install: `typer >= 0.27` vendors its Click fork as `typer._click` and dropped
the standalone dependency, so `cli.main()`'s `import click` raised
`ModuleNotFoundError` on any new environment. `_click_exceptions()` now asks
typer first and falls back to standalone click. If usage errors ever stop
returning exit code 2, look there first.

### 6.6 Verdicts from `--mode fast` are not comparable to full mode

Not a portability issue, but don't let it confuse a cross-platform diff: the
preview substrate scores ~0.2 focus-score higher than libraw's demosaic, so
`soft` frames read as `good` / `perfect`. See `.claude/specs/current.md` § 9b.1.
Compare `--mode fast` output across platforms, never against full mode.

## 7. If you want a smaller first pass

Steps 1, 4, 5, and 7 of § 5, in that order, answer "does it work at all on this
machine" in about ten minutes. Everything else is depth.

If you only have appetite for one runtime on the Windows box, pick by goal:

- **"I want to run this over my library on that machine."** WSL2 (§ 3). Faster
  to set up, GPU works, and it runs the code path that has actually been
  exercised for months.
- **"I want to know whether birdeye works on Windows."** Native Windows (§ 2).
  Nothing else answers it — and if native Windows is never going to be tested,
  the honest move is to delete the Windows shims rather than carry untested code
  that implies support we haven't verified.
