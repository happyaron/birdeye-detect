# birdeye-detect — Performance Notes

Pipeline architecture, the `--profile-stages` instrumentation, and what we've learned about the throughput bottlenecks. Read this before opening any "make batch faster" branch — the easy wins are taken and the remaining ones have non-obvious failure modes (one of which cost us a regression in this very project; see § 6).

The numbers in this doc come from a 2503-file Canon CR3 shoot on a 7200 RPM HDD, 28 cores, 29 GB RAM, RTX-class CUDA GPU. Workload-specific. Treat the *relationships* between numbers as durable; treat the absolute values as a snapshot.

## 1. Pipeline topology (seq-io path)

`pipeline/batch.py::_run_pooled_seq_io` is the hot path for rotational disks. It is auto-selected when `pipeline/io_hints.is_rotational(input_dir)` returns True; the SSD path (`_run_pooled`) is a simpler "each worker opens its own file" design.

```
                                                    ┌─────────────┐
                                                    │ write thread│ → CSV, HTML, JSON, SQLite
                                                    │ (1 thread)  │
                                                    └─────▲───────┘
                                                          │
                            ┌──────────┐  ┌─────────┐  ┌──┴────────┐
ready_queue                 │ decode   │  │ main    │  │ sharpness │
 (size workers+3)           │ workers  │  │ thread  │  │ thread    │
                            │ (N proc) │  │ (YOLO + │  │ (1 thread)│
   ┌──────────┐ raw_shm     │          │  │ submit) │  │           │
HDD│ reader   │─────────────▶ raw→rgb  ├──▶ rgb-view├──▶ Laplacian │
   │ thread   │ (workers+2  │ decode   │  │ build,  │  │ + verdict │
   │ (1 thread│  regions)   │          │  │ precomp │  │           │
   │  + EXIF) │ rgb_shm     │          │  │ detect  │  │           │
   └──────────┘◀────────────┘          └──┘         │  │           │
                            └──────────┘            │  └───────────┘
                                                    └────────────────
```

Key design choices (see [`DESIGN.md`](DESIGN.md) for the *why*):

- **Single reader thread.** Concurrent worker-driven reads were collapsing HDD throughput from ~150 MB/s sequential to ~40 MB/s seek-bound. One reader walking the file list in cursor order pins the head to a sequential track.
- **Shared-memory IPC.** `raw_shm_pool` (default `workers+2` × 128 MB) carries file bytes reader→worker. `rgb_shm_pool` (default `workers + 3` × 168 MB) carries the decoded ~115 MB RGB ndarray worker→main. Pickle through `multiprocessing.Queue` would dominate at these sizes; SHM is zero-copy.
- **Oversized fallback.** Any file > `_MAX_RAW_BYTES` (currently 128 MB — sized for Sony A1 II uncompressed ARW with 23% slack) is dispatched via `_worker_decode` directly, where the worker opens the file itself. The seq-io optimization assumes most files fit the slot; oversized is rare. **Never skip a file.**
- **Single sharpness thread, single write thread.** Both are GIL-released-most-of-the-time CPU work; their per-image cost was below the decode cap, so keeping them serial costs no throughput. If decode becomes faster, sharpness is next-tightest — see § 7. Note this does **not** make CSV row order deterministic: `_drain_one_decode` sorts by cursor only among futures that are *already done*, so rows land in completion order (`.claude/specs/phase2.md` § Submission order). Compare two batch runs keyed by `file`, never positionally.
- **Main thread owns YOLO.** Only one process can hold a CUDA context affordably; workers must not import `ultralytics`/`torch` (criterion 13 in the Phase-2 spec).

## 2. Stable contracts in this pipeline

These do not change without a spec revision and the agent pipeline review.

- **Channel order RGB end-to-end.** Reader hands bytes to `decode_raw_from_bytes`, which calls `rawpy.postprocess(...)` → RGB. Never `cv2.imread` (returns BGR). Never re-convert mid-pipeline.
- **Coordinates `(x, y)` top-left origin** in all public APIs. NumPy `(y, x)` slicing is *internal* to metric helpers.
- **Exit codes (`docs/DESIGN.md` § 6.5) are a stable contract.** Don't invent new ones for new failure modes — map to the closest existing kind.
- **AF point ≠ focus quality.** AF data says WHERE to measure. Sharpness scoring at that location says WHETHER it's focused. Skipping the sharpness step because AF is present is a verdict bug, not an optimization.
- **EXIF dict shape** as returned by `io/exif.py::read_exif` is what every downstream module (`core/check.py`, `suggest/`, `output/`) consumes. If you change where EXIF comes from, the *shape and key names must remain identical*. Code that quietly switches strings ("f/8.0") to floats (8.0) will break formatting and break `focus_score` only on edge cases — catastrophic to debug post-merge.

## 3. The `--profile-stages` instrumentation

Enable with `birdeye batch --profile-stages …`. Off by default, sub-microsecond cost when off (`if cfg.profile_stages: …` boolean check on the hot path).

When on, every per-image stage transition gets timestamped via `time.perf_counter()`. The aggregator (`pipeline/profile.py::summarize_and_dump`) prints a P50/P90/max table to stderr at end of run and drops a per-image `profile.csv` next to the other outputs.

### 3.1 What each row means

| row | formula | interpretation |
|---|---|---|
| `read_proc` | `t_read_done - t_read_start` | reader thread's `f.read()` of the whole file into a raw_shm slot |
| `ready_q_wait` | `t_dispatched - t_read_done` | how long the record sat in `ready_queue` waiting for main to pop it |
| `decode_wall` | `t_decode_completed - t_decode_submitted` | round-trip from main's `pool.submit` to main's `fut.result` — includes IPC and worker idle |
| `decode_proc` | (worker-internal `perf_counter` delta) | actual libraw decode time — pure CPU, no IPC |
| `ipc_overhead` | `decode_wall - decode_proc` | residual: pickle in/out + queue wait + **time main was too busy to call `fut.result`** |
| `yolo_wait` | `t_yolo_start - t_decode_completed` | usually ~0; nonzero means main is starved for completed decodes |
| `yolo_proc` | `t_yolo_done - t_yolo_start` | `precompute_detections` (YOLO + AF candidate selection) — GPU + small CPU |
| `sharp_wait` | `t_sharp_submitted - t_yolo_done` | time main blocked because sharp_pool was at capacity |
| `sharp_wall` | `t_sharp_completed - t_sharp_submitted` | sharpness future round-trip — includes queue wait + processing |
| `write_wait`, `write_wall` | analogous | write pool same shape |

### 3.2 How to read the table

The summary footer prints two heuristics:

- `slowest stage (p50)` — highest median wall + processing time. **First place to look.**
- `longest wait (p50)` — highest median wait. The stage *downstream* of the actual throttle (it's hungry).

Combined: the bottleneck is the slowest `*_proc` or `*_wall` row that has a *low* upstream wait (so it isn't itself waiting on something else).

### 3.3 What `ipc_overhead` actually measures (do not misread this)

The name is historical and misleading. It does *not* measure pickle cost. The pickle round-trip of a result dict (preview JPEG dominates at ~1.5 MB) is ~30 ms; the rgb itself is in SHM and not pickled at all.

What it measures: `decode_wall - decode_proc`. That is "everything between main calling `pool.submit` and main collecting `fut.result`, minus libraw's CPU work." In practice this is dominated by:

- Worker pre-decode (EXIF subprocess, raw_shm bytes copy): ~200 ms
- Worker post-decode (rgb→rgb_shm write, return pickle, pipe send): ~30 ms
- **Worker idle waiting for the next pool input dispatch** when upstream supply rate < worker capacity

That last bucket is usually the largest. A worker that's finished its task and is sitting on `pipe.recv()` waiting for main to submit the next file looks indistinguishable from "IPC overhead" to a wall-time observer. If `ipc_overhead` is ~1.4 s and `decode_proc` is ~2.3 s, the worker is idle ~37% of the time — the upstream supply rate (reader, in our seq-io case) is the throttle, not IPC.

The formula that should hold under healthy pipeline load:

```
worker_utilization = decode_proc / decode_wall
```

If utilization < 80%, you are reader-bound or YOLO-bound, not decode-bound.

## 4. Bottleneck topology, in order

Snapshot from a workers=12 run on 200 CR3 files (HDD, sequential read window):

| stage | per-image | concurrency | aggregate ceiling |
|---|---|---|---|
| reader | 330 ms (`read_proc`) | 1 | 3.0 img/s |
| decode | 2.3 s (`decode_proc`) | 12 workers | 5.2 img/s |
| YOLO + precompute (main) | 106 ms (`yolo_proc`) | 1 main thread | 9.4 img/s |
| sharpness | ~250 ms (steady) | 1 thread | 4.0 img/s |
| write | ~250 ms (steady) | 1 thread | 4.0 img/s |
| **observed end-to-end** | — | — | **~2.75 img/s** |

The reader is the floor. Everything downstream has headroom. The observed 2.75 img/s is ~10% below reader's theoretical 3.0/s — that gap is pipeline ramp-up + tail drain on a finite shoot; it tightens with longer runs.

**A run cannot exceed the slowest single-threaded stage in this table.** Doubling workers helps decode, but if the reader doesn't get faster the workers just sit idle longer. We measured this directly — `--workers 8` and `--workers 12` finish 200 files in 81.5 s and 81.1 s respectively; the extra workers used more CPU (9.0 vs 7.6 cores avg) but the same wall-clock.

## 5. Why the reader is at ~91 MB/s, not the disk's ~150 MB/s

`iostat -xz 2 /dev/sda` during a workers=12 run reports ~67% disk utilization with average queue depth of 2.0. That queue depth is the smoking gun: the HDD is servicing **two** read streams concurrently. One is the reader thread doing 30 MB sequential reads. The other is the **12 worker `exiftool` subprocesses** opening the file path and seeking around for makernote tags.

Even though the file's pages are warm in the kernel page cache (the reader just read it), exiftool issues an `open()` + `read()` against the path, and the kernel — under memory pressure — sometimes drops pages between the reader's read and exiftool's read. More commonly, exiftool is seeking through different *parts* of the file (header, ifd0, makernote offset) which the kernel hasn't preloaded sequentially, forcing a head move.

We did not attempt this in this session, but `iostat`'s `avg_rareq-sz` of ~800 KB (versus the kernel's default 128 KB readahead) confirms aggressive readahead is happening — yet still only one head's worth of throughput.

The standing hypothesis: removing `exiftool` from the worker hot path moves average queue depth toward 1.0 and lifts reader throughput toward the disk's sequential rate. See § 6 for what didn't work and § 7 for what might.

## 6. What didn't work — preserve the lessons

### 6.1 `posix_fadvise(FADV_SEQUENTIAL)` on the reader's fd

We added it; throughput dropped 2.4%. Theory was bigger readahead → fewer round-trips. Reality: `FADV_SEQUENTIAL` *also* tells the kernel to drop pages aggressively after they're read past, which evicts cache lines the worker's exiftool would have benefited from. Reverted.

**Don't re-add FADV_SEQUENTIAL without first eliminating exiftool from the worker.** Their combined effect is worse than either alone.

### 6.2 Bigger `in_flight_sharp_cap`

We raised the sharpness queue cap from 2 → 6. Throughput dropped from 2.75 → 2.58 img/s. Sharpness backpressure wasn't the throttle; raising the cap only adds memory pressure on the rgb_shm pool and changes the steady-state ratio between stages — for the worse, in our case. Reverted.

**Don't tune a cap without first verifying the stage is the throttle via `--profile-stages`.**

### 6.3 Moving `exiftool` from worker to reader thread

This was an attempt to break the disk-head contention by running exiftool sequentially in the reader instead of N-times-in-parallel in workers. A persistent `ExifToolHelper` (one long-lived subprocess) was opened in the main process. Throughput dropped 2.75 → 2.22 img/s.

Why it failed: the reader thread became the new throttle. Reader's per-file cost went from ~330 ms (read only) to ~530 ms (read + sequential exiftool query). Even with a persistent helper avoiding fork cost, **serial exiftool >> parallel exiftool when there are 12 workers**. The disk-head contention was a smaller problem than reader being single-threaded.

Reverted. The right path is to **eliminate exiftool entirely from the per-file hot path**, not relocate it.

### 6.4 The "result-puller thread" red herring

The 1.4 s `ipc_overhead` p50 looked like a juicy target — it suggested main was bottlenecked on collecting worker results, and a separate puller thread would unblock it. We did the math before implementing:

- Reader supplies at 3 img/s
- Worker capacity at workers=12 is 5.2 img/s
- Workers are idle (decode_proc / decode_wall = 58% utilization)
- The 1.4 s ipc_overhead is mostly worker idle, not main-collection latency
- A puller would correctly attribute the wait time but not move throughput

Estimated gain from a puller: ~10%. Cost: ~50 lines of restructure in the main loop + a reorder buffer to preserve CSV order. We did not implement it.

**Rule of thumb: if `decode_proc / decode_wall < 0.8`, the bottleneck is upstream, not IPC.**

## 7. Open levers worth chasing

In rough order of effort/upside ratio.

### 7.1 Eliminate exiftool from the worker hot path (option "b") — SHIPPED, result smaller than predicted

**Status: shipped.** Implemented in `src/birdeye/io/exif_from_raw.py` + `src/birdeye/io/makernote_af.py`. The seq-io worker (`worker_decode_from_shm`) now builds the EXIF dict from `rawpy.RawPy.other` / `.lens` / `.sizes` plus a pure-Python ISOBMFF + TIFF byte parser that reads from the raw bytes already in the SHM slot. The single-image `birdeye check` path and the oversized-ARW fallback still use `read_exif(path)` — only the hot path changed.

**Measured outcome (same 100 CR3s, workers=12, A/B):**

| metric | with exiftool in worker | with libraw EXIF | Δ |
|---|---|---|---|
| throughput | 2.50 img/s | 2.55 img/s | **+2%** |
| `read_proc` p50 | 347 ms | 340 ms | −2% |
| `ipc_overhead` p50 | 1347 ms | 1182 ms | −12% |
| disk avg queue depth | 2.00 | **1.54** | **−23%** |
| disk r_await | 21.4 ms | 16.3 ms | −24% |
| disk util | 72% | 60% | −12pp |

**The disk-contention theory was correct but incomplete.** The avg queue depth drop from 2.0 → 1.54 directly proves the per-worker exiftool seeks are gone — the disk does see fewer competing read streams. r_await and util dropped accordingly. But the freed headroom did *not* convert into throughput. The reader thread is still single-threaded at ~340 ms per 30 MB file ≈ 88-91 MB/s sustained; with the contention removed, disk util just dropped from 72% to 60% — the reader isn't able to fill the freed bandwidth.

**What this tells you:** the reader thread's `f.read()` + memoryview copy into the SHM slot is bound by *something other than disk* (Python interpreter overhead, GIL release granularity on big reads, kernel readahead tuning, or `bytes(memoryview)` copy cost — not investigated). Removing disk contention can shift the bottleneck to that something-else without moving wall-clock throughput. The earlier prediction of "+30-50% throughput" was wrong; the actual gain is in the noise.

**Correctness still wins, though.** Zero `exiftool` subprocesses on the seq-io hot path, focus-score bit-identical on every example (`tests/integration/test_batch_focus_score_parity.py` + `tests/unit/test_makernote_af_parity.py` enforce this), 335 tests pass. The change shipped because it's a cleaner pipeline architecture even when the throughput delta is small, and it opens the door to investigating the reader-thread cap next without exiftool noise contaminating the measurement.

**What to chase next** if you want to lift reader throughput: profile the reader thread itself (`time.perf_counter()` around `open()`, `f.read()`, and the `shm_buf[:n] = data` line in `pipeline/reader.py::_read_into_shm`) under load and find out which call is the actual chokepoint. Suspects: the `f.read()` returning a giant `bytes` (allocation cost in CPython), the `memoryview` slice-assignment into SHM (memcpy speed-of-light limited but Python-call overhead per chunk if it's chunked anywhere), missing `posix_fadvise(WILLNEED)` so the kernel doesn't aggressively prefetch the next file while the current one decodes.

### 7.2 Parallel `sharp_pool` (max_workers=2-3) + cursor-ordered write reorder

Only useful *after* the reader cap is lifted. Currently sharpness has headroom. Once reader pushes ~5 img/s, single-thread sharpness at ~4 img/s becomes the next throttle.

Needs a small reorder buffer to preserve CSV row order (sharpness completions arrive out-of-order; writes consume from a cursor-keyed dict to emit in sequence).

### 7.3 Mode B — `--mode fast`, selective preview read — SHIPPED, opt-in

**Status: shipped, default off.** Instead of reading the whole ~30 MB RAW and demosaicing it, the reader `pread`s a ≤256 KB head, parses the CR3 `moov` to find the embedded full-res JPEG (`io/preview_locator.py`), `pread`s just those ~2.5–5.7 MB, and the worker decodes that JPEG to RGB. EXIF comes from the head bytes (`io/exif_from_head.py`), so libraw is never called on the success path. Spec: `.claude/specs/current.md`.

Measured with `python -m birdeye.validate_fast` (workers=2, CSV only), both passes over identical inputs:

| input set | files | full wall | fast wall | ratio |
|---|---|---|---|---|
| `examples/raw/` (9 CR3) | 9 | 12.6 s | 2.6 s | 4.8× |
| 41-file sample of the 2503-file HDD shoot | 41 | 43.7 s | 9.1 s | 4.8× |

**Read the caveat before quoting these.** The harness runs full mode first and fast mode second over the same files, so the fast pass reads a *warm* page cache (§ 8.2). These ratios are an upper bound on the cold-cache win, not a measurement of it. The mechanism (6× less data off the platter, no libraw demosaic) is real and both effects survive a cold cache, but the honest cold number has not been taken — drop caches between the two passes to get it.

Zero fall-throughs on both sets: 50/50 files located, read, decoded, and EXIF-parsed through the Mode B path. The locator parse itself is ~0.02 ms over the 256 KB head, so the fall-through path's wasted work is negligible.

**Throughput is not the interesting result — the verdict drift is.** Mode B scores the same scene ~0.2 focus-score higher than full mode, one-directionally, because the camera JPEG is sharpened. See `.claude/specs/current.md` § 9b.1 before doing anything with Mode B verdicts.

### 7.4 GPU sharpness

The Laplacian + sharpness scoring is a stock cv2 call that ports straight to cv2.cuda (or torch). Frees the sharpness thread entirely. Larger refactor; only attempt if § 7.1 and § 7.2 still leave a gap.

## 8. Methodology — avoid the traps that bit us

Performance results from this codebase have non-obvious confounds. Document the conditions or your numbers will mislead the next person (or the next you).

### 8.1 File-set variance is real and large

`decode_proc` p50 varies by ~15% across different 50-file slices of the same shoot. Birds with denser feathers, brighter highlights, or higher ISO take libraw longer to demosaic — same code, same camera, same shoot. We caught a false "regression" in this session because a post-change run sampled files with intrinsically heavier decode work than the pre-change run.

**Always A/B against the SAME files.** Build two parallel sample directories from the same physical files, run before/after on both, compare. Don't compare a 50-file slice at start-of-shoot to a 100-file slice at middle-of-shoot and call any difference a regression.

### 8.2 Page cache contamination across runs

A file read in run N+1 may be served entirely from page cache if run N just touched it. The reader looks instant, throughput looks great, you ship the change — and the real-world cold run is 2× slower.

Mitigations:
- For HDD sample work: pick file ranges large enough that the OS evicts earlier ones. 200 × 30 MB = 6 GB tends to push older pages out on a 29 GB box, but verify with `free -m` or `/proc/meminfo`.
- For tight A/B: drop caches between runs. Requires sudo: `echo 3 | sudo tee /proc/sys/vm/drop_caches`. Run cold A, drop, run cold B.
- Never compare warm-cache to cold-cache numbers.

### 8.3 Background CPU load contaminates `decode_proc`

`decode_proc` is per-worker CPU time. A background batch job or even a busy editor stealing cores will inflate it by 10–50%. We caught one such case in this session — an initial PPG-demosaic benchmark ran during an active 8-worker batch and reported wildly skewed numbers; the clean re-benchmark with no background load told the true story.

**Check `top` / `htop` before timing. Wait until the box is quiet.**

### 8.4 Variance band on a 200-file sample is ~10%

Don't claim a 3% improvement from a 200-file sample. Either run more files (the noise floor drops roughly as 1/√N) or run the same sample 3× and report median ± range.

### 8.5 Profile during, not after

`--profile-stages` data tells you where time went on the specific run that produced it. Don't infer one run's profile from another's wall time. If you suspect a stage shifted, re-profile.

## 9. Where the code lives

| concern | file | symbol |
|---|---|---|
| Pipeline orchestration (HDD path) | `src/birdeye/pipeline/batch.py` | `_run_pooled_seq_io` |
| Pipeline orchestration (SSD path) | `src/birdeye/pipeline/batch.py` | `_run_pooled` |
| Sequential reader thread | `src/birdeye/pipeline/reader.py` | `reader_thread`, `_read_into_shm` |
| Mode B reader thread | `src/birdeye/pipeline/reader.py` | `reader_thread_preview`, `_read_preview_into_shm` |
| Mode B preview locator | `src/birdeye/io/preview_locator.py` | `locate_preview_jpeg`, `locate_preview_jpeg_from_bytes` |
| Mode B worker + EXIF | `src/birdeye/pipeline/worker_preview.py`, `src/birdeye/io/exif_from_head.py` | `worker_preview_decode_from_shm`, `build_exif_from_head` |
| Ship-gate harnesses | `src/birdeye/validate_fast.py`, `src/birdeye/validate_triage.py` | `validate` |
| Worker entry points | `src/birdeye/pipeline/worker.py` | `worker_decode`, `worker_decode_from_shm` |
| SHM region pool | `src/birdeye/pipeline/shm_pool.py` | `ShmPool` |
| Disk-type detection | `src/birdeye/pipeline/io_hints.py` | `is_rotational`, `prefetch_file` |
| Profile-stages aggregator | `src/birdeye/pipeline/profile.py` | `summarize_and_dump` |
| Per-image RAW decode | `src/birdeye/io/raw.py` | `decode_raw`, `decode_raw_from_bytes` |
| EXIF read (exiftool subprocess) | `src/birdeye/io/exif.py` | `read_exif` |
| Focus-score regression test | `tests/unit/test_focus_score_baseline.py` | parametrized over `examples/raw/` |
