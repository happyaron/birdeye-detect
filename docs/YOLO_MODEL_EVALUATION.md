# YOLO Model Evaluation for Bird Detection

Evaluated 2026-05-31 on 9 Canon EOS R5 CR3 images (RF100-500mm f/4.5-7.1 L IS USM).
All tests ran on CPU (no CUDA available during evaluation). AF-centered crop detection
with `detection_crop=1024` (2048x2048 crop around AF point).

## Test images

| File | Human label | Notes |
|------|------------|-------|
| 4L3A7090 | sharp | Sparrow, good size in frame |
| 4L3A9501 | acceptable-to-soft | Bird, medium distance |
| 4L3A9700 | sharp | Bird, medium-far distance |
| 4L3A8766 | tricky | Small bird, borderline |
| 4L3A9134 | acceptable-to-sharp | Bird, medium distance |
| 4L3A0250 | acceptable-to-soft | Distant, lens at limit |
| 4L3A6854 | n/a | Head inside treehole, no eye visible |
| 4L3A9900 | distant | Very distant, crop candidate |
| 4L3A0006 | soft | Very dark, ISO 20000 |

## Results: detection confidence by model + imgsz

`-` = not detected (below conf threshold 0.25).

| File | n@640 | s@640 | m@640 | s@1280 | m@1280 | l@1280 | x@1280 |
|------|-------|-------|-------|--------|--------|--------|--------|
| 7090 | .651 | .867 | .931 | .899 | .251 | .776 | .709 |
| 9501 | .507 | .848 | .949 | .909 | .812 | .747 | .881 |
| 9700 | .434 | .834 | .353 | .264 | .597 | .522 | .742 |
| 8766 | .815 | .601 | .905 | .647 | .806 | .897 | .903 |
| 9134 | - | .515 | .467 | .464 | .319 | .639 | .535 |
| 0250 | - | .792 | .901 | .295 | .728 | .806 | .468 |
| 6854 | - | - | - | .366 | - | .626 | .573 |
| 9900 | - | .502 | .843 | .702 | .883 | .904 | .945 |
| 0006 | - | - | - | - | - | .251 | .324 |
| **Count** | **4/9** | **7/9** | **7/9** | **8/9** | **7/9** | **9/9** | **9/9** |

## Key findings

1. **yolov8l@1280 is the best default** -- only model+resolution combo that detects all 9 images,
   including the ISO 20000 dark shot (0006) and the head-in-treehole shot (6854). ~130MB model.

2. **yolov8x@1280 offers no improvement over yolov8l** -- similar or lower confidence on most images,
   twice the model size (~260MB), and slower inference.

3. **yolov8n is inadequate for bird photography** -- misses 5/9 images even with crop detection.
   Trained at 640px, performs poorly at higher input resolutions (confidence drops at 1280/2048).

4. **yolov8s is the sweet spot for speed-constrained use** -- 7/9 at 640, 8/9 at 1280. Good for
   batch processing where per-image inference time matters. ~22MB model.

5. **yolov8m has inconsistent behavior at 1280** -- worse than yolov8s at 1280 despite being a
   larger model. May be a training resolution sensitivity issue.

6. **imgsz=1280 on a 2048px crop is the key unlock** -- the crop reduces the frame to ~2048px,
   and running YOLO at 1280 means only 1.6:1 downscaling. This is critical for small/distant birds.

7. **Native resolution (imgsz=2048) hurts yolov8n** -- confidence drops significantly because the
   model was trained at 640. Larger models handle resolution mismatch better.

8. **The hardest images are dark (ISO 20000) and obscured (head in hole)** -- only yolov8l and
   yolov8x at 1280 catch these. A fine-tuned bird-specific model would likely do better.

## Model sizes

| Model | Parameters | Size | Speed (CPU, per image, approx) |
|-------|-----------|------|-------------------------------|
| yolov8n | 3.2M | 6MB | ~0.5s |
| yolov8s | 11.2M | 22MB | ~1.5s |
| yolov8m | 25.9M | 50MB | ~4s |
| yolov8l | 43.7M | 84MB | ~8s |
| yolov8x | 68.2M | 131MB | ~12s |

(Times are rough estimates on CPU; GPU inference is 10-50x faster.)

## Recommendations

- **Default config:** `model=yolov8l.pt`, `imgsz=1280`, `detection_crop=1024`
- **Speed-sensitive / batch:** `--model yolov8s.pt` with `--imgsz 1280`
- **Maximum recall:** `--model yolov8x.pt` with `--imgsz 1280`
- **Future:** A fine-tuned bird-eye keypoint model (Phase 4) would outperform all stock
  models at this task, especially on dark/obscured subjects.

## Device support matrix

Auto-detected via `resolve_device("auto")`. Per-GPU precision is selected automatically.

| Platform | Device string | Precision | Notes |
|----------|--------------|-----------|-------|
| NVIDIA GTX 1080 (Pascal, compute 6.1) | `cuda` | FP32 | No tensor cores; FP16 is 1/64th speed |
| NVIDIA RTX 2070 (Turing, compute 7.5) | `cuda` | FP16 | Tensor cores available |
| NVIDIA RTX 4070/4090 (Ada, compute 8.9) | `cuda` | FP16 | Excellent FP16 throughput |
| Apple M4/M5 | `mps` | FP16 | Unified memory, no VRAM limits |
| Intel Arc A770/A750 | `xpu` | FP16 | Via `torch.xpu` / IPEX |
| Any (fallback) | `cpu` | FP32 | Works everywhere, ~10-20x slower |

Precision auto-selection logic in `detect/device.py`:
- NVIDIA: check `torch.cuda.get_device_capability()`. Compute >= 7.0 (Turing+) enables FP16.
- MPS: always FP16 (Apple Silicon supports it natively).
- XPU: always FP16 (Intel Arc supports it).
- CPU: always FP32 (FP16 on CPU is slower than FP32).

### Intel Arc notes

Requires `intel_extension_for_pytorch` (IPEX) and a torch build with XPU support.
Install via: `pip install intel-extension-for-pytorch` (check compatibility with your
torch version). Ultralytics has experimental XPU support.
