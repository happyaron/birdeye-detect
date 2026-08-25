"""Spec § 6.8 — triage decode + YOLO budget.

The spec target is < 100 ms on the user's GPU box; the test asserts a
generous CI bound of < 200 ms for the decode + (mock-fast) YOLO call.

Workflow:
  1. Extract the embedded JPEG bytes from a real CR3 once.
  2. Time ``_decode_triage_preview`` (PIL draft-mode JPEG → ndarray).
  3. Add the cost of a mock-fast ``_run_triage_yolo`` (returns 0.0
     immediately).
  4. Assert the total < 200 ms.

We measure best-of-3 to reduce JIT / first-call warmup noise on PIL.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import Config

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import rawpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and (_EXAMPLES_DIR / "4L3A0006.CR3").exists()


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example CR3 / rawpy / PIL not available",
)


def _grab_embedded_jpeg(path: Path) -> bytes:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        thumb = raw.extract_thumb()
        # ThumbFormat is JPEG for Canon CR3 examples.
        data = thumb.data
        assert isinstance(data, (bytes, bytearray))
        return bytes(data)


def test_triage_decode_plus_yolo_under_200ms() -> None:
    jpeg_bytes = _grab_embedded_jpeg(_EXAMPLES_DIR / "4L3A0006.CR3")
    cfg = Config()

    # Warm up PIL JPEG path (importlib + DCT table load).
    _ = batch_mod._decode_triage_preview(jpeg_bytes, cfg.triage_imgsz)

    best_ms = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        rgb = batch_mod._decode_triage_preview(jpeg_bytes, cfg.triage_imgsz)
        # Mock-fast YOLO: a fake detector whose detect_with_overrides
        # returns instantly.
        class _FastDetector:
            def detect_with_overrides(self, _rgb, *, imgsz, conf):  # noqa: ARG002
                return []

        max_conf = batch_mod._run_triage_yolo(_FastDetector(), rgb, cfg)
        dt = time.perf_counter() - t0
        best_ms = min(best_ms, dt * 1000.0)
        assert max_conf == 0.0  # empty detection list -> 0.0

    assert best_ms < 200.0, (
        f"triage decode+YOLO took {best_ms:.1f} ms (budget 200 ms)"
    )


def test_triage_decode_returns_uint8_rgb() -> None:
    """Sanity: the decoded ndarray is uint8 HxWx3 RGB."""
    jpeg_bytes = _grab_embedded_jpeg(_EXAMPLES_DIR / "4L3A0006.CR3")
    cfg = Config()
    rgb = batch_mod._decode_triage_preview(jpeg_bytes, cfg.triage_imgsz)
    assert rgb.dtype.name == "uint8"
    assert rgb.ndim == 3
    assert rgb.shape[2] == 3
    # Per spec § 4.4: 8192-wide preview at imgsz=640 lands on 2048x1366.
    # We just assert it's at least the YOLO minimum (320) per § 7 edge cases.
    assert min(rgb.shape[0], rgb.shape[1]) >= 320
