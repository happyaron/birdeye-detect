"""Batch pipeline focus-score parity through the seq-io path.

Spec: .claude/specs/current.md § 8, criterion 2 / Required test #5.

Validates that the new EXIF source (build_exif_from_raw) produces identical
focus scores compared to the baseline captured via check_focus (which uses
the legacy read_exif path). We exercise this via two approaches:

1. Direct worker + check_focus_with_payload call chain (per-file) — avoids
   process spawning complexity and validates the full new EXIF path through
   to focus_score without needing to set up the full batch machinery.

2. (Informational) Notes that the `birdeye batch` CLI route is covered by
   the full batch integration, which the user runs manually after review.
"""

from __future__ import annotations

from multiprocessing import shared_memory
from pathlib import Path

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"

_BASELINE: dict[str, float] = {
    "4L3A0006.CR3": 0.5094421507954547,
    "4L3A0250.CR3": 0.5557986524392349,
    "4L3A6854.CR3": 0.5342256816857295,
    "4L3A7090.CR3": 0.5952218097931903,
    "4L3A8766.CR3": 0.5258939933465412,
    "4L3A9134.CR3": 0.5390229061833491,
    "4L3A9501.CR3": 0.5700153859417763,
    "4L3A9700.CR3": 0.5388601864946074,
    "4L3A9900.CR3": 0.5344329336621185,
}

_MAX_RGB_BYTES = 8192 * 5464 * 3  # ~134 MB ceiling for R5


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir()


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example RAWs / rawpy / pyexiftool not available",
)


class TestBatchFocusScoreParityViaWorker:
    """Validate focus_score parity through the new EXIF path.

    Calls worker_decode_from_shm (which uses build_exif_from_raw) then
    passes the result to check_focus_with_payload — the same chain the
    seq-io batch runs in the pool.
    """

    @pytest.mark.parametrize("name,baseline", sorted(_BASELINE.items()))
    def test_focus_score_matches_baseline_via_new_exif_path(
        self, name: str, baseline: float
    ) -> None:
        cr3_path = _EXAMPLES_DIR / name
        if not cr3_path.exists():
            pytest.skip(f"{name} not present")

        focus_score = _run_via_worker_and_check(cr3_path)

        assert focus_score is not None, f"{name}: focus_score is None"
        delta = abs(focus_score - baseline)
        assert delta < 1e-6, (
            f"{name}: focus_score drifted by {delta:.3e} via new EXIF path "
            f"(now={focus_score:.12f}, baseline={baseline:.12f})"
        )


def _run_via_worker_and_check(cr3_path: Path) -> float | None:
    """Run the new EXIF path through to focus_score.

    1. Read raw bytes into a raw_shm.
    2. Call worker_decode_from_shm -> gets exif from build_exif_from_raw.
    3. Reconstruct rgb from rgb_shm.
    4. Call check_focus_with_payload with the new exif.
    5. Return focus_score.
    """
    import numpy as np

    from birdeye.config import Config
    from birdeye.core.check import check_focus_with_payload
    from birdeye.pipeline.worker import worker_decode_from_shm

    raw_bytes = cr3_path.read_bytes()
    raw_size = len(raw_bytes)

    raw_shm = shared_memory.SharedMemory(create=True, size=raw_size)
    raw_shm.buf[:raw_size] = raw_bytes
    rgb_shm = shared_memory.SharedMemory(create=True, size=_MAX_RGB_BYTES)

    try:
        result = worker_decode_from_shm(
            str(cr3_path),
            raw_shm.name,
            raw_size,
            rgb_shm.name,
        )
    finally:
        raw_shm.close()
        raw_shm.unlink()

    if "error" in result:
        rgb_shm.close()
        rgb_shm.unlink()
        raise RuntimeError(
            f"worker_decode_from_shm failed: {result['error']!r} "
            f"(error_kind={result.get('error_kind')!r})"
        )

    rgb_shape = result["rgb_shape"]
    rgb_dtype = result["rgb_dtype"]
    rgb = np.ndarray(rgb_shape, dtype=rgb_dtype, buffer=rgb_shm.buf).copy()

    rgb_shm.close()
    rgb_shm.unlink()

    exif = result["exif"]
    cfg = Config()

    focus_result = check_focus_with_payload(cr3_path, rgb=rgb, exif=exif, cfg=cfg)
    return focus_result.focus_score
