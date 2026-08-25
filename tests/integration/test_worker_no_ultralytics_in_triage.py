"""Spec § 6.7 — workers must not import ultralytics / torch in triage mode.

The triage architecture (§ 4.1 / criterion 13) preserves the slim-worker
contract: the worker emits the embedded JPEG bytes and returns; the
main process decodes the JPEG and runs YOLO. The worker must never
have ``ultralytics`` or ``torch`` in ``sys.modules`` after the call.

We spawn a fresh ``multiprocessing.Process`` (``spawn`` start method,
mirroring the real ``ProcessPoolExecutor`` context), call
``worker_decode_from_shm`` with ``triage_first=True``, and have the
child report its ``sys.modules`` keys back through a queue.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example CR3 / rawpy / pyexiftool not available",
    ),
]


# This function MUST be module-level so spawn can pickle it.
def _worker_probe(
    file_str: str, raw_shm_name: str, raw_size: int, rgb_shm_name: str, q: mp.Queue
) -> None:
    import sys

    # Triage-first import path: this is the live exercise.
    from birdeye.pipeline.worker import worker_decode_from_shm

    payload = worker_decode_from_shm(
        file_str, raw_shm_name, raw_size, rgb_shm_name, triage_first=True,
    )
    mods = sorted(sys.modules.keys())
    err = payload.get("error")
    q.put(
        {
            "error": err,
            "triage_extract_failed": payload.get("triage_extract_failed"),
            "triage_jpeg_bytes_len": (
                len(payload["triage_jpeg_bytes"])
                if payload.get("triage_jpeg_bytes") is not None
                else None
            ),
            "modules": mods,
        }
    )


def test_worker_does_not_import_ultralytics_or_torch_in_triage() -> None:
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    raw_bytes = src.read_bytes()
    raw_size = len(raw_bytes)

    # Use the same start method as the real pipeline.
    ctx = mp.get_context("spawn")
    raw_shm = shared_memory.SharedMemory(create=True, size=raw_size)
    rgb_shm = shared_memory.SharedMemory(
        create=True, size=8192 * 5464 * 3,  # comfortable upper bound
    )
    try:
        raw_shm.buf[:raw_size] = raw_bytes
        q: mp.Queue = ctx.Queue()
        proc = ctx.Process(
            target=_worker_probe,
            args=(str(src), raw_shm.name, raw_size, rgb_shm.name, q),
        )
        proc.start()
        # Generous timeout; the embedded-thumb extract is fast (~6 ms +
        # spawn startup of ~1 s).
        report = q.get(timeout=60)
        proc.join(timeout=10)
        assert not proc.is_alive(), "subprocess hung"
    finally:
        raw_shm.close()
        raw_shm.unlink()
        rgb_shm.close()
        rgb_shm.unlink()

    assert report["error"] is None, f"worker reported error: {report['error']!r}"
    # Triage succeeded → payload carries the JPEG bytes.
    assert report["triage_extract_failed"] is False
    assert report["triage_jpeg_bytes_len"] is not None
    assert report["triage_jpeg_bytes_len"] > 0

    mods = set(report["modules"])
    # The whole point: ultralytics + torch must not have been pulled in.
    assert "ultralytics" not in mods, (
        "worker imported 'ultralytics' in triage mode — criterion 13 violated"
    )
    assert "torch" not in mods, (
        "worker imported 'torch' in triage mode — criterion 13 violated"
    )
