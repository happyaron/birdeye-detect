"""Spec § 7.14 / criterion 9 — Mode B worker is slim.

The Mode B worker must NOT import ``ultralytics``, ``torch``, or
``rawpy`` on the success path. Those heavy modules are the whole reason
the worker exists as a separate process: importing torch in every
worker would dominate per-file wall time.

Spawn a fresh Python subprocess that:
  1. Creates two ``multiprocessing.shared_memory.SharedMemory`` regions.
  2. Fills the raw region with [head_bytes || preview_bytes] for a
     synthetic 1024x1024 JPEG generated in-process (no fixtures
     required, no CR3 needed).
  3. Synthesizes minimal CR3-shaped head bytes carrying a Canon ExifIFD
     so ``build_exif_from_head`` succeeds — too involved; we instead
     monkey-patch ``build_exif_from_head`` to return a canned dict so
     the test is hermetic.
  4. Calls ``worker_preview_decode_from_shm``.
  5. Asserts the call returns a success record AND
     ``ultralytics``/``torch``/``rawpy`` are NOT present in
     ``sys.modules`` afterwards.

The subprocess is necessary because the test process itself may have
already imported torch via ultralytics import side-effects from other
tests; we need a clean interpreter to check the worker doesn't pull
them in.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def _has_real_deps() -> bool:
    try:
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _has_real_deps(), reason="PIL not available"),
]


_PROBE_SCRIPT = textwrap.dedent(
    r"""
    import io
    import json
    import sys
    from multiprocessing import shared_memory

    import numpy as np
    from PIL import Image

    # Stub out build_exif_from_head so we don't need a real CR3 head.
    # The worker imports it lazily inside the function body, so we patch
    # before invoking.
    import birdeye.io.exif_from_head as efh
    def _fake_build(head_bytes):
        return {
            "Make": "Canon",
            "Model": "Canon EOS R5",
            "FNumber": 4.0,
            "ExposureTime": "0.0025",
            "ISO": 800,
            "LensModel": "RF 100-500mm",
        }
    efh.build_exif_from_head = _fake_build

    # Synthesize a 1024x1024 JPEG (above the worker's 512px floor).
    arr = (np.random.RandomState(0).randint(0, 256, (1024, 1024, 3))
           .astype(np.uint8))
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    preview = buf.getvalue()

    head = b"FAKE-HEAD-BYTES" * 16
    head_n = len(head)
    preview_n = len(preview)

    raw_shm = shared_memory.SharedMemory(create=True, size=head_n + preview_n)
    rgb_shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
    raw_shm.buf[:head_n] = head
    raw_shm.buf[head_n:head_n + preview_n] = preview

    from birdeye.pipeline.worker_preview import worker_preview_decode_from_shm

    # Snapshot sys.modules BEFORE the call so we can distinguish modules
    # the worker pulls in from modules already imported via test bootstrap.
    pre = set(sys.modules)

    # Write a small file to stat() against. The worker only needs
    # st_mtime / st_size from it.
    import tempfile, os
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".cr3")
    tf.write(b"placeholder")
    tf.close()

    rec = worker_preview_decode_from_shm(
        tf.name,
        raw_shm.name, head_n, preview_n, rgb_shm.name,
    )
    os.unlink(tf.name)
    post = set(sys.modules)

    raw_shm.close(); raw_shm.unlink()
    rgb_shm.close(); rgb_shm.unlink()

    forbidden = ("ultralytics", "torch", "rawpy")
    result = {
        "success": ("mode_b_fallback" not in rec or not rec["mode_b_fallback"]),
        "fallback_error": rec.get("error"),
        "score_substrate": rec.get("score_substrate"),
        "newly_imported": sorted(post - pre),
        "forbidden_present": {
            k: any(m == k or m.startswith(k + ".") for m in sys.modules)
            for k in forbidden
        },
    }
    print("RESULT:" + json.dumps(result))
    """
)


def test_worker_preview_does_not_import_heavy_modules(tmp_path: Path) -> None:
    # Run in a clean subprocess so prior test imports don't pollute the
    # forbidden-module check.
    src_root = Path(__file__).resolve().parents[2] / "src"
    env = {
        "PYTHONPATH": str(src_root),
        "PATH": __import__("os").environ.get("PATH", ""),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, (
        f"probe subprocess failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT:")),
        None,
    )
    assert line is not None, f"no RESULT line in stdout: {proc.stdout!r}"
    import json

    res = json.loads(line.removeprefix("RESULT:"))
    assert res["success"], (
        f"worker returned fall-through: {res['fallback_error']!r}"
    )
    assert res["score_substrate"] == "preview", res
    # The headline assertion: none of the three heavy modules is
    # present in sys.modules after the worker call.
    for mod in ("ultralytics", "torch", "rawpy"):
        assert not res["forbidden_present"][mod], (
            f"forbidden module {mod!r} was imported by the Mode B worker; "
            f"newly imported during the call: {res['newly_imported']}"
        )
