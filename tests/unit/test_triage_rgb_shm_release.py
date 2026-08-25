"""Regression test for the rgb_shm leak in the triage-first error path.

When the worker returns an ``{"error": ...}`` payload while
``triage_first=True``, the dispatch loop releases the raw_shm slot but
must ALSO release the rgb_shm slot that was acquired up front (spec
§ 4.5 Option L). Without the release, repeated worker errors would
starve the rgb_shm pool and eventually deadlock the run.

This test runs a small batch (3 files) with ``--triage --workers 2`` and
forces every worker call to return an error payload. It asserts that
after the run completes the rgb_shm pool's available count equals the
total region count — i.e. nothing leaked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import rawpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example CR3 / rawpy not available",
)


def _worker_returns_error(  # noqa: ARG001
    file_str: str,
    raw_shm_name: str,
    raw_size: int,
    rgb_shm_name: str | None,
    *,
    triage_first: bool = False,
) -> dict:
    """Top-level stub the ProcessPoolExecutor can pickle.

    Returns the same error-payload shape the real worker emits when
    ``raw_size > raw_shm.size`` or similar early failures.
    """
    return {
        "file": file_str,
        "mtime": 0,
        "size": 0,
        "error": "simulated worker error",
        "error_kind": "shm",
    }


def test_rgb_shm_released_on_triage_first_worker_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_env,  # noqa: ARG001
) -> None:
    """Force every worker call in triage-first mode to return an error
    payload and assert the rgb_shm pool's available queue returns to
    its initial size — i.e. no rgb_shm slot was leaked across the
    error files.
    """
    from birdeye.config import load

    # Stage three real CR3s so the seq-io reader has something to feed.
    cr3s = sorted(_EXAMPLES_DIR.glob("*.CR3"))[:3]
    if len(cr3s) < 2:
        pytest.skip("need >= 2 CR3 fixtures to exercise multi-file dispatch")
    for src in cr3s:
        (tmp_path / src.name).write_bytes(src.read_bytes())

    # Spy on the rgb_shm pool: capture the instance and its initial size
    # at construction, then snapshot the queue size after run_batch
    # completes.
    captured: dict = {}
    real_pool_cls = batch_mod.ShmPool

    class _SpyShmPool(real_pool_cls):  # type: ignore[misc]
        def __init__(self, n_regions: int, size_bytes: int) -> None:
            super().__init__(n_regions=n_regions, size_bytes=size_bytes)
            # Identify the rgb pool by its size_bytes (much larger than
            # the raw pool's slot size).
            if size_bytes >= batch_mod._MAX_RGB_BYTES:
                captured["rgb_pool"] = self
                captured["rgb_pool_size"] = n_regions

    monkeypatch.setattr(batch_mod, "ShmPool", _SpyShmPool)

    # Inject the error-returning worker. ProcessPoolExecutor will pickle
    # this by module-qualified name; it must be importable in the child.
    monkeypatch.setattr(
        batch_mod, "_worker_decode_from_shm", _worker_returns_error,
    )

    cfg, _ = load(
        cli_overrides={
            "workers": 2,
            "triage": True,
            "triage_conf": 0.10,
            "output_formats": ("csv",),
            "force": True,
            "strategy": "af-first",
        },
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    # All files errored out; the run completes (exit 0 with all files
    # in the "skipped" counter).
    assert rc == 0

    # The leak fix: rgb_shm pool's available queue must equal its
    # initial size — every slot acquired on a triage-first dispatch
    # was released when the error payload was processed.
    pool = captured.get("rgb_pool")
    assert pool is not None, "rgb pool was not constructed (test setup broken)"
    available = pool._available.qsize()
    assert available == captured["rgb_pool_size"], (
        f"rgb_shm leak in triage-first error path: "
        f"{captured['rgb_pool_size']} regions allocated, "
        f"{available} available after run"
    )
