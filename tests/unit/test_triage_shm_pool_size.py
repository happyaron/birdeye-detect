"""Spec § 6.14 — raw_shm_pool sizing under triage.

Verify that ``_run_pooled_seq_io`` allocates the documented number of
slots:

- ``cfg.triage=False, workers=W`` → ``W + 2`` raw slots.
- ``cfg.triage=True, workers=W, triage_in_flight_cap=K`` → ``W + 2 + K``.

We monkey-patch :class:`birdeye.pipeline.shm_pool.ShmPool` so it records
``n_regions`` per construction without actually allocating the SHM
regions (which would be ~6 GB for the large case). The patched class
behaves like a no-op pool — the test bails the seq-io runner out as soon
as the pools are constructed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load


class _SizedFakePool:
    """In-process stand-in for :class:`ShmPool` that records sizing only.

    No real shared memory is allocated. The only operations the runner
    performs before we abort are ``acquire`` (only on actual reader items
    — which never arrive because we feed it an empty file list).
    """

    instances: list[_SizedFakePool] = []

    def __init__(self, n_regions: int, size_bytes: int) -> None:
        self.n_regions = n_regions
        self.size_bytes = size_bytes
        type(self).instances.append(self)

    def acquire(self, timeout: float | None = None) -> str:  # noqa: ARG002
        return "fake-shm"

    def release(self, name: str) -> None:  # noqa: ARG002
        return None

    def buffer(self, name: str) -> memoryview:  # noqa: ARG002
        raise RuntimeError("not reachable in this test")

    def close(self) -> None:
        return None


def _setup_pool_capture(monkeypatch: pytest.MonkeyPatch) -> list[_SizedFakePool]:
    _SizedFakePool.instances = []
    monkeypatch.setattr(batch_mod, "ShmPool", _SizedFakePool)
    return _SizedFakePool.instances


def _run_with_empty_todo(monkeypatch: pytest.MonkeyPatch, cfg) -> None:
    """Drive ``_run_pooled_seq_io`` against an empty file list.

    With ``todo=[]`` the runner constructs both pools, starts a reader
    that immediately emits ``READER_SENTINEL`` (it has nothing to read),
    and returns. That's enough to capture the construction n_regions.
    """
    # Suppress the actual reader thread side-effects on POSIX shm by
    # feeding it an empty list — it'll put a sentinel and exit. The
    # reader uses raw_shm_pool.acquire which our fake pool services
    # with a constant string; it won't write into a real region.
    out_dir = Path("/tmp/birdeye-pool-size-test")
    out_dir.mkdir(exist_ok=True)
    rc = batch_mod._run_pooled_seq_io(
        todo=[],
        cfg=cfg,
        csv_path=out_dir / "results.csv",
        db_path=out_dir / "birdeye.db",
        out_dir=out_dir,
        want_csv=False,
        want_html=False,
        want_json=False,
        want_sqlite=False,
        run_id="t",
        run_ts="2026-06-01T00:00:00Z",
        counters=__import__("collections").Counter(),
        thumb_used=set(),
        thumb_lookup={},
        stop_requested={"flag": False},
        detector=None,
    )
    assert rc == 0


def _find_pool_for_max_bytes(
    pools: list[_SizedFakePool], size_bytes: int
) -> _SizedFakePool:
    matches = [p for p in pools if p.size_bytes == size_bytes]
    assert matches, f"no pool with size_bytes={size_bytes}; got {[p.size_bytes for p in pools]}"
    return matches[0]


def test_raw_pool_size_no_triage(monkeypatch: pytest.MonkeyPatch, clean_env) -> None:  # noqa: ARG001
    pools = _setup_pool_capture(monkeypatch)
    cfg, _ = load(
        cli_overrides={"workers": 4, "triage": False, "output_formats": ("csv",)},
        env={},
    )
    _run_with_empty_todo(monkeypatch, cfg)

    raw_pool = _find_pool_for_max_bytes(pools, batch_mod._MAX_RAW_BYTES)
    assert raw_pool.n_regions == 4 + 2


def test_raw_pool_size_with_triage(monkeypatch: pytest.MonkeyPatch, clean_env) -> None:  # noqa: ARG001
    pools = _setup_pool_capture(monkeypatch)
    cfg, _ = load(
        cli_overrides={
            "workers": 4,
            "triage": True,
            "triage_in_flight_cap": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    _run_with_empty_todo(monkeypatch, cfg)

    raw_pool = _find_pool_for_max_bytes(pools, batch_mod._MAX_RAW_BYTES)
    assert raw_pool.n_regions == 4 + 2 + 2


def test_raw_pool_size_with_triage_larger_cap(
    monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    pools = _setup_pool_capture(monkeypatch)
    cfg, _ = load(
        cli_overrides={
            "workers": 4,
            "triage": True,
            "triage_in_flight_cap": 5,
            "output_formats": ("csv",),
        },
        env={},
    )
    _run_with_empty_todo(monkeypatch, cfg)

    raw_pool = _find_pool_for_max_bytes(pools, batch_mod._MAX_RAW_BYTES)
    assert raw_pool.n_regions == 4 + 2 + 5
