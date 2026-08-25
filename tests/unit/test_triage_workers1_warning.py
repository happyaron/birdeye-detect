"""Triage + workers=1 should warn the user it is a no-op.

The inline path (``cfg.workers <= 1``) does NOT run the triage code at
all — triage relies on the seq-io pool's reader-owned raw_shm slot
lifetime. A user passing ``--workers 1 --triage`` (e.g. for debugging)
would otherwise silently get the non-triage path, thinking triage was
on. The warning is emitted at the top of ``_run_inline`` whenever
``cfg.triage`` is True.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load


def test_inline_triage_emits_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, clean_env,  # noqa: ARG001
) -> None:
    """Drive ``_run_inline`` with an empty todo list and ``cfg.triage=True``;
    assert a WARNING line about the inline path running without triage
    is emitted.
    """
    cfg, _ = load(
        cli_overrides={
            "workers": 1,
            "triage": True,
            "output_formats": ("csv",),
            "force": True,
            "strategy": "af-first",
        },
        env={},
    )
    out_dir = tmp_path / ".birdeye"
    out_dir.mkdir()

    caplog.set_level(logging.WARNING, logger="birdeye.pipeline.batch")

    rc = batch_mod._run_inline(
        todo=[],  # nothing to process — we only care about the warning.
        cfg=cfg,
        csv_path=out_dir / "results.csv",
        db_path=out_dir / "results.db",
        out_dir=out_dir,
        want_csv=True,
        want_html=False,
        want_json=False,
        want_sqlite=False,
        run_id="test-run",
        run_ts="2026-01-01T00:00:00",
        counters=Counter(),
        thumb_used=set(),
        thumb_lookup={},
        stop_requested={"flag": False},
        detector=None,
    )
    assert rc == 0

    warnings = [
        rec for rec in caplog.records
        if rec.levelno == logging.WARNING and "triage" in rec.getMessage().lower()
    ]
    assert warnings, (
        "expected a WARNING about --triage on the inline path; got: "
        f"{[r.getMessage() for r in caplog.records]}"
    )
    assert any(
        "workers" in r.getMessage().lower() and "triage" in r.getMessage().lower()
        for r in warnings
    ), f"warning should mention workers and triage; got: {[r.getMessage() for r in warnings]}"
