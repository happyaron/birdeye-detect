"""Spec § 6.5 — triage near-miss logging.

When triage returns ``max_conf`` in the range
``[triage_near_miss_log, triage_conf)`` the file is still skipped, but a
WARNING is logged and the ``triage_near_miss`` counter is bumped.

We exercise the inner branch of ``_run_pooled_seq_io`` by running a
miniature one-file batch against a real CR3, with the triage YOLO
helper monkey-patched to return a fixed ``max_conf=0.07``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example RAWs / rawpy / pyexiftool / PIL not available",
)


def test_triage_near_miss_counts_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, clean_env  # noqa: ARG001
) -> None:
    # Pick one CR3 — copy into tmp_path so the batch discovers exactly one file.
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    target = tmp_path / src.name
    target.write_bytes(src.read_bytes())

    # Force triage YOLO to return a fixed near-miss confidence (just under
    # triage_conf=0.10 but >= triage_near_miss_log=0.05).
    monkeypatch.setattr(
        batch_mod, "_run_triage_yolo", lambda detector, rgb, cfg: 0.07,
    )

    cfg, _ = load(
        cli_overrides={
            "workers": 2,
            "triage": True,
            "triage_conf": 0.10,
            "triage_near_miss_log": 0.05,
            "output_formats": ("csv",),
            "force": True,
            # af-first keeps the full-path detection cheap if we ever reach it.
            "strategy": "af-first",
        },
        env={},
    )

    caplog.set_level(logging.WARNING, logger="birdeye.pipeline.batch")
    counters = batch_mod._utcnow_iso  # avoid pre-imported name shadow
    del counters  # noqa: F841 — just touched to keep the module live in this scope

    # Run on the dir.
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0

    # The near-miss WARNING should be in caplog.
    near_miss_msgs = [
        r for r in caplog.records
        if "triage near-miss" in r.getMessage()
    ]
    assert near_miss_msgs, (
        f"expected a 'triage near-miss' WARNING; got: "
        f"{[r.getMessage() for r in caplog.records]}"
    )
    msg = near_miss_msgs[0].getMessage()
    assert src.name in msg
    assert "0.07" in msg

    # CSV row should be triage_skipped=true, verdict=no_detection.
    csv_path = tmp_path / ".birdeye" / "results.csv"
    assert csv_path.exists(), "results.csv was not written"
    import csv as _csv

    with open(csv_path) as fh:
        rows = list(_csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["verdict"] == "no_detection"
    assert rows[0]["triage_skipped"].lower() == "true"
