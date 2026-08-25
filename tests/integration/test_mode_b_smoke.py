"""Spec § 7.5 — Mode B end-to-end smoke on ``examples/raw/``.

Runs ``birdeye batch --mode fast`` and asserts:
  - 9 rows in CSV.
  - Every row has ``score_substrate="preview"``.
  - Every row has non-null aperture/shutter/iso (EXIF sourced from head).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
        import ultralytics  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and len(list(_EXAMPLES_DIR.glob("*.CR3"))) >= 1


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example RAWs / rawpy / pyexiftool / ultralytics / PIL not available",
    ),
    pytest.mark.skipif(
        os.environ.get("BIRDEYE_SKIP_SHIPGATE") == "1",
        reason="ship-gate disabled via BIRDEYE_SKIP_SHIPGATE=1",
    ),
]


def test_mode_b_end_to_end(tmp_path: Path) -> None:
    from birdeye.config import load
    from birdeye.pipeline.batch import run_batch

    cfg, _ = load(
        cli_overrides={
            "mode": "fast",
            "out_dir": tmp_path,
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    rc = run_batch(_EXAMPLES_DIR, cfg)
    assert rc == 0

    csv_path = tmp_path / "results.csv"
    assert csv_path.exists()
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9

    for row in rows:
        assert row["score_substrate"] == "preview", row["file"]
        assert row["aperture"], f"missing aperture for {row['file']}"
        assert row["shutter"], f"missing shutter for {row['file']}"
        assert row["iso"], f"missing iso for {row['file']}"
        assert row["triage_skipped"] == "false", row["file"]


def test_default_mode_emits_libraw_substrate(tmp_path: Path) -> None:
    """Spec § 3 / criterion 1: default mode (no --mode) emits
    ``score_substrate="libraw"`` on every row."""
    from birdeye.config import load
    from birdeye.pipeline.batch import run_batch

    cfg, _ = load(
        cli_overrides={
            "out_dir": tmp_path,
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    assert cfg.mode == "full"
    rc = run_batch(_EXAMPLES_DIR, cfg)
    assert rc == 0
    csv_path = tmp_path / "results.csv"
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9
    for row in rows:
        assert row["score_substrate"] == "libraw", row["file"]
