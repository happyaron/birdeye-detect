"""Spec § 6.3 — triage-skipped row schema.

When the triage YOLO returns no detections, the file row must land with
``verdict="no_detection"``, blank ``focus_score``, ``triage_skipped=true``,
and EXIF-derived audit fields populated (aperture, shutter, iso).
"""

from __future__ import annotations

import csv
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


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example CR3 / rawpy / pyexiftool / PIL not available",
    ),
]


def test_triage_skipped_row_has_correct_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    target = tmp_path / src.name
    target.write_bytes(src.read_bytes())

    # Force triage to skip: 0.0 max conf < triage_conf.
    monkeypatch.setattr(
        batch_mod, "_run_triage_yolo", lambda detector, rgb, cfg: 0.0,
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
    assert rc == 0

    csv_path = tmp_path / ".birdeye" / "results.csv"
    assert csv_path.exists()
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1

    row = rows[0]
    assert row["verdict"] == "no_detection"
    assert row["focus_score"] == ""  # blank
    assert row["triage_skipped"].lower() == "true"
    # EXIF-derived audit fields populated (the worker still ran EXIF).
    assert row["aperture"], f"aperture must be populated; got {row['aperture']!r}"
    assert row["shutter"], f"shutter must be populated; got {row['shutter']!r}"
    assert row["iso"], f"iso must be populated; got {row['iso']!r}"
    # Eye/detection fields should be blank.
    assert row["eye_x"] == ""
    assert row["eye_y"] == ""
    assert row["detection_bbox"] == ""
