"""Spec § 7.16 / § 8 — ``--profile-stages`` emits Mode B timing rows.

When ``cfg.profile_stages`` is on AND ``cfg.mode == "fast"``, the
per-cursor stamp dict carries ``t_head_read_done`` /
``t_locate_done`` / ``t_preview_read_done`` /
``t_mode_b_jpeg_decode_done``, which ``profile._derive_durations``
turns into the ``head_read``, ``preview_read``, and ``jpeg_decode``
duration columns in ``profile.csv``.

Asserts:
  - ``profile.csv`` exists after the run.
  - It has ``head_read_ms``, ``preview_read_ms``, ``jpeg_decode_ms``
    columns.
  - At least one row carries a finite (non-empty) value in each of
    those three columns.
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
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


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


def test_profile_stages_emits_mode_b_columns(
    tmp_path: Path, clean_env  # noqa: ARG001
) -> None:
    from birdeye.config import load
    from birdeye.pipeline.batch import run_batch

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    # Two files is enough to populate the profile.csv header + rows; the
    # third file would only repeat the same timing buckets.
    for src in sorted(_EXAMPLES_DIR.glob("*.CR3"))[:2]:
        (in_dir / src.name).write_bytes(src.read_bytes())

    out_dir = tmp_path / "out"
    cfg, _ = load(
        cli_overrides={
            "mode": "fast",
            "profile_stages": True,
            "out_dir": out_dir,
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    rc = run_batch(in_dir, cfg)
    assert rc == 0

    profile_csv = out_dir / "profile.csv"
    assert profile_csv.exists(), "profile.csv must be written when --profile-stages is on"

    with open(profile_csv, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        cols = reader.fieldnames or []

    # All three Mode B duration columns must be in the header.
    for col in ("head_read_ms", "preview_read_ms", "jpeg_decode_ms"):
        assert col in cols, (
            f"missing column {col!r} in profile.csv header; got {cols!r}"
        )
    assert rows, "profile.csv should have at least one data row"

    # At least one row has a finite value in each Mode B column.
    def _finite_count(col: str) -> int:
        n = 0
        for r in rows:
            v = r.get(col, "")
            if v == "":
                continue
            try:
                float(v)
            except ValueError:
                continue
            n += 1
        return n

    assert _finite_count("head_read_ms") >= 1, rows
    assert _finite_count("preview_read_ms") >= 1, rows
    assert _finite_count("jpeg_decode_ms") >= 1, rows
