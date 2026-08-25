"""Spec § 6.9 — ``--profile-stages`` emits triage columns.

When ``cfg.triage`` and ``cfg.profile_stages`` are both on, the per-image
profile CSV must contain the new triage columns. At least one row must
have finite (non-NaN, non-blank) values in them.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"
_NAMES = ["4L3A0006.CR3", "4L3A0250.CR3", "4L3A6854.CR3"]


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    if not _EXAMPLES_DIR.is_dir():
        return False
    return all((_EXAMPLES_DIR / n).exists() for n in _NAMES)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example CR3s / rawpy / pyexiftool / PIL not available",
    ),
]


def test_profile_csv_has_triage_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    for n in _NAMES:
        (tmp_path / n).write_bytes((_EXAMPLES_DIR / n).read_bytes())

    # Force all files to be triage-skipped so all triage stamps fire.
    monkeypatch.setattr(
        batch_mod, "_run_triage_yolo", lambda detector, rgb, cfg: 0.0,
    )

    cfg, _ = load(
        cli_overrides={
            "workers": 2,
            "triage": True,
            "triage_conf": 0.10,
            "profile_stages": True,
            "output_formats": ("csv",),
            "force": True,
            "strategy": "af-first",
        },
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0

    profile_csv = tmp_path / ".birdeye" / "profile.csv"
    assert profile_csv.exists(), "profile.csv was not written"

    with open(profile_csv) as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        header = reader.fieldnames

    # Header presence (ms-suffixed columns per profile.py).
    for col in (
        "triage_extract_ms",
        "triage_decode_ms",
        "triage_yolo_ms",
        "triage_total_ms",
        "triage_skipped",
        "triage_max_conf",
    ):
        assert col in header, f"missing column {col!r}; got {header}"

    # At least one row should have a finite triage_total_ms value.
    finite_total = [
        r for r in rows
        if r["triage_total_ms"] not in ("", None)
    ]
    assert finite_total, (
        f"no row had a non-NaN triage_total_ms; rows = {rows[:1]}"
    )
    # And triage_skipped flag should be 'true' on at least one of those rows.
    assert any(r["triage_skipped"].lower() == "true" for r in finite_total)
