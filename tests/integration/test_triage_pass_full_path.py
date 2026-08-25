"""Spec § 6.4 — triage-pass full-path identity.

When triage YOLO returns a forced high confidence for every file, every
file gets re-dispatched to the full demosaic + sharpness pipeline. The
resulting ``focus_score`` must equal the baseline captured in
``tests/unit/test_focus_score_baseline.py`` (within 1e-6).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"

_BASELINE: dict[str, float] = {
    "4L3A0006.CR3": 0.5094421507954547,
    "4L3A0250.CR3": 0.5557986524392349,
    "4L3A6854.CR3": 0.5342256816857295,
    "4L3A7090.CR3": 0.5952218097931903,
    "4L3A8766.CR3": 0.5258939933465412,
    "4L3A9134.CR3": 0.5390229061833491,
    "4L3A9501.CR3": 0.5700153859417763,
    "4L3A9700.CR3": 0.5388601864946074,
    "4L3A9900.CR3": 0.5344329336621185,
}


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
        import ultralytics  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and all(
        (_EXAMPLES_DIR / n).exists() for n in _BASELINE
    )


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example RAWs / rawpy / pyexiftool / ultralytics / PIL not available",
    ),
]


def test_triage_pass_focus_score_matches_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    # Stage all 9 examples into tmp_path (so the .birdeye out_dir is isolated).
    for name in _BASELINE:
        (tmp_path / name).write_bytes((_EXAMPLES_DIR / name).read_bytes())

    # Force every file to pass triage → full-path decode runs.
    monkeypatch.setattr(
        batch_mod, "_run_triage_yolo", lambda detector, rgb, cfg: 0.9,
    )

    cfg, _ = load(
        cli_overrides={
            "workers": 2,
            "triage": True,
            "triage_conf": 0.10,
            "output_formats": ("csv",),
            "force": True,
            # Default strategy ("af-first") + default model + default imgsz
            # is what produced the _BASELINE dict.
        },
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0

    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))

    rows_by_name = {Path(r["file"]).name: r for r in rows}
    missing = set(_BASELINE) - set(rows_by_name)
    assert not missing, f"missing rows for {sorted(missing)}"

    failed: list[str] = []
    for name, baseline in sorted(_BASELINE.items()):
        row = rows_by_name[name]
        # No triage-skipped rows when forced to pass.
        assert row["triage_skipped"].lower() == "false", (
            f"{name}: should not have been triage-skipped"
        )
        if not row["focus_score"]:
            failed.append(f"{name}: focus_score is blank")
            continue
        score = float(row["focus_score"])
        delta = abs(score - baseline)
        if delta >= 1e-6:
            failed.append(
                f"{name}: focus_score drifted by {delta:.3e} "
                f"(now={score:.12f}, baseline={baseline:.12f})"
            )

    assert not failed, "\n".join(failed)
