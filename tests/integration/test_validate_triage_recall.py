"""Spec § 6.12 — ship gate: triage recall on ``examples/raw/``.

Runs :func:`birdeye.validate_triage.validate` against the 9 example
RAWs. The acceptance criterion (and the user's explicit "no
degradation" requirement) is **recall == 100%** — every file the
full-path YOLO marks as bird-present must also be marked bird-present
by the triage path.

This test is the heaviest in the suite (it runs the full batch twice).
Skipped automatically when ultralytics / rawpy / pyexiftool are
unavailable or the example RAWs aren't on disk.
"""

from __future__ import annotations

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
        reason="ship-gate disabled via BIRDEYE_SKIP_SHIPGATE=1 (expensive)",
    ),
]


def test_validate_triage_recall_is_100_percent() -> None:
    from birdeye.validate_triage import validate

    report = validate(_EXAMPLES_DIR)
    # If the full-path pass had no bird-present verdicts (e.g. running
    # without the YOLO model in a degraded environment), the recall
    # numerator is undefined; the validate_triage module returns 1.0
    # in that case. Surface that explicitly so a misconfigured run
    # doesn't pass silently.
    assert report.files > 0, "no files processed"
    if report.full_birds == 0:
        pytest.skip(
            "full-path pass yielded zero bird-present verdicts; "
            "cannot evaluate recall in this environment"
        )
    assert report.recall == 1.0, (
        f"triage recall = {report.recall * 100:.1f}% < 100% — "
        f"disagreements: {report.disagreements}"
    )
