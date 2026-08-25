"""Spec § 7.9 / § 7.16 — Mode B end-of-run counter summary on stderr.

When ``cfg.mode == "fast"``, the batch run prints a single
``"mode_b: ..."`` line on stderr summarising the six per-file outcome
counters (completed, locator-failed, too-large, read-failed,
decode-failed, exif-failed).

Asserts:
  - the line is present after a Mode B run on the example fixtures;
  - it carries the six known sub-counts;
  - the ``completed`` count matches the number of input files when no
    fall-throughs were triggered (the clean success path on
    examples/raw/);
  - the line does NOT appear in a full-mode run (the bookkeeping is
    gated on ``cfg.mode == "fast"``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load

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


def test_mode_b_summary_line_emitted(
    tmp_path: Path, capsys, clean_env  # noqa: ARG001
) -> None:
    # Stage 2 fixtures for a quick run (no need for all 9 — the line is
    # mode-gated, not file-count-gated).
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    cr3s = sorted(_EXAMPLES_DIR.glob("*.CR3"))[:2]
    for p in cr3s:
        (in_dir / p.name).write_bytes(p.read_bytes())

    cfg, _ = load(
        cli_overrides={
            "mode": "fast",
            "out_dir": tmp_path / "out",
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    rc = batch_mod.run_batch(in_dir, cfg)
    assert rc == 0

    captured = capsys.readouterr()
    summary_lines = [
        ln for ln in captured.err.splitlines() if ln.startswith("mode_b: ")
    ]
    assert summary_lines, (
        f"expected 'mode_b: ' summary on stderr; got: {captured.err!r}"
    )
    line = summary_lines[0]

    # Spec § 6.6: each sub-count is named.
    for token in (
        "completed",
        "locator-failed",
        "too-large",
        "read-failed",
        "decode-failed",
        "exif-failed",
    ):
        assert token in line, f"missing '{token}' in mode_b summary: {line!r}"

    # The clean-success path on examples/raw/ has all 2 files complete.
    assert f"{len(cr3s)} completed" in line, line
    # No fall-throughs in the clean case.
    assert "0 locator-failed" in line, line
    assert "0 decode-failed" in line, line
    assert "0 exif-failed" in line, line


def test_no_mode_b_summary_in_full_mode(
    tmp_path: Path, capsys, clean_env  # noqa: ARG001
) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    (in_dir / src.name).write_bytes(src.read_bytes())

    cfg, _ = load(
        cli_overrides={
            "mode": "full",
            "out_dir": tmp_path / "out",
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    rc = batch_mod.run_batch(in_dir, cfg)
    assert rc == 0
    captured = capsys.readouterr()
    assert "mode_b: " not in captured.err, (
        f"mode_b summary leaked into full-mode run: {captured.err!r}"
    )
