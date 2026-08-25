"""Spec § 6.10 — end-of-run triage counter line on stderr.

When ``cfg.triage`` is on, the batch run prints a one-line ``"triage: "``
summary to stderr with the four sub-counts (skipped, passed,
extract-failed, near-miss).
"""

from __future__ import annotations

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


def test_triage_summary_line_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, clean_env  # noqa: ARG001
) -> None:
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    (tmp_path / src.name).write_bytes(src.read_bytes())

    # Skip everything so a deterministic "1 skipped" appears.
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

    captured = capsys.readouterr()
    assert "triage: " in captured.err, (
        f"expected 'triage: ' summary line in stderr; got: {captured.err!r}"
    )
    # The four sub-counts appear in the same line.
    line = next(
        ln for ln in captured.err.splitlines() if ln.startswith("triage: ")
    )
    for token in ("skipped", "passed", "extract-failed", "near-miss"):
        assert token in line, f"missing token {token!r} in summary: {line!r}"


def test_no_triage_summary_when_disabled(
    tmp_path: Path, capsys, clean_env  # noqa: ARG001
) -> None:
    """With ``--no-triage`` the summary line must NOT appear."""
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    (tmp_path / src.name).write_bytes(src.read_bytes())

    cfg, _ = load(
        cli_overrides={
            "workers": 2,
            "triage": False,
            "output_formats": ("csv",),
            "force": True,
            "strategy": "af-first",
        },
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0

    captured = capsys.readouterr()
    assert "triage: " not in captured.err, (
        f"triage summary leaked into --no-triage run: {captured.err!r}"
    )
