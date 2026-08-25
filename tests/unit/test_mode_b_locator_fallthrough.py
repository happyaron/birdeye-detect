"""Spec § 7.6 — Mode B fall-through when the preview locator returns None.

When ``locate_preview_jpeg_from_bytes`` returns ``None`` for a file, the
batch must:

  - still produce a row for that file (no silent skip — constraint 3);
  - tag the row ``score_substrate="libraw"`` (the row was scored by the
    full-mode libraw path, not the Mode B preview path);
  - increment ``counters["mode_b_locator_failed"]``;
  - produce a ``focus_score`` numerically equal to the full-mode baseline
    for the same file (the fall-through ran the unchanged full path).

We drive the batch over a single CR3 fixture twice: once in full mode
to capture the baseline focus_score, once in fast mode with the locator
monkey-patched to return None so every file falls through.
"""

from __future__ import annotations

import csv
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
]


def _read_csv(p: Path) -> list[dict[str, str]]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _baseline_focus_score(
    tmp_path: Path, target: Path
) -> tuple[float, str]:
    """Run full-mode batch on a single-file directory; return focus_score."""
    from birdeye.config import load
    from birdeye.pipeline.batch import run_batch

    in_dir = tmp_path / "in_full"
    in_dir.mkdir()
    (in_dir / target.name).write_bytes(target.read_bytes())

    out_dir = tmp_path / "out_full"
    cfg, _ = load(
        cli_overrides={
            "mode": "full",
            "out_dir": out_dir,
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    rc = run_batch(in_dir, cfg)
    assert rc == 0
    rows = _read_csv(out_dir / "results.csv")
    assert len(rows) == 1
    row = rows[0]
    return float(row["focus_score"] or "nan"), row["verdict"]


def test_mode_b_locator_none_falls_through_to_libraw(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
    clean_env,  # noqa: ARG001
) -> None:
    target = sorted(_EXAMPLES_DIR.glob("*.CR3"))[0]

    # Baseline: capture full-mode focus_score for parity check.
    baseline_score, baseline_verdict = _baseline_focus_score(tmp_path, target)

    # Now: stage a one-file run in --mode fast with the locator forced
    # to return None for every input.
    in_dir = tmp_path / "in_fast"
    in_dir.mkdir()
    (in_dir / target.name).write_bytes(target.read_bytes())

    # Patch the source-of-truth. The Mode B reader imports the symbol
    # inline (reader.py:145) so patching the module attribute is enough.
    import birdeye.io.preview_locator as locator_mod

    def _always_none(head_bytes, file_size):  # noqa: ANN001
        return None

    monkeypatch.setattr(
        locator_mod, "locate_preview_jpeg_from_bytes", _always_none
    )

    # Intercept counters by snapshotting batch.run_batch's internals.
    # The cleanest hook: patch the summary print site, capture stderr.
    from birdeye.config import load
    from birdeye.pipeline.batch import run_batch

    out_dir = tmp_path / "out_fast"
    cfg, _ = load(
        cli_overrides={
            "mode": "fast",
            "out_dir": out_dir,
            "force": True,
            "workers": 2,
            "output_formats": ("csv",),
        },
        env={},
    )
    rc = run_batch(in_dir, cfg)
    assert rc == 0

    rows = _read_csv(out_dir / "results.csv")
    assert len(rows) == 1, "file must land in output even on locator fall-through"
    row = rows[0]

    # Acceptance: the row was scored by the libraw fall-back path.
    assert row["score_substrate"] == "libraw", row

    # The Mode B summary line on stderr records the locator-failed count.
    captured = capsys.readouterr()
    summary_lines = [
        ln for ln in captured.err.splitlines() if ln.startswith("mode_b: ")
    ]
    assert summary_lines, f"expected 'mode_b: ' summary in stderr; got {captured.err!r}"
    line = summary_lines[0]
    assert "1 locator-failed" in line, line
    assert "0 completed" in line, line

    # Parity with the full-mode baseline (the fall-back ran the same code
    # path as a full-mode run on the same file).
    fast_score = float(row["focus_score"] or "nan")
    assert fast_score == fast_score, "fall-back row must carry a focus_score"
    assert abs(fast_score - baseline_score) < 1e-6, (
        f"fall-back focus_score {fast_score} differs from full-mode baseline "
        f"{baseline_score} by more than 1e-6"
    )
    # Verdict should also match the baseline (same pixels, same thresholds).
    assert row["verdict"] == baseline_verdict
