"""Spec § 7.8 — Mode B fall-through when JPEG decode fails.

Drive the locator to return a valid PreviewLocation but corrupt the
SOI sniff so the worker's decode path bails out. Verify:

  - the file still lands in CSV (no silent skip);
  - the row's ``score_substrate == "libraw"``;
  - ``counters["mode_b_decode_failed"]`` is incremented (visible in the
    stderr summary line);
  - the fall-back ``focus_score`` matches a full-mode baseline within
    1e-6 (the fall-back ran the unchanged full path).

Strategy: monkey-patch ``locate_preview_jpeg_from_bytes`` to point at a
small known-good range that doesn't start with JPEG SOI. The worker
checks for SOI before calling PIL and returns
``mode_b_fallback=True`` with ``error_kind="decode"`` (see
``worker_preview.py::worker_preview_decode_from_shm`` lines 122-130).
That gets bucketed into ``mode_b_decode_failed`` by
``batch.py::_drain_one_decode``.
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


def _baseline_focus_score(tmp_path: Path, target: Path) -> tuple[float, str]:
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
    assert run_batch(in_dir, cfg) == 0
    with open(out_dir / "results.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    return float(rows[0]["focus_score"] or "nan"), rows[0]["verdict"]


def test_mode_b_decode_failure_falls_through_to_libraw(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
    clean_env,  # noqa: ARG001
) -> None:
    target = sorted(_EXAMPLES_DIR.glob("*.CR3"))[0]
    baseline_score, baseline_verdict = _baseline_focus_score(tmp_path, target)

    in_dir = tmp_path / "in_fast"
    in_dir.mkdir()
    (in_dir / target.name).write_bytes(target.read_bytes())

    # Force the locator to point at bytes that are valid (inside the
    # file) but don't start with the JPEG SOI marker — the worker's
    # explicit SOI sniff (worker_preview.py:122) will route the file to
    # the decode fall-through bucket.
    import birdeye.io.preview_locator as locator_mod
    from birdeye.io.preview_locator import PreviewLocation

    def _bogus_loc(head_bytes, file_size):  # noqa: ANN001
        # Point at offset=0 length=1024 — that's the ftyp/moov box header,
        # which does NOT start with ff d8 ff. The reader will pread these
        # 1024 bytes, the worker will SOI-sniff them, fail, and bail.
        return PreviewLocation(offset=0, size=1024, container="cr3")

    monkeypatch.setattr(
        locator_mod, "locate_preview_jpeg_from_bytes", _bogus_loc
    )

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
    assert run_batch(in_dir, cfg) == 0

    with open(out_dir / "results.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1, "decode-failed file must still produce a row"
    row = rows[0]
    assert row["score_substrate"] == "libraw", row

    captured = capsys.readouterr()
    summary = next(
        (ln for ln in captured.err.splitlines() if ln.startswith("mode_b: ")),
        None,
    )
    assert summary is not None, f"missing mode_b summary line: {captured.err!r}"
    assert "0 completed" in summary, summary
    # The "decode-failed" bucket counts at least the one corrupted file.
    # Exact substring carries the count.
    assert "1 decode-failed" in summary, summary

    # Parity with full-mode baseline — the file was scored by the
    # libraw fall-back, which is the same code path full mode runs.
    fast_score = float(row["focus_score"] or "nan")
    assert fast_score == fast_score
    assert abs(fast_score - baseline_score) < 1e-6, (
        f"fall-back focus_score {fast_score} differs from baseline {baseline_score}"
    )
    assert row["verdict"] == baseline_verdict
