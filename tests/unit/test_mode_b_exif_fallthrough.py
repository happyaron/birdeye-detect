"""Spec § 7.8 — Mode B fall-through when EXIF-from-head parsing fails.

When ``build_exif_from_head`` raises ``ExifFromHeadError`` (e.g. CMT2
absent, required tag missing), the batch must:

  - still produce a row for that file (no silent skip — constraint 3);
  - tag the row ``score_substrate="libraw"`` (re-dispatched via the
    full-mode libraw path);
  - increment ``counters["mode_b_exif_failed"]`` (visible in the
    ``mode_b: ...`` stderr summary line as ``"N exif-failed"``);
  - produce a ``focus_score`` numerically equal to a full-mode baseline
    on the same input (the fall-back is the unchanged full path).

This complements ``test_mode_b_locator_fallthrough.py`` (locator returns
None) and ``test_mode_b_decode_fallthrough.py`` (PIL decode raises);
this test exercises the third distinct bucket: EXIF parse failure on
otherwise-good preview bytes.

Patch strategy: the Mode B worker runs in a spawn-mode subprocess, so
in-process monkeypatches of ``parse_canon_exif_ifd`` don't reach it.
Instead we corrupt the bytes the worker sees: monkey-patch the
reader-thread helper ``_read_preview_into_shm`` to wrap the real impl
and, after it returns with a valid preview, zero out the head region of
the SHM slot. The worker then receives valid JPEG preview bytes (so PIL
decode succeeds) but a zeroed head region — ``parse_make_model`` sees no
TIFF/ftyp signature and ``build_exif_from_head`` raises
``ExifFromHeadError``. The worker emits ``error_kind="exif"`` and
``batch.py::_drain_one_decode`` buckets it into ``mode_b_exif_failed``.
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


def _baseline_focus_score(tmp_path: Path, target: Path) -> tuple[float, str]:
    """Run full-mode batch on a single-file directory; return (score, verdict)."""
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
    rows = _read_csv(out_dir / "results.csv")
    assert len(rows) == 1
    return float(rows[0]["focus_score"] or "nan"), rows[0]["verdict"]


def test_mode_b_exif_parse_failure_falls_through_to_libraw(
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

    # Wrap the reader-thread's _read_preview_into_shm so the SHM slot's
    # head region is zeroed after the legitimate read. The preview JPEG
    # bytes stay intact (PIL decode still succeeds in the worker), but
    # the worker's build_exif_from_head sees all-zero head bytes, fails
    # to parse Make/Model, and raises ExifFromHeadError — landing in the
    # mode_b_exif_failed bucket.
    import birdeye.pipeline.reader as reader_mod

    _real = reader_mod._read_preview_into_shm

    def _wrapped(path, shm_buf, max_head_bytes, max_preview_bytes):  # noqa: ANN001
        head_n, preview_n, err, sub, loc = _real(
            path, shm_buf, max_head_bytes, max_preview_bytes
        )
        if err is None and head_n > 0:
            # Zero the head region; leave the preview bytes alone.
            shm_buf[:head_n] = bytes(head_n)
        return head_n, preview_n, err, sub, loc

    monkeypatch.setattr(reader_mod, "_read_preview_into_shm", _wrapped)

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

    # (a) file lands in output
    rows = _read_csv(out_dir / "results.csv")
    assert len(rows) == 1, "exif-failed file must still produce a row"
    row = rows[0]

    # (b) row scored by the libraw fall-back path
    assert row["score_substrate"] == "libraw", row

    # (c) mode_b_exif_failed counter incremented (visible in stderr summary)
    captured = capsys.readouterr()
    summary = next(
        (ln for ln in captured.err.splitlines() if ln.startswith("mode_b: ")),
        None,
    )
    assert summary is not None, f"missing mode_b summary line: {captured.err!r}"
    assert "0 completed" in summary, summary
    assert "1 exif-failed" in summary, summary

    # (d) focus_score matches the full-mode baseline within 1e-6
    fast_score = float(row["focus_score"] or "nan")
    assert fast_score == fast_score, "fall-back row must carry a focus_score"
    assert abs(fast_score - baseline_score) < 1e-6, (
        f"fall-back focus_score {fast_score} differs from baseline "
        f"{baseline_score} by more than 1e-6"
    )
    assert row["verdict"] == baseline_verdict
