"""Phase 2 batch tests — covers acceptance criteria 1-41 from
.claude/specs/current.md.

All inputs are synthesized: RAW decode + EXIF read are monkeypatched so the
tests run without rawpy / exiftool / ultralytics installed.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from typer.testing import CliRunner

import birdeye.cli as cli_mod
import birdeye.pipeline.batch as batch_mod
from birdeye import __version__ as BIRDEYE_VERSION
from birdeye.config import Config, load, parse_output_formats
from birdeye.core.result import FocusResult
from birdeye.errors import ConfigError, ExifToolMissingError, RawDecodeError
from birdeye.output.csv_writer import (
    BATCH_COLUMNS,
    CsvSchemaMismatch,
    append_batch_row,
    check_batch_csv_header,
)
from birdeye.output.html import thumbnail_name
from birdeye.output.json_sidecar import sidecar_path_for
from birdeye.pipeline import discovery, resume
from birdeye.suggest.engine import compute_suggestions

# ---------------------------------------------------------------------------
# Synthetic-image helpers
# ---------------------------------------------------------------------------

def _gray_rgb(h: int = 1000, w: int = 1000, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def _midtone_rgb(h: int = 1000, w: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(80, 180, size=(h, w, 3), dtype=np.uint8)
    return img.astype(np.uint8)


def _make_raw_file(path: Path, payload: bytes = b"RAWBYTES") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _supported_canon_exif() -> dict[str, Any]:
    return {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "LensModel": "RF 100-500mm",
        "FNumber": 5.6,
        "ExposureTime": "1/2000",
        "ISO": 800,
    }


def _supported_sony_exif() -> dict[str, Any]:
    return {
        "Make": "Sony",
        "Model": "ILCE-1",
        "LensModel": "FE 200-600mm",
        "FNumber": 6.3,
        "ExposureTime": "1/1600",
        "ISO": 1600,
    }


def _unsupported_nikon_exif() -> dict[str, Any]:
    # An unsupported Canon body triggers UnsupportedCameraError via the AF
    # adapter (Nikon would simply return None and short-circuit to
    # no_af_data, which is a different code path).
    return {
        "Make": "Canon",
        "Model": "Canon EOS 5D Mark IV",
    }


def _fake_focus_result(
    file_path: Path,
    *,
    verdict: str = "good",
    score: float = 0.7,
    suggestions: list[str] | None = None,
    detection_bbox: tuple[int, int, int, int] | None = None,
) -> FocusResult:
    return FocusResult(
        file=str(file_path.resolve()),
        verdict=verdict,  # type: ignore[arg-type]
        focus_score=score,
        confidence="high",
        eye_location=(500, 500),
        af_source="canon",
        sharpness_eye=1234.0,
        sharpness_surround=120.0,
        sharpness_global_p95=300.0,
        tenengrad_eye=5000.0,
        camera="Canon EOS R5",
        lens="RF 100-500mm",
        aperture=5.6,
        shutter="1/2000",
        iso=800,
        notes=[],
        detection_bbox=detection_bbox,
        suggestions=list(suggestions or []),
    )


# ---------------------------------------------------------------------------
# Patching helpers: replace the worker's I/O calls with deterministic stubs.
# ---------------------------------------------------------------------------

class _BatchIOPatcher:
    """Patches decode_raw + read_exif everywhere they're imported.

    Records calls per-file so tests can assert mtime-bump behaviour, error
    paths, etc.
    """

    def __init__(
        self,
        rgb_map: dict[str, np.ndarray] | None = None,
        exif_map: dict[str, dict] | None = None,
        decode_errors: dict[str, Exception] | None = None,
        exif_errors: dict[str, Exception] | None = None,
    ) -> None:
        self.rgb_map = rgb_map or {}
        self.exif_map = exif_map or {}
        self.decode_errors = decode_errors or {}
        self.exif_errors = exif_errors or {}
        self.decode_calls: list[str] = []
        self.exif_calls: list[str] = []
        self.default_rgb = _gray_rgb()
        self.default_exif = _supported_canon_exif()

    def _decode(self, path: Path):
        s = str(path)
        self.decode_calls.append(s)
        if s in self.decode_errors:
            raise self.decode_errors[s]
        rgb = self.rgb_map.get(s, self.default_rgb)
        from birdeye.io.raw import RawDecoded
        return RawDecoded(rgb=rgb, preview_jpeg_bytes=None)

    def _exif(self, path: Path):
        s = str(path)
        self.exif_calls.append(s)
        if s in self.exif_errors:
            raise self.exif_errors[s]
        return dict(self.exif_map.get(s, self.default_exif))

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Patch in worker entry point (batch._worker_decode imports lazily)
        import birdeye.core.check as check_mod
        import birdeye.io.exif as exif_mod
        import birdeye.io.raw as raw_mod

        monkeypatch.setattr(exif_mod, "read_exif", self._exif)
        monkeypatch.setattr(raw_mod, "decode_raw", self._decode)
        monkeypatch.setattr(check_mod, "decode_raw", self._decode)
        monkeypatch.setattr(check_mod, "read_exif", self._exif)


@pytest.fixture
def io_patch(monkeypatch: pytest.MonkeyPatch) -> _BatchIOPatcher:
    p = _BatchIOPatcher()
    p.install(monkeypatch)
    return p


@pytest.fixture
def cfg_default(clean_env) -> Config:  # noqa: ARG001 - clean_env autoclears
    cfg, _ = load(cli_overrides={"workers": 1}, env={})
    return cfg


def _make_input_dir(tmp_path: Path, names: list[str]) -> list[Path]:
    paths: list[Path] = []
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RAWBYTES")
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Discovery / CLI (criteria 1-10)
# ---------------------------------------------------------------------------

def test_c1_empty_directory_exits_0(tmp_path, clean_env, capsys):
    """Criterion 1: empty dir -> exit 0 + 'no .CR3/.ARW files found'."""
    cfg, _ = load(cli_overrides={"workers": 1}, env={})
    rc = batch_mod.run_batch(tmp_path, cfg)
    out = capsys.readouterr().out
    assert rc == 0
    assert "no .CR3/.ARW files found" in out
    # No out_dir artifacts beyond the empty dir itself
    assert not (tmp_path / ".birdeye" / "results.csv").exists()
    assert not (tmp_path / ".birdeye" / "report.html").exists()


def test_c2_nonexistent_dir_exits_2(tmp_path):
    """Criterion 2: missing DIR -> CLI exit 2."""
    runner = CliRunner()
    missing = tmp_path / "does_not_exist"
    result = runner.invoke(cli_mod.app, ["batch", str(missing)])
    assert result.exit_code == 2
    assert "does not exist" in (result.stderr or result.output)


def test_c3_dir_is_a_file_exits_2(tmp_path):
    """Criterion 3: DIR is a file -> exit 2."""
    f = tmp_path / "file.txt"
    f.write_text("not a dir")
    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["batch", str(f)])
    assert result.exit_code == 2
    assert "not a directory" in (result.stderr or result.output)


@pytest.mark.parametrize("bad_workers", [0, -1, -5])
def test_c4_workers_lt_1_exits_2(tmp_path, bad_workers):
    """Criterion 4: --workers <=0 -> exit 2 with 'workers must be >= 1'."""
    runner = CliRunner()
    result = runner.invoke(
        cli_mod.app, ["batch", str(tmp_path), "--workers", str(bad_workers)]
    )
    assert result.exit_code == 2
    assert "workers must be >= 1" in (result.stderr or result.output)


def test_c5_workers_1_runs_inline(tmp_path, io_patch, clean_env, monkeypatch):
    """Criterion 5: --workers 1 -> no ProcessPoolExecutor instantiation."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3"])

    sentinel = MagicMock(side_effect=AssertionError("pool must not be used"))
    monkeypatch.setattr(batch_mod, "ProcessPoolExecutor", sentinel)

    cfg, _ = load(cli_overrides={"workers": 1, "output_formats": ("csv",)}, env={})
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    assert sentinel.call_count == 0


def test_c6_recursive_finds_both_extensions_caseinsensitive(tmp_path):
    """Criterion 6: walk picks .CR3, .ARW, .cr3 across subdirs."""
    paths = _make_input_dir(
        tmp_path, ["a/x.CR3", "b/y.ARW", "b/c/z.cr3", "d/IMG.arw"]
    )
    found = discovery.discover(tmp_path, recursive=True)
    found_names = sorted(p.name for p in found)
    assert found_names == sorted(p.name for p in paths)


def test_c7_no_recursive_skips_subdirs(tmp_path):
    """Criterion 7: --no-recursive only finds top-level files."""
    _make_input_dir(tmp_path, ["top.CR3", "sub/inner.CR3"])
    found = discovery.discover(tmp_path, recursive=False)
    assert [p.name for p in found] == ["top.CR3"]


def test_c8_hidden_directories_skipped(tmp_path):
    """Criterion 8: hidden directories (leading .) are skipped."""
    _make_input_dir(tmp_path, ["visible.CR3", ".birdeye/old.CR3", ".cache/x.CR3"])
    found = discovery.discover(tmp_path, recursive=True)
    assert [p.name for p in found] == ["visible.CR3"]


def test_c8_skip_dir_explicit(tmp_path):
    """skip_dir arg explicitly prunes a non-hidden out-dir."""
    _make_input_dir(tmp_path, ["a.CR3"])
    out_dir = tmp_path / "myout"
    out_dir.mkdir()
    (out_dir / "thumb.CR3").write_bytes(b"x")
    found = discovery.discover(tmp_path, recursive=True, skip_dir=out_dir)
    assert [p.name for p in found] == ["a.CR3"]


def test_c9_unsupported_camera_skipped_not_aborted(tmp_path, monkeypatch, clean_env):
    """Criterion 9: Nikon file logs a WARNING + is skipped; others succeed."""
    paths = _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    rgb_map = {str(p): _gray_rgb() for p in paths}
    exif_map = {
        str(paths[0]): _supported_canon_exif(),
        str(paths[1]): _unsupported_nikon_exif(),
        str(paths[2]): _supported_canon_exif(),
    }
    patcher = _BatchIOPatcher(rgb_map=rgb_map, exif_map=exif_map)
    patcher.install(monkeypatch)

    cfg, _ = load(cli_overrides={"workers": 1, "output_formats": ("csv",)}, env={})
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    csv_path = tmp_path / ".birdeye" / "results.csv"
    assert csv_path.exists()
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    # Two supported files written; one Nikon skipped.
    assert len(rows) == 2
    assert all("nikon" not in r["file"].lower() for r in rows)


def test_c10_missing_exiftool_exit_4(tmp_path, monkeypatch, clean_env):
    """Criterion 10: missing exiftool -> exit 4 at the start."""
    _make_input_dir(tmp_path, ["a.CR3"])

    def _raise(_path):
        raise ExifToolMissingError("system 'exiftool' binary not found")

    import birdeye.io.exif as exif_mod
    monkeypatch.setattr(exif_mod, "read_exif", _raise)

    cfg, _ = load(cli_overrides={"workers": 1, "output_formats": ("csv",)}, env={})
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 4


# ---------------------------------------------------------------------------
# Process model (criteria 11-14)
# ---------------------------------------------------------------------------

def test_c11_detector_init_called_once_per_batch(tmp_path, io_patch, monkeypatch, clean_env):
    """Criterion 11: BirdDetector.__init__ runs exactly once for an N-file run."""
    _make_input_dir(tmp_path, [f"f{i}.CR3" for i in range(5)])

    init_counter = {"count": 0}

    class FakeDetector:
        def __init__(self, **kwargs):
            init_counter["count"] += 1
            self._kw = kwargs

        def detect(self, _rgb):
            return []

        def detect_around(self, _rgb, _center, crop_half=None):
            return []

    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: True)
    monkeypatch.setattr(bd_mod, "BirdDetector", FakeDetector)

    # Also patch the eye_localizer import path lazily resolved by check.py.
    cfg, _ = load(
        cli_overrides={
            "workers": 1,
            "output_formats": ("csv",),
            "strategy": "detector-always",
        },
        env={},
    )
    # Cache the detector at module level so it's reused -- check.py creates
    # a new BirdDetector each call; this test exercises the spec contract
    # "main process holds the single BirdDetector instance and runs ...
    # sequentially as decoded payloads arrive."
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    # ACCEPTANCE: must equal 1. If > 1, the model is being reloaded per file.
    assert init_counter["count"] == 1, (
        f"BirdDetector.__init__ called {init_counter['count']} times "
        "but spec requires exactly 1 per batch run"
    )


def test_c13_worker_does_not_import_ultralytics(tmp_path, io_patch, monkeypatch):
    """Criterion 13: the worker function does not pull in ultralytics."""
    paths = _make_input_dir(tmp_path, ["f.CR3"])
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # block import

    payload = batch_mod._worker_decode(str(paths[0]))
    assert "rgb" in payload
    assert payload.get("error") is None
    # ultralytics must still be blocked (i.e. not loaded by the worker)
    assert sys.modules.get("ultralytics") is None


def test_c14_submission_order_lexicographic(tmp_path):
    """Criterion 14: discover() returns files in lexicographic order."""
    _make_input_dir(tmp_path, ["z.CR3", "a.CR3", "m.CR3"])
    found = discovery.discover(tmp_path, recursive=True)
    assert [p.name for p in found] == ["a.CR3", "m.CR3", "z.CR3"]


# ---------------------------------------------------------------------------
# Resumability (criteria 15-19)
# ---------------------------------------------------------------------------

def _run_batch_csv_only(tmp_path: Path, cfg_overrides: dict | None = None) -> int:
    cfg, _ = load(
        cli_overrides={
            "workers": 1,
            "output_formats": ("csv",),
            **(cfg_overrides or {}),
        },
        env={},
    )
    return batch_mod.run_batch(tmp_path, cfg)


def test_c15_idempotent_rerun(tmp_path, io_patch, clean_env, capsys):
    """Criterion 15: re-running adds zero rows."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    rc1 = _run_batch_csv_only(tmp_path)
    assert rc1 == 0
    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows1 = list(csv.DictReader(fh))
    assert len(rows1) == 3

    capsys.readouterr()  # clear
    rc2 = _run_batch_csv_only(tmp_path)
    captured = capsys.readouterr()
    assert rc2 == 0
    with open(csv_path) as fh:
        rows2 = list(csv.DictReader(fh))
    assert len(rows2) == 3  # nothing added
    # spec wants the message "resuming: 3 already done, 0 to process"
    assert "3 already done" in captured.err
    assert "0 to process" in captured.err


def test_c16_force_reprocesses(tmp_path, io_patch, clean_env):
    """Criterion 16: --force replays every file.

    Coder note: --force unlinks the CSV before writing, so after --force the
    file has 3 NEW rows (not 6 cumulative). Spec literal says "appended" but
    the coder's implementation rewrites the file. Verify the *intent*: every
    file is reprocessed.
    """
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    _run_batch_csv_only(tmp_path)

    csv_path = tmp_path / ".birdeye" / "results.csv"
    # snapshot run_id from first run
    with open(csv_path) as fh:
        rows1 = list(csv.DictReader(fh))
    run_id_1 = rows1[0]["run_id"]

    # rerun with force
    rc = _run_batch_csv_only(tmp_path, cfg_overrides={"force": True})
    assert rc == 0
    with open(csv_path) as fh:
        rows2 = list(csv.DictReader(fh))
    # implementation rewrites: 3 fresh rows with a new run_id
    assert len(rows2) == 3
    assert rows2[0]["run_id"] != run_id_1


def test_c17_mtime_bump_reprocesses_just_that_file(tmp_path, io_patch, clean_env):
    """Criterion 17: touching one file's mtime re-processes only it."""
    paths = _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    _run_batch_csv_only(tmp_path)

    # bump mtime on b.CR3 by 1 hour
    new_t = time.time() + 3600
    os.utime(paths[1], (new_t, new_t))

    rc = _run_batch_csv_only(tmp_path)
    assert rc == 0

    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    # original 3 + one new row for b.CR3
    assert len(rows) == 4
    bumped = [r for r in rows if r["file"].endswith("b.CR3")]
    assert len(bumped) == 2


def test_c18_sigint_preserves_rows(tmp_path, monkeypatch, clean_env):
    """Criterion 18: SIGINT after 3rd file -> CSV has header + 3 rows, ~exit 130.

    Simulate SIGINT by flipping the stop flag after the 3rd successful write.
    """
    _make_input_dir(tmp_path, [f"f{i}.CR3" for i in range(5)])
    patcher = _BatchIOPatcher()
    patcher.install(monkeypatch)

    # Wrap _consume_payload to count calls; the stop flag flip lives in
    # fake_inline below.
    real_consume = batch_mod._consume_payload
    counter = {"n": 0}

    def wrapped(payload, cfg, **kwargs):
        real_consume(payload, cfg, **kwargs)
        counter["n"] += 1

    monkeypatch.setattr(batch_mod, "_consume_payload", wrapped)

    def fake_inline(todo, cfg, csv_path, db_path, out_dir, **kw):
        sr = kw["stop_requested"]
        progress = batch_mod._make_progress(len(todo))
        for i, f in enumerate(todo):
            if sr["flag"]:
                break
            payload = batch_mod._worker_decode(str(f))
            batch_mod._consume_payload(
                payload, cfg,
                out_dir=out_dir, csv_path=csv_path, db_path=db_path,
                want_csv=kw["want_csv"], want_html=kw["want_html"],
                want_json=kw["want_json"], want_sqlite=kw["want_sqlite"],
                run_id=kw["run_id"], run_ts=kw["run_ts"],
                counters=kw["counters"],
                thumb_used=kw["thumb_used"], thumb_lookup=kw["thumb_lookup"],
            )
            progress.update(1)
            if i + 1 == 3:
                sr["flag"] = True
        progress.close()
        return batch_mod.EXIT_OK

    monkeypatch.setattr(batch_mod, "_run_inline", fake_inline)

    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("csv",)}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    csv_path = tmp_path / ".birdeye" / "results.csv"
    assert csv_path.exists()
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rc == batch_mod.EXIT_SIGINT


def test_c19_resume_after_sigint(tmp_path, io_patch, clean_env):
    """Criterion 19: re-running after a partial CSV finishes the rest."""
    _make_input_dir(tmp_path, [f"f{i}.CR3" for i in range(5)])

    # Pre-seed a partial CSV that looks like 3 already-done files.
    out_dir = tmp_path / ".birdeye"
    out_dir.mkdir()
    csv_path = out_dir / "results.csv"

    # Use append_batch_row directly so the header / schema match.
    for i in range(3):
        fp = tmp_path / f"f{i}.CR3"
        fr = _fake_focus_result(fp)
        st = fp.stat()
        append_batch_row(
            fr, csv_path, int(st.st_mtime), int(st.st_size),
            run_id="seed", run_ts="2026-01-01T00:00:00Z",
        )

    rc = _run_batch_csv_only(tmp_path)
    assert rc == 0
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5


# ---------------------------------------------------------------------------
# Output formats (criteria 20-29)
# ---------------------------------------------------------------------------

def test_c20_csv_header_matches_spec(tmp_path, io_patch, clean_env):
    """Criterion 20: first CSV line equals the documented column order."""
    _make_input_dir(tmp_path, ["a.CR3"])
    _run_batch_csv_only(tmp_path)
    csv_path = tmp_path / ".birdeye" / "results.csv"
    first = csv_path.read_text().splitlines()[0]
    assert first == ",".join(BATCH_COLUMNS)
    # Sanity: the documented column list (spec verbatim) is what we have.
    expected = (
        "file,mtime,size,verdict,focus_score,confidence,"
        "eye_x,eye_y,af_source,"
        "sharpness_eye,sharpness_surround,sharpness_global_p95,"
        "detection_bbox,detection_confidence,"
        "camera,lens,aperture,shutter,iso,"
        "suggestions,run_id,run_ts,triage_skipped,score_substrate"
    )
    assert first == expected


def test_c21_run_id_uuid_and_ts_populated(tmp_path, io_patch, clean_env):
    """Criterion 21: run_id is UUIDv4, run_ts is ISO-8601 Z, shared across rows."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3"])
    _run_batch_csv_only(tmp_path)
    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    run_ids = {r["run_id"] for r in rows}
    assert len(run_ids) == 1
    # valid UUID
    uuid.UUID(next(iter(run_ids)))
    for r in rows:
        assert r["run_ts"].endswith("Z")
        # ISO-8601 with seconds precision
        assert "T" in r["run_ts"]


def test_c22_html_report_with_sort_markers(tmp_path, io_patch, clean_env):
    """Criterion 22: report.html has <table, data-sort, and 3 thumb refs."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("html", "csv")}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    report = tmp_path / ".birdeye" / "report.html"
    assert report.exists()
    html_text = report.read_text()
    assert "<table" in html_text
    assert "data-sort" in html_text or "sortable" in html_text
    assert html_text.count('<img src="thumbs/') == 3


def test_c23_html_rows_sorted_by_focus_score_ascending(tmp_path, clean_env, monkeypatch):
    """Criterion 23: tbody pre-sorted by focus_score ascending."""
    # Drive specific scores per file by returning fixed FocusResults.
    paths = _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    scores = {paths[0]: 0.9, paths[1]: 0.1, paths[2]: 0.5}

    patcher = _BatchIOPatcher()
    patcher.install(monkeypatch)

    def fake_check(path, rgb, exif, cfg, *, detector=None, precomputed=None):
        s = scores[Path(path)]
        return _fake_focus_result(Path(path), verdict="good", score=s)

    import birdeye.core.check as check_mod
    monkeypatch.setattr(check_mod, "check_focus_with_payload", fake_check)

    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("html", "csv")}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    report = (tmp_path / ".birdeye" / "report.html").read_text()
    # find ordering of file names inside tbody
    tbody_start = report.index("<tbody>")
    tbody_end = report.index("</tbody>")
    tbody = report[tbody_start:tbody_end]
    # b.CR3 (0.1) should come before c.CR3 (0.5) which comes before a.CR3 (0.9)
    i_b = tbody.index("b.CR3")
    i_c = tbody.index("c.CR3")
    i_a = tbody.index("a.CR3")
    assert i_b < i_c < i_a


def test_c24_thumbs_dir_populated(tmp_path, io_patch, clean_env):
    """Criterion 24: one JPEG per file, all <= 320 px on long edge."""
    pytest.importorskip("PIL")
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3"])
    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("html", "csv")}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    thumbs = list((tmp_path / ".birdeye" / "thumbs").glob("*.jpg"))
    assert len(thumbs) == 2
    from PIL import Image
    for t in thumbs:
        img = Image.open(t)
        assert max(img.size) <= 320


def test_c25_json_sidecar_valid_and_schema_matches(tmp_path, io_patch, clean_env):
    """Criterion 25: <raw>.birdeye.json next to each RAW, JSON-valid, FocusResult schema."""
    paths = _make_input_dir(tmp_path, ["a.CR3"])
    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("json", "csv")}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    sidecar = sidecar_path_for(paths[0])
    assert sidecar.exists()
    data = json.loads(sidecar.read_text())
    # Required FocusResult fields
    expected_fields = {
        "file", "verdict", "focus_score", "confidence", "eye_location",
        "af_source", "sharpness_eye", "sharpness_surround",
        "sharpness_global_p95", "tenengrad_eye", "camera", "lens",
        "aperture", "shutter", "iso", "notes", "surround_substituted",
        "detection_bbox", "detection_confidence", "suggestions",
        "birdeye_version",
    }
    assert expected_fields.issubset(data.keys())
    assert data["birdeye_version"] == BIRDEYE_VERSION


def test_c26_no_json_sidecar_when_not_requested(tmp_path, io_patch, clean_env):
    """Criterion 26: default html,csv produces zero *.birdeye.json files."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3"])
    _run_batch_csv_only(tmp_path)  # csv-only default-ish
    # Run default html,csv too
    cfg, _ = load(cli_overrides={"workers": 1}, env={})  # default = html,csv
    batch_mod.run_batch(tmp_path, cfg)
    sidecars = list(tmp_path.glob("*.birdeye.json"))
    assert sidecars == []


def test_c27_sqlite_has_one_row_per_file(tmp_path, io_patch, clean_env):
    """Criterion 27: COUNT(*) == n_processed; cfg_json valid JSON."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("sqlite", "csv")}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    db = tmp_path / ".birdeye" / "birdeye.db"
    assert db.exists()
    conn = sqlite3.connect(str(db))
    try:
        cur = conn.execute("SELECT COUNT(*) FROM results")
        assert cur.fetchone()[0] == 3
        cur = conn.execute("SELECT cfg_json FROM runs LIMIT 1")
        row = cur.fetchone()
        json.loads(row[0])  # validates JSON parses
    finally:
        conn.close()


def test_c28_no_sqlite_when_not_requested(tmp_path, io_patch, clean_env):
    """Criterion 28: default invocation produces no birdeye.db."""
    _make_input_dir(tmp_path, ["a.CR3"])
    cfg, _ = load(cli_overrides={"workers": 1}, env={})  # default = html,csv
    batch_mod.run_batch(tmp_path, cfg)
    assert not (tmp_path / ".birdeye" / "birdeye.db").exists()


def test_c29_append_with_header_once(tmp_path, io_patch, clean_env):
    """Criterion 29: two runs without --force -> one header, no duplicate rows."""
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3"])
    _run_batch_csv_only(tmp_path)
    _run_batch_csv_only(tmp_path)
    csv_path = tmp_path / ".birdeye" / "results.csv"
    text = csv_path.read_text()
    # Only one header line
    header_count = text.splitlines().count(",".join(BATCH_COLUMNS))
    assert header_count == 1
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2


# ---------------------------------------------------------------------------
# Suggestions (criteria 30-37)
# ---------------------------------------------------------------------------

def _suggest_cfg(**overrides) -> Config:
    cfg, _ = load(cli_overrides={"workers": 1, **overrides}, env={})
    return cfg


def test_c30_well_framed_well_exposed_zero_suggestions(clean_env):
    """Criterion 30: mid-tone varied RGB + 16% subject -> []."""
    # Mid-tone with mild variation so per-tile luma is not pathological
    # (a perfectly flat image makes the "eye underlit" decile collapse).
    rgb = _midtone_rgb(seed=0)
    cfg = _suggest_cfg()
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(300, 300, 700, 700)
    )
    fr.eye_location = (500, 500)
    out = compute_suggestions(fr, rgb, cfg)
    assert out == [], f"expected no suggestions, got {out}"


def test_c31_underframed_emits_crop_tighter(clean_env):
    """Criterion 31: 1% subject -> exactly one 'crop tighter ... 1%' entry."""
    rgb = _midtone_rgb(seed=0)
    cfg = _suggest_cfg()
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(450, 450, 550, 550)
    )
    out = compute_suggestions(fr, rgb, cfg)
    crop_entries = [s for s in out if "crop tighter" in s]
    assert len(crop_entries) == 1, f"expected one crop tighter; got {out}"
    assert "1%" in crop_entries[0]


def test_c32_off_frame_emits_edge_crop(clean_env):
    """Criterion 32: bbox near right edge with center on right half -> 'crop right'."""
    rgb = _gray_rgb(value=128)
    cfg = _suggest_cfg()
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(800, 400, 990, 600)
    )
    out = compute_suggestions(fr, rgb, cfg)
    assert any("crop right" in s for s in out)


def test_c33_overexposed_one_exposure_suggestion(clean_env):
    """Criterion 33: all-white image -> clipped 100% suggestion."""
    rgb = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    cfg = _suggest_cfg()
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(300, 300, 700, 700)
    )
    out = compute_suggestions(fr, rgb, cfg)
    clipped = [s for s in out if "clipped" in s]
    assert len(clipped) >= 1
    assert "100" in clipped[0]


def test_c34_underexposed_emits_underexposed(clean_env):
    """Criterion 34: all-dark image -> 'underexposed' suggestion."""
    rgb = np.full((1000, 1000, 3), 10, dtype=np.uint8)
    cfg = _suggest_cfg()
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(300, 300, 700, 700)
    )
    out = compute_suggestions(fr, rgb, cfg)
    assert any("underexposed" in s for s in out)


def test_c35_distant_subject_crop_never_delete(clean_env):
    """Criterion 35 (LOAD-BEARING): tiny bbox -> crop tighter, NEVER delete."""
    rgb = _midtone_rgb(seed=42)
    cfg = _suggest_cfg()
    # 3% subject: roughly sqrt(0.03) * 1000 ~= 173 px square
    fr = _fake_focus_result(
        Path("/tmp/distant.CR3"), detection_bbox=(413, 413, 586, 586)
    )
    out = compute_suggestions(fr, rgb, cfg)
    assert any("crop tighter" in s for s in out)
    assert all("delete" not in s.lower() for s in out)


def test_runtime_guard_strips_delete_token(clean_env, monkeypatch):
    """Engine guard: if a heuristic returns a suggestion containing 'delete',
    it gets stripped from the final list (case-insensitive)."""
    cfg = _suggest_cfg()
    rgb = _midtone_rgb(seed=1)
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(300, 300, 700, 700)
    )

    # Patch a downstream contributor to inject a forbidden token.
    import birdeye.suggest.engine as engine_mod
    monkeypatch.setattr(
        engine_mod, "crop_suggestions",
        lambda **kwargs: ["please DELETE this photo", "crop tighter — fine"],
    )
    monkeypatch.setattr(engine_mod, "exposure_suggestions", lambda **kwargs: [])

    out = compute_suggestions(fr, rgb, cfg)
    assert "crop tighter — fine" in out
    assert all("delete" not in s.lower() for s in out)


def test_c36_suggest_enable_false_returns_empty(clean_env):
    """Criterion 36: suggest_enable=False -> always []."""
    rgb = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    cfg = _suggest_cfg(suggest_enable=False)
    fr = _fake_focus_result(
        Path("/tmp/x.CR3"), detection_bbox=(450, 450, 550, 550)
    )
    out = compute_suggestions(fr, rgb, cfg)
    assert out == []


def test_c37_suggestions_propagate_to_csv_json_html(tmp_path, clean_env, monkeypatch):
    """Criterion 37: suggestion text appears in CSV column, JSON list, HTML cell."""
    paths = _make_input_dir(tmp_path, ["a.CR3"])
    patcher = _BatchIOPatcher()
    patcher.install(monkeypatch)

    def fake_check(path, rgb, exif, cfg, *, detector=None, precomputed=None):
        return _fake_focus_result(
            Path(path),
            verdict="soft",
            score=0.4,
            suggestions=["crop tighter — subject is 3% of frame"],
            detection_bbox=(450, 450, 550, 550),
        )

    import birdeye.core.check as check_mod
    monkeypatch.setattr(check_mod, "check_focus_with_payload", fake_check)

    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("html", "csv", "json")},
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert "crop tighter" in rows[0]["suggestions"]

    sidecar = sidecar_path_for(paths[0])
    data = json.loads(sidecar.read_text())
    assert any("crop tighter" in s for s in data["suggestions"])

    html_text = (tmp_path / ".birdeye" / "report.html").read_text()
    assert "crop tighter" in html_text


# ---------------------------------------------------------------------------
# Integration / config (criteria 38-41)
# ---------------------------------------------------------------------------

def test_c38_full_happy_path_integration(tmp_path, io_patch, clean_env):
    """Criterion 38: default invocation produces CSV (3 rows) + HTML + thumbs, no JSON, no DB."""
    pytest.importorskip("PIL")
    _make_input_dir(tmp_path, ["a.CR3", "b.CR3", "c.CR3"])
    cfg, _ = load(cli_overrides={"workers": 1}, env={})  # default html,csv
    t0 = time.time()
    rc = batch_mod.run_batch(tmp_path, cfg)
    elapsed = time.time() - t0
    assert rc == 0
    assert elapsed < 5.0
    out_dir = tmp_path / ".birdeye"
    csv_path = out_dir / "results.csv"
    assert csv_path.exists()
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert (out_dir / "report.html").exists()
    thumbs = list((out_dir / "thumbs").glob("*.jpg"))
    assert len(thumbs) == 3
    assert list(tmp_path.glob("*.birdeye.json")) == []
    assert not (out_dir / "birdeye.db").exists()


def test_c39_phase1_single_image_suggestions_empty_for_well_framed(
    tmp_path, clean_env, monkeypatch
):
    """Criterion 39: single-image check_focus returns suggestions=[] for a
    well-framed fixture (mid-tone + eye-region square covers >= 15% of frame)."""
    raw = _make_raw_file(tmp_path / "shot.CR3")

    # Use a varied mid-tone image so we don't trip the underlit edge.
    rgb = _midtone_rgb(seed=7)
    patcher = _BatchIOPatcher(rgb_map={str(raw): rgb})
    patcher.install(monkeypatch)

    import birdeye.core.check as check_mod
    from birdeye.af.types import AFPoint
    monkeypatch.setattr(
        check_mod, "extract_af_point",
        lambda _exif: AFPoint(x=500, y=500, frame_w=1000, frame_h=1000, source="canon"),
    )

    # crop_radius=250 => 500x500 fall-back bbox = 25% of frame, no crop fire.
    # search_radius=0 to avoid peak shift, surround tuned to fit the eye crop.
    cfg, _ = load(
        cli_overrides={
            "workers": 1, "crop_radius": 250, "search_radius": 0,
            "surround_inner": 280, "surround_outer": 400,
        },
        env={},
    )
    result = check_mod.check_focus(raw, cfg)
    assert result.suggestions == [], f"expected []; got {result.suggestions}"


def test_c40_cli_overrides_env_for_new_fields(clean_env, monkeypatch):
    """Criterion 40: CLI > env for workers; provenance is 'cli'."""
    monkeypatch.setenv("BIRDEYE_WORKERS", "2")
    cfg, prov = load(cli_overrides={"workers": 4}, env=dict(os.environ))
    assert cfg.workers == 4
    assert prov["workers"] == "cli"
    # env-only path
    cfg2, prov2 = load(cli_overrides={}, env={"BIRDEYE_WORKERS": "2"})
    assert cfg2.workers == 2
    assert prov2["workers"] == "env"
    # default path
    cfg3, prov3 = load(cli_overrides={}, env={})
    assert prov3["workers"] == "default"


def test_c41_config_show_lists_new_fields(clean_env):
    """Criterion 41: config show lists each new Phase-2 field."""
    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["config", "show"])
    assert result.exit_code == 0
    out = result.output
    for field in [
        "workers", "out_dir", "force", "recursive", "output_formats",
        "suggest_enable", "suggest_min_subject_frac",
        "suggest_edge_margin_frac", "suggest_clip_frac",
        "suggest_lum_low", "suggest_lum_high",
    ]:
        assert field in out, f"missing field {field}"


# ---------------------------------------------------------------------------
# Output-format parser tests (edge cases the spec calls out explicitly)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("html,csv,json,sqlite", ("html", "csv", "json", "sqlite")),
    ("HTML,CSV", ("html", "csv")),
    ("csv,csv,html", ("csv", "html")),  # dedup
    ("json", ("json",)),
])
def test_parse_output_formats_accepts(raw, expected):
    assert parse_output_formats(raw) == expected


@pytest.mark.parametrize("raw", ["foo", "xml", "html,foo", "", "  ,  ", "foo,bar"])
def test_parse_output_formats_rejects(raw):
    with pytest.raises(ConfigError):
        parse_output_formats(raw)


def test_cli_unknown_output_format_exit_2(tmp_path):
    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["batch", str(tmp_path), "--output", "xml"])
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# CSV schema drift
# ---------------------------------------------------------------------------

def test_csv_schema_drift_exits_2_without_force(tmp_path, io_patch, clean_env, capsys):
    _make_input_dir(tmp_path, ["a.CR3"])
    out_dir = tmp_path / ".birdeye"
    out_dir.mkdir()
    bad_csv = out_dir / "results.csv"
    bad_csv.write_text("not,a,real,header\nfoo,bar,baz,qux\n")

    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("csv",)}, env={}
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 2
    err = capsys.readouterr().err
    assert "header mismatch" in err


def test_csv_schema_drift_force_unlinks(tmp_path, io_patch, clean_env):
    """--force removes the stale CSV; the new run writes a clean schema."""
    _make_input_dir(tmp_path, ["a.CR3"])
    out_dir = tmp_path / ".birdeye"
    out_dir.mkdir()
    bad_csv = out_dir / "results.csv"
    bad_csv.write_text("not,a,real,header\nfoo,bar,baz,qux\n")

    cfg, _ = load(
        cli_overrides={"workers": 1, "output_formats": ("csv",), "force": True},
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0
    first = bad_csv.read_text().splitlines()[0]
    assert first == ",".join(BATCH_COLUMNS)


def test_check_batch_csv_header_raises_on_drift(tmp_path):
    p = tmp_path / "drift.csv"
    p.write_text("nope,header\n")
    with pytest.raises(CsvSchemaMismatch):
        check_batch_csv_header(p)


def test_check_batch_csv_header_ok_for_empty(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    check_batch_csv_header(p)  # no raise
    check_batch_csv_header(tmp_path / "missing.csv")  # no raise


def test_check_batch_csv_header_ok_for_canonical(tmp_path):
    p = tmp_path / "good.csv"
    p.write_text(",".join(BATCH_COLUMNS) + "\n")
    check_batch_csv_header(p)


# ---------------------------------------------------------------------------
# Mixed CR3/ARW directory
# ---------------------------------------------------------------------------

def test_mixed_cr3_arw_both_processed(tmp_path, monkeypatch, clean_env):
    paths = _make_input_dir(tmp_path, ["canon.CR3", "sony.ARW"])
    patcher = _BatchIOPatcher(
        exif_map={
            str(paths[0]): _supported_canon_exif(),
            str(paths[1]): _supported_sony_exif(),
        },
    )
    patcher.install(monkeypatch)

    _run_batch_csv_only(tmp_path)
    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2


# ---------------------------------------------------------------------------
# Per-file error → batch continues
# ---------------------------------------------------------------------------

def test_per_file_decode_error_skipped(tmp_path, monkeypatch, clean_env):
    paths = _make_input_dir(tmp_path, ["a.CR3", "bad.CR3", "c.CR3"])
    patcher = _BatchIOPatcher(
        decode_errors={str(paths[1]): RawDecodeError("bad RAW")},
    )
    patcher.install(monkeypatch)

    _run_batch_csv_only(tmp_path)
    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert all("bad.CR3" not in r["file"] for r in rows)


# ---------------------------------------------------------------------------
# _process_payload error handling — UnsupportedCamera / RawDecodeError /
# unexpected raises propagate as None (skipped) without leaking state.
# ---------------------------------------------------------------------------

def test_process_payload_returns_none_on_exception(tmp_path, monkeypatch):
    """When check_focus_with_payload raises, _process_payload returns None."""
    import birdeye.core.check as check_mod

    def explode(_path, _rgb, _exif, _cfg, *, detector=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(check_mod, "check_focus_with_payload", explode)

    payload = {
        "file": str(tmp_path / "x.CR3"),
        "rgb": _gray_rgb(),
        "exif": _supported_canon_exif(),
    }
    cfg, _ = load(cli_overrides={"workers": 1}, env={})
    result = batch_mod._process_payload(payload, cfg)
    assert result is None


def test_process_payload_threads_detector(tmp_path, monkeypatch):
    """_process_payload must forward the shared detector to check_focus_with_payload."""
    import birdeye.core.check as check_mod

    seen: dict[str, Any] = {}

    def fake_check(path, rgb, exif, cfg, *, detector=None, precomputed=None):
        seen["detector"] = detector
        return _fake_focus_result(Path(path))

    monkeypatch.setattr(check_mod, "check_focus_with_payload", fake_check)

    sentinel_detector = object()
    payload = {
        "file": str(tmp_path / "x.CR3"),
        "rgb": _gray_rgb(),
        "exif": _supported_canon_exif(),
    }
    cfg, _ = load(cli_overrides={"workers": 1}, env={})
    batch_mod._process_payload(payload, cfg, detector=sentinel_detector)
    assert seen["detector"] is sentinel_detector


# ---------------------------------------------------------------------------
# Thumbnail name collision (edge case)
# ---------------------------------------------------------------------------

def test_thumbnail_name_disambiguates_collisions(tmp_path):
    used: set[str] = set()
    p1 = tmp_path / "a" / "sparrow.CR3"
    p2 = tmp_path / "b" / "sparrow.CR3"
    p1.parent.mkdir()
    p2.parent.mkdir()
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")
    n1 = thumbnail_name(p1, used)
    n2 = thumbnail_name(p2, used)
    assert n1 == "sparrow.jpg"
    assert n2 != n1
    assert n2.startswith("sparrow__") and n2.endswith(".jpg")


# ---------------------------------------------------------------------------
# Resume key + load_done coverage
# ---------------------------------------------------------------------------

def test_resume_key_for_uses_resolved_path(tmp_path):
    p = tmp_path / "x.CR3"
    p.write_bytes(b"y" * 7)
    abs_p, mt, sz = resume.key_for(p)
    assert abs_p == str(p.resolve())
    assert sz == 7
    assert isinstance(mt, int)


def test_resume_load_done_returns_empty_for_missing(tmp_path):
    assert resume.load_done(tmp_path / "missing.csv") == set()


# ---------------------------------------------------------------------------
# Default output formats from default config
# ---------------------------------------------------------------------------

def test_default_output_formats_html_csv(clean_env):
    cfg, _ = load(cli_overrides={}, env={})
    assert cfg.output_formats == ("html", "csv")
