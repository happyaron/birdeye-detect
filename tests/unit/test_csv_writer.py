"""Tests for `birdeye.output.csv_writer`.

Acceptance criteria covered:
- 14 CSV append, header-once
- 15 CSV column contract (exact column order)
"""

from __future__ import annotations

import csv

import pytest

from birdeye.core.result import FocusResult
from birdeye.errors import ConfigError
from birdeye.output.csv_writer import COLUMNS, append_result


def _make_result(file: str = "/abs/a.cr3", verdict: str = "perfect") -> FocusResult:
    return FocusResult(
        file=file,
        verdict=verdict,
        focus_score=0.91,
        confidence="high",
        eye_location=(500, 500),
        af_source="canon",
        sharpness_eye=1234.5,
        sharpness_surround=120.0,
        sharpness_global_p95=300.0,
        tenengrad_eye=5000.0,
        camera="Canon EOS R5",
        lens="RF 100-500mm",
        aperture=5.6,
        shutter="1/2000",
        iso=800,
        notes=["fine"],
    )


# -- criterion 15 ----------------------------------------------------------

def test_csv_column_contract_exact() -> None:
    expected = (
        "file,verdict,focus_score,confidence,eye_x,eye_y,af_source,"
        "sharpness_eye,sharpness_surround,sharpness_global_p95,"
        "detection_bbox,detection_confidence,"
        "camera,lens,aperture,shutter,iso"
    )
    assert ",".join(COLUMNS) == expected


def test_csv_first_line_is_header(tmp_path) -> None:
    path = tmp_path / "results.csv"
    append_result(_make_result(), path)
    first = path.read_text(encoding="utf-8").splitlines()[0]
    expected = (
        "file,verdict,focus_score,confidence,eye_x,eye_y,af_source,"
        "sharpness_eye,sharpness_surround,sharpness_global_p95,"
        "detection_bbox,detection_confidence,"
        "camera,lens,aperture,shutter,iso"
    )
    assert first == expected


# -- criterion 14 ----------------------------------------------------------

def test_csv_append_creates_header_then_data_row(tmp_path) -> None:
    path = tmp_path / "results.csv"
    append_result(_make_result("/abs/a.cr3"), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2, lines
    # Header + one data row.
    assert lines[0].startswith("file,verdict,")
    assert "/abs/a.cr3" in lines[1]


def test_csv_second_append_does_not_duplicate_header(tmp_path) -> None:
    path = tmp_path / "results.csv"
    append_result(_make_result("/abs/a.cr3"), path)
    append_result(_make_result("/abs/b.cr3"), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, lines
    # Only first line is the header.
    assert lines[0].startswith("file,")
    assert not lines[1].startswith("file,verdict,focus_score,confidence,eye_x,eye_y")
    assert not lines[2].startswith("file,verdict,focus_score,confidence,eye_x,eye_y")
    assert "/abs/a.cr3" in lines[1]
    assert "/abs/b.cr3" in lines[2]


def test_csv_quoting_handles_commas_in_lens(tmp_path) -> None:
    path = tmp_path / "results.csv"
    r = _make_result()
    r.lens = "RF 100-500mm, f/4.5-7.1"
    append_result(r, path)
    rows = list(csv.reader(path.open(encoding="utf-8")))
    assert rows[0] == list(COLUMNS)
    # Make sure the lens column round-trips intact.
    lens_idx = COLUMNS.index("lens")
    assert rows[1][lens_idx] == "RF 100-500mm, f/4.5-7.1"


def test_csv_handles_no_af_data_with_none_fields(tmp_path) -> None:
    path = tmp_path / "out.csv"
    r = FocusResult(
        file="/abs/c.cr3",
        verdict="no_af_data",
        focus_score=None,
        confidence="low",
        eye_location=None,
        af_source="unknown",
        sharpness_eye=None,
        sharpness_surround=None,
        sharpness_global_p95=None,
        tenengrad_eye=None,
        camera=None,
        lens=None,
        aperture=None,
        shutter=None,
        iso=None,
        notes=[],
    )
    append_result(r, path)
    rows = list(csv.reader(path.open(encoding="utf-8")))
    assert rows[0] == list(COLUMNS)
    # Verify the None fields render as empty strings.
    data = dict(zip(rows[0], rows[1], strict=True))
    assert data["focus_score"] == ""
    assert data["eye_x"] == ""
    assert data["eye_y"] == ""
    assert data["camera"] == ""
    assert data["iso"] == ""


def test_csv_target_is_directory_raises(tmp_path) -> None:
    """Edge case: CSV target path is a directory -> ConfigError (exit 2)."""
    target_dir = tmp_path / "subdir"
    target_dir.mkdir()
    with pytest.raises(ConfigError):
        append_result(_make_result(), target_dir)


def test_csv_parent_missing_raises(tmp_path) -> None:
    """Edge case: parent directory doesn't exist -> ConfigError (exit 2)."""
    target = tmp_path / "nowhere" / "out.csv"
    with pytest.raises(ConfigError):
        append_result(_make_result(), target)
