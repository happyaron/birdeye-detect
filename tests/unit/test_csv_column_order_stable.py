"""Spec § 6.8 / § 7.19 — ``score_substrate`` is APPENDED to the CSV header.

Existing downstream consumers of ``results.csv`` rely on the documented
column order (criterion 15 from the Phase 2 spec). Adding a new column
must not displace any pre-existing column — the new column lives at
the END so positional readers continue to work.

This test is structural: it locks in (a) the literal column list, and
(b) the relative position of ``score_substrate`` against the other
columns. If a future change inserts a column in the middle, this test
fires.
"""

from __future__ import annotations

import csv
from pathlib import Path


def test_batch_columns_constant_has_substrate_last() -> None:
    """The module-level ``BATCH_COLUMNS`` ends with ``score_substrate``."""
    from birdeye.output.csv_writer import BATCH_COLUMNS

    assert BATCH_COLUMNS[-1] == "score_substrate", BATCH_COLUMNS
    # ``triage_skipped`` (the prior addition) is the penultimate
    # column — same precedent of appending, never inserting.
    assert BATCH_COLUMNS[-2] == "triage_skipped", BATCH_COLUMNS

    # All "classic" columns appear before the two append-only entries
    # at their pre-Mode-B positions. We pin the full ordering so any
    # future spec that wants to reorder has to update this test
    # alongside the schema.
    expected = (
        "file",
        "mtime",
        "size",
        "verdict",
        "focus_score",
        "confidence",
        "eye_x",
        "eye_y",
        "af_source",
        "sharpness_eye",
        "sharpness_surround",
        "sharpness_global_p95",
        "detection_bbox",
        "detection_confidence",
        "camera",
        "lens",
        "aperture",
        "shutter",
        "iso",
        "suggestions",
        "run_id",
        "run_ts",
        "triage_skipped",
        "score_substrate",
    )
    assert BATCH_COLUMNS == expected


def test_written_csv_header_matches_module_constant(tmp_path: Path) -> None:
    """Whatever the CSV writer actually emits must agree with the constant."""
    from birdeye.core.result import FocusResult
    from birdeye.output.csv_writer import BATCH_COLUMNS, append_batch_row

    csv_path = tmp_path / "results.csv"
    r = FocusResult(
        file="a.cr3", verdict="good", focus_score=0.7, confidence="medium",
        eye_location=None, af_source="canon",
        sharpness_eye=None, sharpness_surround=None,
        sharpness_global_p95=None, tenengrad_eye=None,
        camera=None, lens=None, aperture=None, shutter=None, iso=None,
        score_substrate="preview",
    )
    append_batch_row(r, csv_path, mtime=0, size=0, run_id="x", run_ts="y")

    with open(csv_path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = tuple(rows[0])
    assert header == BATCH_COLUMNS
    # And the per-row last cell carries the substrate.
    assert rows[1][-1] == "preview"


def test_csv_column_order_same_across_modes(tmp_path: Path) -> None:
    """A row written with substrate='libraw' and a row written with
    substrate='preview' produce headers in identical column order — the
    schema is mode-agnostic; only the substrate cell changes."""
    from birdeye.core.result import FocusResult
    from birdeye.output.csv_writer import append_batch_row

    def _make(substrate: str) -> FocusResult:
        return FocusResult(
            file="x.cr3", verdict="good", focus_score=0.7, confidence="medium",
            eye_location=None, af_source="canon",
            sharpness_eye=None, sharpness_surround=None,
            sharpness_global_p95=None, tenengrad_eye=None,
            camera=None, lens=None, aperture=None, shutter=None, iso=None,
            score_substrate=substrate,  # type: ignore[arg-type]
        )

    libraw_csv = tmp_path / "libraw.csv"
    preview_csv = tmp_path / "preview.csv"
    append_batch_row(_make("libraw"), libraw_csv, 0, 0, "r", "t")
    append_batch_row(_make("preview"), preview_csv, 0, 0, "r", "t")

    def _header(p: Path) -> list[str]:
        with open(p, newline="") as fh:
            return next(csv.reader(fh))

    assert _header(libraw_csv) == _header(preview_csv)
