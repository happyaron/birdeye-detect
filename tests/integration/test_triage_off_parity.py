"""Spec § 6.2 — ``--no-triage`` parity vs. baseline.

Run a batch with triage off; capture a baseline. Run it again (after
``--force``) with triage still off; assert the second run's CSV equals
the first byte-for-byte (after stripping the run-id/timestamp columns,
which change every run by construction).

The intent: with triage off the new code path is structurally
equivalent to today's pipeline — the only new artifact is a
``triage_skipped`` column whose value is always ``false``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load
from birdeye.output.csv_writer import BATCH_COLUMNS

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"
# Two files keep the test under a minute on CI.
_NAMES = ["4L3A0006.CR3", "4L3A0250.CR3"]


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    if not _EXAMPLES_DIR.is_dir():
        return False
    return all((_EXAMPLES_DIR / n).exists() for n in _NAMES)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example CR3s / rawpy / pyexiftool / PIL not available",
    ),
]


# Columns that are expected to vary across runs even on identical input.
_VOLATILE_COLUMNS = {"run_id", "run_ts"}


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with open(csv_path) as fh:
        return list(csv.DictReader(fh))


def _strip_volatile(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop run-volatile columns and sort by file.

    CSV rows are emitted in *completion* order, not cursor order (see
    ``.claude/specs/phase2.md`` § Submission order — "results are written
    in completion order (no extra sort buffer)"). Comparing two runs
    positionally is therefore a race; parity is a per-file property.
    """
    return sorted(
        (
            {k: v for k, v in r.items() if k not in _VOLATILE_COLUMNS}
            for r in rows
        ),
        key=lambda r: r["file"],
    )


def _stage_inputs(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for n in _NAMES:
        src = _EXAMPLES_DIR / n
        dst = target_dir / n
        dst.write_bytes(src.read_bytes())


def _run_no_triage(input_dir: Path) -> Path:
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
    rc = batch_mod.run_batch(input_dir, cfg)
    assert rc == 0
    return input_dir / ".birdeye" / "results.csv"


def test_no_triage_csv_has_triage_skipped_column_all_false(
    tmp_path: Path, clean_env  # noqa: ARG001
) -> None:
    _stage_inputs(tmp_path)
    csv_path = _run_no_triage(tmp_path)
    rows = _read_rows(csv_path)
    assert len(rows) == len(_NAMES)
    # New column present and uniformly false.
    assert "triage_skipped" in rows[0]
    assert all(r["triage_skipped"].lower() == "false" for r in rows)
    # Header order matches the documented schema (triage_skipped at end).
    header = csv_path.read_text().splitlines()[0]
    assert header == ",".join(BATCH_COLUMNS)


def test_no_triage_parity_across_two_runs(
    tmp_path: Path, clean_env  # noqa: ARG001
) -> None:
    """Two consecutive ``--no-triage --force`` runs produce identical
    CSV content (modulo run_id / run_ts)."""
    _stage_inputs(tmp_path)
    csv_path = _run_no_triage(tmp_path)
    rows_a = _strip_volatile(_read_rows(csv_path))

    # Force re-run; with --force the CSV is rewritten from scratch.
    csv_path = _run_no_triage(tmp_path)
    rows_b = _strip_volatile(_read_rows(csv_path))

    assert rows_a == rows_b, (
        "two --no-triage runs over the same inputs must produce identical CSV"
    )
