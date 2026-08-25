"""Spec § 7.2 / criterion 2 — default-mode byte-for-byte parity.

Two consecutive ``birdeye batch --mode full`` runs over the same input
directory must produce identical CSV content (modulo the volatile
``run_id`` / ``run_ts`` columns, which change by construction every
run). The ``score_substrate`` column must be present on every row and
read ``"libraw"``.

This is the regression gate the spec calls "the integration gate": if
adding Mode B to the codebase silently perturbs the default-mode output
on a re-run, we land somewhere we shouldn't.

The existing ``test_mode_b_smoke.py::test_default_mode_emits_libraw_substrate``
only proves the column is filled. This test proves inter-run byte-for-byte
stability — which is what § 7.2 demands.

Patterned on ``tests/integration/test_triage_off_parity.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load
from birdeye.output.csv_writer import BATCH_COLUMNS

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"
# Two files keep the test under a minute on CI. Same subset as
# test_triage_off_parity.py for consistency.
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


# Columns that vary across runs by design.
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


def _run_mode_full(input_dir: Path, workers: int = 2) -> Path:
    cfg, _ = load(
        cli_overrides={
            "mode": "full",
            "workers": workers,
            "output_formats": ("csv",),
            "force": True,
            "strategy": "af-first",
        },
        env={},
    )
    assert cfg.mode == "full"
    rc = batch_mod.run_batch(input_dir, cfg)
    assert rc == 0
    return input_dir / ".birdeye" / "results.csv"


def test_default_mode_csv_has_score_substrate_libraw_column(
    tmp_path: Path, clean_env  # noqa: ARG001
) -> None:
    """Header has ``score_substrate`` and every row reads ``"libraw"``."""
    _stage_inputs(tmp_path)
    csv_path = _run_mode_full(tmp_path)
    rows = _read_rows(csv_path)
    assert len(rows) == len(_NAMES)
    assert "score_substrate" in rows[0]
    assert all(r["score_substrate"] == "libraw" for r in rows)
    # Header order matches the canonical schema.
    header = csv_path.read_text().splitlines()[0]
    assert header == ",".join(BATCH_COLUMNS)


def test_default_mode_parity_across_two_runs(
    tmp_path: Path, clean_env  # noqa: ARG001
) -> None:
    """Two consecutive ``--mode full --force`` runs over the same inputs
    produce identical CSV content (modulo ``run_id`` / ``run_ts``).

    This is the spec's § 7.2 "the integration gate". The
    ``score_substrate`` column appears on every row of both runs and
    reads ``"libraw"`` uniformly — the new column is part of the
    parity-preserved payload, not a volatile field.
    """
    _stage_inputs(tmp_path)
    csv_path = _run_mode_full(tmp_path)
    rows_a = _strip_volatile(_read_rows(csv_path))

    # Re-run with --force; CSV is rewritten from scratch.
    csv_path = _run_mode_full(tmp_path)
    rows_b = _strip_volatile(_read_rows(csv_path))

    assert rows_a == rows_b, (
        "two --mode full runs over the same inputs must produce identical CSV "
        "(modulo run_id / run_ts)"
    )
    # Reinforce the score_substrate invariant explicitly: it survives the
    # stripping (it is not volatile) and reads "libraw" on every row.
    assert all(r["score_substrate"] == "libraw" for r in rows_a)
    assert all(r["score_substrate"] == "libraw" for r in rows_b)
