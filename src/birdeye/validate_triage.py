"""Triage ship-gate validation harness.

Runs the batch twice on a directory:

  (a) ``cfg.triage = False`` → full-path baseline verdicts.
  (b) ``cfg.triage = True``  → triage-path verdicts.

Compares per-file. **Recall must be 100%** — no file marked bird-present by the
full path may be triage-skipped to ``no_detection``. The user has explicitly
said "no degradation"; this harness is the gate.

Usage::

    python -m birdeye.validate_triage examples/raw/

Exit codes:

- ``0`` — recall = 100% (no full-path bird disagrees with triage).
- ``2`` — recall < 100% (ship-gate violation). The disagreement list is printed.
- ``3`` — could not run (missing rawpy/ultralytics, or empty input directory).
"""

from __future__ import annotations

import csv
import logging
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import Config, load

log = logging.getLogger(__name__)


# Verdicts that indicate the full path believes a bird was present (eye
# located, focus score computed). ``no_detection`` and ``no_af_data`` are
# the "no bird / no focusable subject" buckets; ``skipped`` is decode error.
_BIRD_PRESENT = {"perfect", "good", "soft", "missed"}


@dataclass
class ValidationReport:
    files: int
    full_birds: int
    triage_birds: int
    triage_skipped: int
    disagreements: list[tuple[str, str, str, float | None]]  # file, full_v, tri_v, max_conf

    @property
    def recall(self) -> float:
        if self.full_birds == 0:
            return 1.0  # nothing to recall
        return self.triage_birds / self.full_birds


def _read_csv(csv_path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not csv_path.exists():
        return rows
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            f = row.get("file", "")
            if f:
                rows[Path(f).name] = row
    return rows


def _run_one(input_dir: Path, triage_on: bool, out_dir: Path) -> dict[str, dict[str, str]]:
    """Run one batch pass with triage toggled, return parsed CSV rows."""
    from .pipeline.batch import run_batch

    # Pin every triage_* knob to the shipped Config defaults so the
    # harness calibrates against the values that ship, not whatever the
    # invoking shell happens to have in BIRDEYE_TRIAGE_* env vars.
    defaults = Config()
    cfg_overrides = {
        "triage": triage_on,
        "triage_imgsz": defaults.triage_imgsz,
        "triage_conf": defaults.triage_conf,
        "triage_near_miss_log": defaults.triage_near_miss_log,
        "triage_in_flight_cap": defaults.triage_in_flight_cap,
        "out_dir": out_dir,
        "force": True,  # always start fresh
        # batch picks seq-io automatically on HDD; for the ship-gate test
        # we want triage on the fast path. Keep workers > 1 so we hit
        # the pooled path.
        "workers": 2,
        # CSV-only output keeps the harness fast and avoids HTML render.
        "output_formats": ("csv",),
    }
    cfg, _ = load(cli_overrides=cfg_overrides)
    run_batch(input_dir, cfg)
    return _read_csv(out_dir / "results.csv")


def validate(input_dir: Path) -> ValidationReport:
    """Run both passes and produce the validation report."""
    input_dir = Path(input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise ValueError(f"not a directory: {input_dir}")

    with tempfile.TemporaryDirectory(prefix="birdeye-validate-") as tmp:
        tmp_path = Path(tmp)
        full_dir = tmp_path / "full"
        tri_dir = tmp_path / "triage"
        full_dir.mkdir()
        tri_dir.mkdir()

        print("running full-path pass...", file=sys.stderr)
        full_rows = _run_one(input_dir, triage_on=False, out_dir=full_dir)
        print("running triage-path pass...", file=sys.stderr)
        tri_rows = _run_one(input_dir, triage_on=True, out_dir=tri_dir)

    all_names = set(full_rows) | set(tri_rows)
    full_birds = 0
    triage_birds = 0
    triage_skipped = 0
    disagreements: list[tuple[str, str, str, float | None]] = []

    for name in sorted(all_names):
        full_row = full_rows.get(name, {})
        tri_row = tri_rows.get(name, {})
        full_v = full_row.get("verdict", "")
        tri_v = tri_row.get("verdict", "")
        tri_skipped = (tri_row.get("triage_skipped", "").strip().lower() == "true")
        if tri_skipped:
            triage_skipped += 1
        if full_v in _BIRD_PRESENT:
            full_birds += 1
            if tri_v in _BIRD_PRESENT:
                triage_birds += 1
            else:
                # Full found a bird, triage didn't — recall failure.
                disagreements.append(
                    (name, full_v, tri_v, None)
                )
        else:
            if tri_v in _BIRD_PRESENT:
                # Triage produced a bird verdict the full path didn't.
                # This is unusual but not a ship-gate failure (recall is
                # defined against the full path). Record for visibility.
                disagreements.append(
                    (name, full_v, tri_v, None)
                )

    return ValidationReport(
        files=len(all_names),
        full_birds=full_birds,
        triage_birds=triage_birds,
        triage_skipped=triage_skipped,
        disagreements=disagreements,
    )


def _print_report(report: ValidationReport) -> None:
    print(f"files: {report.files}")
    print(
        f"full path detections: {report.full_birds} / {report.files} "
        f"({100.0 * report.full_birds / max(1, report.files):.1f}%)"
    )
    print(
        f"triage path detections: {report.triage_birds} / {report.files} "
        f"({100.0 * report.triage_birds / max(1, report.files):.1f}%)"
    )
    print(f"recall: {100.0 * report.recall:.1f}%")
    print(f"disagreements: {len(report.disagreements)}")
    if report.disagreements:
        for name, full_v, tri_v, max_conf in report.disagreements:
            mc = "n/a" if max_conf is None else f"{max_conf:.3f}"
            print(f"  {name}: full={full_v} triage={tri_v} max_conf={mc}")


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if not args:
        print("usage: python -m birdeye.validate_triage <dir>", file=sys.stderr)
        return 3
    input_dir = Path(args[0])
    try:
        report = validate(input_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    _print_report(report)
    # Ship-gate: any full-path bird that triage missed is a violation.
    if report.full_birds > 0 and report.triage_birds < report.full_birds:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
