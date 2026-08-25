"""Mode B ship-gate validation harness.

Runs the batch twice on a directory:

  (a) ``cfg.mode = "full"`` → full-path baseline verdicts (libraw substrate).
  (b) ``cfg.mode = "fast"`` → Mode B verdicts (preview substrate).

Compares per-file. **Recall must be 100%** — no file marked bird-present
by the full path may be ``no_detection`` in Mode B. The user has
explicitly said "no degradation"; this harness is the gate.

Usage::

    python -m birdeye.validate_fast examples/raw/

Exit codes:

- ``0`` — no bird-present files were missed by Mode B.
- ``2`` — ship-gate violation: at least one file went from bird-present
  in (a) to ``no_detection`` in (b). Disagreement list is printed.
- ``3`` — could not run (empty input directory, etc.).
"""

from __future__ import annotations

import csv
import logging
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config, load

log = logging.getLogger(__name__)

_BIRD_PRESENT = {"perfect", "good", "soft", "missed"}


@dataclass
class ValidationReport:
    files: int
    full_birds: int
    fast_birds: int
    substrate_distribution: dict[str, int]
    verdict_agreements: int
    verdict_disagreements: list[tuple[str, str, str, float | None, float | None]]
    score_deltas: list[float]
    ship_gate_violations: list[tuple[str, str, str]]  # file, full_v, fast_v
    full_wall_s: float
    fast_wall_s: float

    @property
    def recall(self) -> float:
        if self.full_birds == 0:
            return 1.0
        return self.fast_birds / self.full_birds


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


def _run_one(input_dir: Path, mode: str, out_dir: Path) -> tuple[dict[str, dict[str, str]], float]:
    """Run one batch pass with the given mode; return rows + wall time."""
    from .pipeline.batch import run_batch

    defaults = Config()
    cfg_overrides = {
        "mode": mode,
        "mode_b_head_read_bytes": defaults.mode_b_head_read_bytes,
        "mode_b_preview_max_bytes": defaults.mode_b_preview_max_bytes,
        "triage": False,
        "out_dir": out_dir,
        "force": True,
        "workers": 2,
        "output_formats": ("csv",),
    }
    cfg, _ = load(cli_overrides=cfg_overrides)
    t0 = time.perf_counter()
    run_batch(input_dir, cfg)
    wall = time.perf_counter() - t0
    return _read_csv(out_dir / "results.csv"), wall


def _parse_float(v: str) -> float | None:
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def validate(input_dir: Path) -> ValidationReport:
    """Run both passes and produce the validation report."""
    input_dir = Path(input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise ValueError(f"not a directory: {input_dir}")

    with tempfile.TemporaryDirectory(prefix="birdeye-validate-fast-") as tmp:
        tmp_path = Path(tmp)
        full_dir = tmp_path / "full"
        fast_dir = tmp_path / "fast"
        full_dir.mkdir()
        fast_dir.mkdir()

        print("running full-mode pass...", file=sys.stderr)
        full_rows, full_wall = _run_one(input_dir, "full", full_dir)
        print("running fast-mode pass...", file=sys.stderr)
        fast_rows, fast_wall = _run_one(input_dir, "fast", fast_dir)

    all_names = sorted(set(full_rows) | set(fast_rows))
    full_birds = 0
    fast_birds = 0
    substrate_distribution: dict[str, int] = {}
    verdict_agreements = 0
    verdict_disagreements: list[tuple[str, str, str, float | None, float | None]] = []
    score_deltas: list[float] = []
    ship_gate_violations: list[tuple[str, str, str]] = []

    for name in all_names:
        full_row = full_rows.get(name, {})
        fast_row = fast_rows.get(name, {})
        full_v = full_row.get("verdict", "")
        fast_v = fast_row.get("verdict", "")
        sub = fast_row.get("score_substrate", "").strip().lower()
        if sub:
            substrate_distribution[sub] = substrate_distribution.get(sub, 0) + 1
        if full_v in _BIRD_PRESENT:
            full_birds += 1
            if fast_v in _BIRD_PRESENT:
                fast_birds += 1
                if full_v != fast_v:
                    sa = _parse_float(full_row.get("focus_score", ""))
                    sb = _parse_float(fast_row.get("focus_score", ""))
                    verdict_disagreements.append((name, full_v, fast_v, sa, sb))
                else:
                    verdict_agreements += 1
            else:
                ship_gate_violations.append((name, full_v, fast_v))
        else:
            if fast_v in _BIRD_PRESENT:
                # Mode B found a bird the full path didn't. Not a ship-gate
                # violation (recall is defined against the full path).
                sa = _parse_float(full_row.get("focus_score", ""))
                sb = _parse_float(fast_row.get("focus_score", ""))
                verdict_disagreements.append((name, full_v, fast_v, sa, sb))
            elif full_v == fast_v:
                verdict_agreements += 1

        sa = _parse_float(full_row.get("focus_score", ""))
        sb = _parse_float(fast_row.get("focus_score", ""))
        if sa is not None and sb is not None:
            score_deltas.append(abs(sa - sb))

    return ValidationReport(
        files=len(all_names),
        full_birds=full_birds,
        fast_birds=fast_birds,
        substrate_distribution=substrate_distribution,
        verdict_agreements=verdict_agreements,
        verdict_disagreements=verdict_disagreements,
        score_deltas=score_deltas,
        ship_gate_violations=ship_gate_violations,
        full_wall_s=full_wall,
        fast_wall_s=fast_wall,
    )


def _print_report(report: ValidationReport) -> None:
    print(f"files: {report.files}")
    if report.substrate_distribution:
        breakdown = ", ".join(
            f"{c} substrate={s}"
            for s, c in sorted(report.substrate_distribution.items())
        )
        print(f"mode_b breakdown: {breakdown}")
    print(
        f"full-mode bird detections: {report.full_birds} / {report.files} "
        f"({100.0 * report.full_birds / max(1, report.files):.1f}%)"
    )
    print(
        f"mode_b bird detections: {report.fast_birds} / {report.files} "
        f"({100.0 * report.fast_birds / max(1, report.files):.1f}%)"
    )
    print(f"recall: {100.0 * report.recall:.1f}%")
    if report.score_deltas:
        ds = sorted(report.score_deltas)
        def q(p: float) -> float:
            if not ds:
                return 0.0
            i = max(0, min(len(ds) - 1, int(round(p * (len(ds) - 1)))))
            return ds[i]
        print(
            f"focus_score |delta| distribution: "
            f"p50={q(0.5):.3f}  p90={q(0.9):.3f}  max={ds[-1]:.3f}"
        )
    print(
        f"verdict agreement: {report.verdict_agreements} / {report.files} "
        f"({100.0 * report.verdict_agreements / max(1, report.files):.1f}%)"
    )
    if report.verdict_disagreements:
        print("  disagreements (verdict_full -> verdict_b):")
        for name, full_v, fast_v, sa, sb in report.verdict_disagreements:
            sa_s = "n/a" if sa is None else f"{sa:.2f}"
            sb_s = "n/a" if sb is None else f"{sb:.2f}"
            print(
                f"    {name}: {full_v} -> {fast_v}   "
                f"(focus_score {sa_s} -> {sb_s})"
            )
    print(
        f"wall time: full={report.full_wall_s:.1f}s  fast={report.fast_wall_s:.1f}s"
    )
    if report.ship_gate_violations:
        print(f"SHIP GATE: FAILED ({len(report.ship_gate_violations)} regressions)")
        for name, full_v, fast_v in report.ship_gate_violations:
            print(f"  {name}: {full_v} -> {fast_v}")
    else:
        print("SHIP GATE: PASSED (no bird-present files were missed by Mode B)")


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if not args:
        print("usage: python -m birdeye.validate_fast <dir>", file=sys.stderr)
        return 3
    input_dir = Path(args[0])
    try:
        report = validate(input_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    _print_report(report)
    if report.ship_gate_violations:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
