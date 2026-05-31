"""Issue 3 regression test — degraded-to-trust note must appear exactly once.

Iteration 1 emitted the note in two places (CLI pre-call stderr echo +
``result.notes`` rendered by the pretty renderer), so pretty mode printed it
twice. Existing tests only checked ``>= 1`` occurrence and missed the dup.
"""

from __future__ import annotations

from pathlib import Path

import birdeye.cli as cli_mod
from birdeye.core.result import FocusResult
from typer.testing import CliRunner


def _runner() -> CliRunner:
    return CliRunner()


def _fake_result_with_degrade_note(file_path: Path) -> FocusResult:
    """Fake result mimicking what `check_focus` returns when
    ``af_trust=cross-check`` is set."""
    return FocusResult(
        file=str(file_path.resolve()),
        verdict="perfect",
        focus_score=0.91,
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
        notes=[
            "af_trust=cross-check requested; degraded to trust "
            "(no detector in phase 1)"
        ],
    )


def _patch_check(monkeypatch) -> None:
    def _check(path: Path, _cfg):
        return _fake_result_with_degrade_note(path)

    monkeypatch.setattr(cli_mod, "check_focus", _check)


def test_degrade_note_appears_exactly_once_in_pretty_mode(tmp_path, monkeypatch) -> None:
    """Pretty mode: the note must appear exactly once in combined output."""
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")
    _patch_check(monkeypatch)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        ["check", str(file_path), "--af-trust", "cross-check"],
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    combined = (result.stdout + result.stderr).lower()
    occurrences = combined.count("degraded to trust")
    assert occurrences == 1, (
        f"expected exactly one 'degraded to trust' but got {occurrences}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )


def test_degrade_note_appears_exactly_once_in_csv_mode(tmp_path, monkeypatch) -> None:
    """CSV mode: the CLI re-echoes notes to stderr — must be one line only."""
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")
    out_csv = tmp_path / "results.csv"
    _patch_check(monkeypatch)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        [
            "check",
            str(file_path),
            "--af-trust",
            "cross-check",
            "--output",
            "csv",
            "--out",
            str(out_csv),
        ],
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    combined = (result.stdout + result.stderr).lower()
    occurrences = combined.count("degraded to trust")
    assert occurrences == 1, (
        f"expected exactly one 'degraded to trust' but got {occurrences}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )


def test_config_show_still_emits_degrade_note(monkeypatch) -> None:
    """`config show --af-trust cross-check` keeps its own stderr note since
    it has no FocusResult to attach to."""
    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        ["config", "show", "--af-trust", "cross-check"],
        env={},
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    combined = (result.stdout + result.stderr).lower()
    assert "degraded to trust" in combined
    # And only once.
    assert combined.count("degraded to trust") == 1
