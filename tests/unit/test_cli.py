"""End-to-end CLI tests using `typer.testing.CliRunner`.

Acceptance criteria covered:
- 12 `config show` prints provenance (key, value, source)
- 13 `--af-trust cross-check` degrades with a note
- 16 Pretty output is the default
- 17 Unsupported strategy is rejected (exit 2)
- 18 Missing exiftool surfaces clean error (exit 4)
- 19 Corrupt RAW surfaces clean error (exit 3)
- 11 (sanity) CLI -> env -> file -> default precedence in config show

Edge cases:
- --out without --output csv -> exit 2
- --output csv without --out -> exit 2
- File does not exist -> exit 2
- CSV directory target -> exit 2
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import birdeye.cli as cli_mod
from birdeye.af.types import AFPoint
from birdeye.core.result import FocusResult
from birdeye.errors import ExifToolMissingError, RawDecodeError


def _runner() -> CliRunner:
    # Newer click captures stderr into `result.stderr` automatically; the old
    # `mix_stderr=False` knob is gone.
    return CliRunner()


def _fake_perfect_result(file_path: Path) -> FocusResult:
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
        notes=[],
    )


def _patch_check(monkeypatch, fake_result_factory) -> None:
    """Patch `birdeye.cli.check_focus` to call `fake_result_factory(path)`."""

    def _check(path: Path, _cfg):
        return fake_result_factory(path)

    monkeypatch.setattr(cli_mod, "check_focus", _check)


# -- criterion 16 -----------------------------------------------------------

def test_pretty_output_is_default(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    result = runner.invoke(cli_mod.app, ["check", str(file_path)])

    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    # Pretty renderer writes a human-readable block to stdout.
    assert "verdict" in result.stdout
    assert "perfect" in result.stdout
    # No CSV file should have been written.
    csvs = list(tmp_path.glob("*.csv"))
    assert csvs == []


# -- criterion 17 -----------------------------------------------------------

def test_unsupported_strategy_exits_with_code_2(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app, ["check", str(file_path), "--strategy", "magic-wand"]
    )
    assert result.exit_code == 2, (result.exit_code, result.stdout, result.stderr)
    combined = (result.stdout + result.stderr).lower()
    assert "magic-wand" in combined


# -- criterion 18 -----------------------------------------------------------

def test_missing_exiftool_exits_with_code_4(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    def _raise(_path, _cfg):
        raise ExifToolMissingError("system 'exiftool' binary not found on PATH")

    monkeypatch.setattr(cli_mod, "check_focus", _raise)

    runner = _runner()
    result = runner.invoke(cli_mod.app, ["check", str(file_path)])
    assert result.exit_code == 4, (result.exit_code, result.stdout, result.stderr)
    assert "exiftool" in (result.stdout + result.stderr).lower()


# -- criterion 19 -----------------------------------------------------------

def test_corrupt_raw_exits_with_code_3(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    def _raise(_path, _cfg):
        raise RawDecodeError(f"could not decode RAW {file_path}: libraw boom")

    monkeypatch.setattr(cli_mod, "check_focus", _raise)

    runner = _runner()
    result = runner.invoke(cli_mod.app, ["check", str(file_path)])
    assert result.exit_code == 3, (result.exit_code, result.stdout, result.stderr)
    combined = (result.stdout + result.stderr).lower()
    assert "could not decode" in combined or "decode" in combined
    assert str(file_path) in (result.stdout + result.stderr)


# -- criterion 13 -----------------------------------------------------------

def _fake_perfect_with_degrade_note(file_path: Path) -> FocusResult:
    """Same as ``_fake_perfect_result`` but with the degrade note attached,
    matching what real ``check_focus`` returns when ``af_trust=cross-check``."""
    r = _fake_perfect_result(file_path)
    r.notes = list(r.notes) + [
        "af_trust=cross-check requested; degraded to trust "
        "(no detector in phase 1)"
    ]
    return r


def test_af_trust_cross_check_degrades_with_note(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    _patch_check(monkeypatch, _fake_perfect_with_degrade_note)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        ["check", str(file_path), "--af-trust", "cross-check"],
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    combined = result.stdout + result.stderr
    assert "degraded to trust" in combined.lower()
    # Issue 3: must appear exactly once across stdout+stderr.
    assert combined.lower().count("degraded to trust") == 1, combined


def test_config_show_with_cross_check_emits_degrade_note(monkeypatch) -> None:
    """Criterion 13 second clause: `config show` also flags the degrade."""
    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        ["config", "show", "--af-trust", "cross-check"],
        env={},
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    assert "degraded to trust" in (result.stdout + result.stderr).lower()


# -- criterion 12 -----------------------------------------------------------

def test_config_show_prints_provenance_table(tmp_path, monkeypatch) -> None:
    """`config show` prints a row per config key with columns key/value/source.
    Output is deterministic (keys sorted alphabetically)."""
    runner = _runner()
    # Use a real config file so we can verify the 'file' provenance appears.
    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text("crop_radius = 96\n", encoding="utf-8")
    # Wipe env so file actually wins.
    monkeypatch.delenv("BIRDEYE_CROP_RADIUS", raising=False)

    result = runner.invoke(
        cli_mod.app, ["config", "show", "--config", str(cfg_path)], env={}
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    out = result.stdout
    # Header.
    assert "key" in out and "value" in out and "source" in out
    # Each known config field should appear.
    for key in ["crop_radius", "surround_inner", "surround_outer", "af_trust",
                "strategy", "output", "out", "threshold_perfect",
                "threshold_good", "threshold_soft",
                "device", "model", "imgsz", "conf"]:
        assert key in out, f"{key!r} missing from output:\n{out}"
    # crop_radius should be tagged 'file'.
    matching = [line for line in out.splitlines() if line.startswith("crop_radius")]
    assert matching, f"no crop_radius row in:\n{out}"
    assert "file" in matching[0]


def test_config_show_keys_sorted(tmp_path, monkeypatch) -> None:
    runner = _runner()
    monkeypatch.delenv("BIRDEYE_CROP_RADIUS", raising=False)
    cfg_path = tmp_path / "absent.toml"
    result = runner.invoke(
        cli_mod.app, ["config", "show", "--config", str(cfg_path)], env={}
    )
    assert result.exit_code == 0
    # Pull the leading-keyword of each row that begins with a recognized field.
    fields = []
    known = {"af_trust", "conf", "crop_radius", "device", "imgsz", "model",
             "out", "output", "search_radius", "strategy",
             "surround_inner", "surround_outer", "threshold_good",
             "threshold_perfect", "threshold_soft"}
    for line in result.stdout.splitlines():
        first = line.split()[0] if line.split() else ""
        if first in known:
            fields.append(first)
    assert fields == sorted(fields), fields


# -- edge cases ------------------------------------------------------------

def test_out_without_output_csv_exits_with_code_2(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        ["check", str(file_path), "--out", str(tmp_path / "out.csv")],
    )
    assert result.exit_code == 2, (result.exit_code, result.stdout, result.stderr)
    assert "--out requires --output csv" in (result.stdout + result.stderr)


def test_output_csv_without_out_exits_with_code_2(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app, ["check", str(file_path), "--output", "csv"]
    )
    assert result.exit_code == 2, (result.exit_code, result.stdout, result.stderr)
    assert "--output csv requires --out" in (result.stdout + result.stderr)


def test_missing_file_exits_with_code_2(tmp_path, monkeypatch) -> None:
    runner = _runner()
    result = runner.invoke(
        cli_mod.app, ["check", str(tmp_path / "does-not-exist.cr3")]
    )
    assert result.exit_code == 2, (result.exit_code, result.stdout, result.stderr)
    assert "does not exist" in (result.stdout + result.stderr).lower()


def test_csv_target_directory_exits_with_code_2(tmp_path, monkeypatch) -> None:
    """Edge case: --out points at a directory -> exit 2."""
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")
    target = tmp_path / "outdir"
    target.mkdir()

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        [
            "check",
            str(file_path),
            "--output",
            "csv",
            "--out",
            str(target),
        ],
    )
    assert result.exit_code == 2, (result.exit_code, result.stdout, result.stderr)
    assert "directory" in (result.stdout + result.stderr).lower()


def test_csv_run_writes_two_lines_header_plus_data(tmp_path, monkeypatch) -> None:
    """Criterion 14 via the CLI: first run -> two lines (header + row)."""
    file_path = tmp_path / "a.cr3"
    file_path.write_bytes(b"x")
    out_csv = tmp_path / "results.csv"

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    result = runner.invoke(
        cli_mod.app,
        ["check", str(file_path), "--output", "csv", "--out", str(out_csv)],
    )
    assert result.exit_code == 0, (result.exit_code, result.stdout, result.stderr)
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2, lines
    assert lines[0].startswith("file,verdict,focus_score,confidence,")


def test_csv_two_runs_appends_without_duplicating_header(tmp_path, monkeypatch) -> None:
    """Criterion 14 second clause via the CLI."""
    out_csv = tmp_path / "results.csv"

    _patch_check(monkeypatch, _fake_perfect_result)

    runner = _runner()
    for name in ("a.cr3", "b.cr3"):
        p = tmp_path / name
        p.write_bytes(b"x")
        result = runner.invoke(
            cli_mod.app,
            ["check", str(p), "--output", "csv", "--out", str(out_csv)],
        )
        assert result.exit_code == 0, result.stderr

    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, lines
    assert lines[0].startswith("file,")
    # Neither data row should start with the header.
    assert not lines[1].startswith("file,verdict,focus_score,")
    assert not lines[2].startswith("file,verdict,focus_score,")
