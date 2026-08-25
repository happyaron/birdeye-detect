"""Spec § 6.13 — CLI > env > TOML precedence for triage / triage_conf.

Pure unit test against ``birdeye.config.load`` — no batch, no I/O, no
ML dependencies needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from birdeye.config import load


def _write_toml(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


def test_triage_cli_overrides_env_and_file(tmp_path: Path, clean_env) -> None:  # noqa: ARG001
    toml = _write_toml(
        tmp_path / "c.toml",
        "triage = false\ntriage_conf = 0.20\n",
    )
    env = {"BIRDEYE_TRIAGE": "true", "BIRDEYE_TRIAGE_CONF": "0.30"}
    cli = {"triage": False, "triage_conf": 0.40}
    cfg, prov = load(cli_overrides=cli, config_path=toml, env=env)
    assert cfg.triage is False
    assert cfg.triage_conf == 0.40
    assert prov["triage"] == "cli"
    assert prov["triage_conf"] == "cli"


def test_triage_env_overrides_file_when_no_cli(tmp_path: Path, clean_env) -> None:  # noqa: ARG001
    toml = _write_toml(
        tmp_path / "c.toml",
        "triage = false\ntriage_conf = 0.20\n",
    )
    env = {"BIRDEYE_TRIAGE": "true", "BIRDEYE_TRIAGE_CONF": "0.30"}
    cfg, prov = load(cli_overrides={}, config_path=toml, env=env)
    assert cfg.triage is True
    assert cfg.triage_conf == 0.30
    assert prov["triage"] == "env"
    assert prov["triage_conf"] == "env"


def test_triage_file_used_when_no_env_no_cli(tmp_path: Path, clean_env) -> None:  # noqa: ARG001
    toml = _write_toml(
        tmp_path / "c.toml",
        "triage = true\ntriage_conf = 0.20\n",
    )
    cfg, prov = load(cli_overrides={}, config_path=toml, env={})
    assert cfg.triage is True
    assert cfg.triage_conf == 0.20
    assert prov["triage"] == "file"
    assert prov["triage_conf"] == "file"


def test_triage_default_when_nothing_set(tmp_path: Path, clean_env) -> None:  # noqa: ARG001
    # Use a missing TOML path so file source is empty.
    missing = tmp_path / "missing.toml"
    cfg, prov = load(cli_overrides={}, config_path=missing, env={})
    assert cfg.triage is False
    # Coder lowered default from spec-stated 0.10 to 0.05 (see config.py).
    assert cfg.triage_conf == pytest.approx(0.05)
    assert prov["triage"] == "default"
    assert prov["triage_conf"] == "default"


def test_triage_no_cli_yields_cli_false(tmp_path: Path, clean_env) -> None:  # noqa: ARG001
    """--no-triage on the CLI surface maps to ``cli_overrides['triage']=False``
    (typer's bool flag pair). Verify the precedence test setup above is
    exercising the real CLI semantics.
    """
    toml = _write_toml(tmp_path / "c.toml", "triage = true\n")
    env = {"BIRDEYE_TRIAGE": "true"}
    cfg, prov = load(
        cli_overrides={"triage": False}, config_path=toml, env=env,
    )
    assert cfg.triage is False
    assert prov["triage"] == "cli"
