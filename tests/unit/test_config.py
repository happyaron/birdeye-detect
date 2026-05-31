"""Tests for `birdeye.config`.

Acceptance criteria covered:
- 11 Precedence CLI > env > file > default (with provenance)
- 12 `birdeye config show` provenance table — the rendering side lives in
       test_cli.py; this file only tests the underlying load() that drives it.

Edge cases covered:
- Malformed TOML -> ConfigError (mapped to exit code 2 by the CLI).
- Unknown keys in TOML -> ignored with a single WARNING log line.
- surround_outer <= surround_inner -> ConfigError.
- threshold ordering soft < good < perfect.
"""

from __future__ import annotations

import logging

import pytest

from birdeye.config import Config, load
from birdeye.errors import ConfigError


# -- criterion 11: precedence CLI > env > file > default -------------------

def _write_toml(tmp_path, body: str):
    p = tmp_path / "config.toml"
    p.write_text(body, encoding="utf-8")
    return p


def test_precedence_cli_wins(tmp_path) -> None:
    cfg_path = _write_toml(tmp_path, "crop_radius = 80\n")
    env = {"BIRDEYE_CROP_RADIUS": "96"}
    cfg, prov = load(
        cli_overrides={"crop_radius": 128},
        config_path=cfg_path,
        env=env,
    )
    assert cfg.crop_radius == 128
    assert prov["crop_radius"] == "cli"


def test_precedence_env_wins_when_no_cli(tmp_path) -> None:
    cfg_path = _write_toml(tmp_path, "crop_radius = 80\n")
    env = {"BIRDEYE_CROP_RADIUS": "96"}
    cfg, prov = load(cli_overrides={}, config_path=cfg_path, env=env)
    assert cfg.crop_radius == 96
    assert prov["crop_radius"] == "env"


def test_precedence_file_wins_when_no_cli_or_env(tmp_path) -> None:
    cfg_path = _write_toml(tmp_path, "crop_radius = 80\n")
    cfg, prov = load(cli_overrides={}, config_path=cfg_path, env={})
    assert cfg.crop_radius == 80
    assert prov["crop_radius"] == "file"


def test_precedence_default_when_nothing_else(tmp_path) -> None:
    cfg_path = tmp_path / "absent.toml"
    cfg, prov = load(cli_overrides={}, config_path=cfg_path, env={})
    assert cfg.crop_radius == 64
    assert prov["crop_radius"] == "default"


# -- criterion 12: provenance is keyed by every Config field ---------------

def test_provenance_covers_every_field() -> None:
    """`config show` sorts keys alphabetically; the underlying provenance
    map must therefore have an entry for every Config field."""
    cfg, prov = load(cli_overrides={}, config_path=None, env={})
    expected_fields = {f for f in Config.__dataclass_fields__}
    assert set(prov) == expected_fields


# -- edge cases ------------------------------------------------------------

def test_malformed_toml_raises_configerror(tmp_path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("not = valid = toml\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load(cli_overrides={}, config_path=bad, env={})
    assert "malformed" in str(exc.value).lower() or "toml" in str(exc.value).lower()


def test_unknown_keys_warn_but_do_not_error(tmp_path, caplog) -> None:
    """An unknown key (e.g. `batch_workers`) must produce a WARNING line but
    not raise — phase 1 ignores it."""
    cfg_path = _write_toml(tmp_path, "batch_workers = 8\ncrop_radius = 96\n")
    with caplog.at_level(logging.WARNING, logger="birdeye.config"):
        cfg, _ = load(cli_overrides={}, config_path=cfg_path, env={})
    assert cfg.crop_radius == 96
    # The warning should mention the unknown key.
    msgs = " ".join(rec.getMessage() for rec in caplog.records)
    assert "batch_workers" in msgs


def test_negative_crop_radius_rejected(tmp_path) -> None:
    cfg_path = _write_toml(tmp_path, "crop_radius = -5\n")
    with pytest.raises(ConfigError):
        load(cli_overrides={}, config_path=cfg_path, env={})


def test_unsupported_strategy_rejected_at_load() -> None:
    with pytest.raises(ConfigError):
        load(cli_overrides={"strategy": "magic-wand"}, config_path=None, env={})


def test_surround_outer_must_exceed_inner(tmp_path) -> None:
    cfg_path = _write_toml(
        tmp_path,
        "surround_inner = 192\nsurround_outer = 96\n",
    )
    with pytest.raises(ConfigError):
        load(cli_overrides={}, config_path=cfg_path, env={})


def test_threshold_ordering_enforced() -> None:
    """soft < good < perfect; reversed values must fail."""
    with pytest.raises(ConfigError):
        load(
            cli_overrides={
                "threshold_soft": 0.9,
                "threshold_good": 0.5,
                "threshold_perfect": 0.3,
            },
            config_path=None,
            env={},
        )


def test_threshold_out_of_range_rejected() -> None:
    with pytest.raises(ConfigError):
        load(cli_overrides={"threshold_perfect": 1.5}, config_path=None, env={})
