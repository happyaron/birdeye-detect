"""Spec § 7.10, § 7.15: mode/fast CLI plumbing + config precedence + mutex."""

from __future__ import annotations

import pytest

from birdeye.config import Config, load
from birdeye.errors import ConfigError


def test_mode_default_is_full() -> None:
    cfg, _ = load(cli_overrides={}, env={})
    assert cfg.mode == "full"


def test_cli_overrides_env_overrides_default() -> None:
    cfg, prov = load(
        cli_overrides={"mode": "fast"}, env={"BIRDEYE_MODE": "full"}
    )
    assert cfg.mode == "fast"
    assert prov["mode"] == "cli"


def test_env_takes_effect_when_cli_unset() -> None:
    cfg, prov = load(cli_overrides={}, env={"BIRDEYE_MODE": "fast"})
    assert cfg.mode == "fast"
    assert prov["mode"] == "env"


def test_unknown_mode_value_raises() -> None:
    with pytest.raises(ConfigError):
        load(cli_overrides={"mode": "bogus"}, env={})


def test_fast_plus_triage_mutex() -> None:
    """Spec § 4.1: --triage and --mode fast are mutually exclusive."""
    with pytest.raises(ConfigError) as exc_info:
        load(cli_overrides={"mode": "fast", "triage": True}, env={})
    assert "triage" in str(exc_info.value).lower()
    assert "fast" in str(exc_info.value).lower()


def test_mode_b_tuning_knobs_validate() -> None:
    # Below the floor: rejected.
    with pytest.raises(ConfigError):
        load(cli_overrides={"mode_b_head_read_bytes": 1024}, env={})
    with pytest.raises(ConfigError):
        load(cli_overrides={"mode_b_preview_max_bytes": 1024}, env={})
    # At the floor: accepted.
    cfg, _ = load(
        cli_overrides={
            "mode_b_head_read_bytes": 65536,
            "mode_b_preview_max_bytes": 1048576,
        },
        env={},
    )
    assert cfg.mode_b_head_read_bytes == 65536
    assert cfg.mode_b_preview_max_bytes == 1048576


def test_dataclass_defaults_present() -> None:
    cfg = Config()
    assert cfg.mode == "full"
    assert cfg.mode_b_head_read_bytes == 262144
    assert cfg.mode_b_preview_max_bytes == 16 * 1024 * 1024


def test_score_substrate_default_libraw() -> None:
    """Spec § 3 / § 6.7: FocusResult defaults to ``score_substrate='libraw'``.

    Reviewer: there must be exactly two assignment sites — the dataclass
    default (this test pins it) and the Mode B success path (covered by
    the batch test).
    """
    from birdeye.core.result import FocusResult

    r = FocusResult(
        file="x", verdict="no_detection", focus_score=None, confidence="low",
        eye_location=None, af_source="unknown",
        sharpness_eye=None, sharpness_surround=None,
        sharpness_global_p95=None, tenengrad_eye=None,
        camera=None, lens=None, aperture=None, shutter=None, iso=None,
    )
    assert r.score_substrate == "libraw"
