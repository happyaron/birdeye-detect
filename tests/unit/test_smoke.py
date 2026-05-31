"""Smoke tests written by the coder to verify imports and basic shape.

The comprehensive 25-criterion suite is the test-engineer's job; these only
exist so iteration 1 catches import errors / typos early.
"""

from __future__ import annotations

import numpy as np

from birdeye import __version__
from birdeye.config import Config, load
from birdeye.core.verdict import (
    classify_confidence,
    classify_verdict,
    focus_score,
)
from birdeye.metrics.sharpness import variance_of_laplacian
from birdeye.output.csv_writer import COLUMNS


def test_version_is_set() -> None:
    assert __version__ == "0.1.0"


def test_config_defaults_load_clean(tmp_path) -> None:
    # Empty env, missing config -> all defaults.
    cfg, prov = load(cli_overrides={}, config_path=tmp_path / "nope.toml", env={})
    assert isinstance(cfg, Config)
    assert cfg.crop_radius == 64
    assert cfg.threshold_perfect == 0.85
    assert prov["crop_radius"] == "default"


def test_focus_score_matches_spec_criterion_23() -> None:
    # sharpness_eye=900, sharpness_surround=100, sharpness_global_p95=300
    # -> clip(0.6 * 0.9 + 0.4 * 0.75) = 0.84
    score = focus_score(900.0, 100.0, 300.0)
    assert abs(score - 0.84) < 1e-6


def test_verdict_thresholds() -> None:
    assert classify_verdict(
        0.90,
        threshold_perfect=0.85,
        threshold_good=0.65,
        threshold_soft=0.40,
    ) == "perfect"
    assert classify_verdict(
        0.70,
        threshold_perfect=0.85,
        threshold_good=0.65,
        threshold_soft=0.40,
    ) == "good"
    assert classify_verdict(
        0.50,
        threshold_perfect=0.85,
        threshold_good=0.65,
        threshold_soft=0.40,
    ) == "soft"
    assert classify_verdict(
        0.10,
        threshold_perfect=0.85,
        threshold_good=0.65,
        threshold_soft=0.40,
    ) == "missed"


def test_confidence_low_when_af_unknown() -> None:
    assert classify_confidence(
        0.8, "unknown", 100.0, 50.0, 20.0,
        threshold_perfect=0.85, threshold_good=0.65, threshold_soft=0.40,
    ) == "low"


def test_csv_column_contract() -> None:
    expected = (
        "file,verdict,focus_score,confidence,eye_x,eye_y,af_source,"
        "sharpness_eye,sharpness_surround,sharpness_global_p95,"
        "detection_bbox,detection_confidence,"
        "camera,lens,aperture,shutter,iso"
    )
    assert ",".join(COLUMNS) == expected


def test_variance_of_laplacian_unit_metric() -> None:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    flat = np.full((64, 64), 128, dtype=np.uint8)
    assert variance_of_laplacian(noise) > 1000.0
    assert variance_of_laplacian(flat) < 1.0
