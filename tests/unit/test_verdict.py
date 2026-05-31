"""Tests for `birdeye.core.verdict` — pure score/verdict/confidence functions.

Acceptance criteria covered:
- 21 Verdict thresholds configurable / overridable
- 22 Confidence rules
- 23 Focus-score formula
"""

from __future__ import annotations

import pytest

from birdeye.core.verdict import classify_confidence, classify_verdict, focus_score


# -- criterion 23 ----------------------------------------------------------

def test_focus_score_formula_handpicked_values() -> None:
    """sharpness_eye=900, surround=100, p95=300 ->
    eye_vs_surround = 900/1000 = 0.9
    eye_vs_global   = 900/1200 = 0.75
    score = 0.6*0.9 + 0.4*0.75 = 0.84
    """
    assert focus_score(900.0, 100.0, 300.0) == pytest.approx(0.84, abs=1e-6)


def test_focus_score_clips_to_unit_interval() -> None:
    # All-zero everywhere — denominators are eps, so ratios are 0 / eps = 0.
    assert 0.0 <= focus_score(0.0, 0.0, 0.0) <= 1.0
    # Huge eye, tiny surround/global -> ratios approach 1, score approaches 1.
    score = focus_score(1e9, 1.0, 1.0)
    assert 0.0 <= score <= 1.0
    assert score > 0.99


def test_focus_score_zero_when_eye_zero_others_positive() -> None:
    # eye=0, surround=50, p95=80 -> both ratios are 0 -> score 0.
    assert focus_score(0.0, 50.0, 80.0) == pytest.approx(0.0, abs=1e-9)


# -- criterion 21 ----------------------------------------------------------

def test_verdict_default_thresholds() -> None:
    kw = dict(threshold_perfect=0.85, threshold_good=0.65, threshold_soft=0.40)
    assert classify_verdict(0.90, **kw) == "perfect"
    assert classify_verdict(0.85, **kw) == "perfect"
    assert classify_verdict(0.70, **kw) == "good"
    assert classify_verdict(0.50, **kw) == "soft"
    assert classify_verdict(0.10, **kw) == "missed"


def test_verdict_thresholds_overridable() -> None:
    """A score that was 'perfect' under defaults flips to 'good' when the
    perfect cutoff is raised to 0.95 (criterion 21)."""
    score = 0.86
    base_kw = dict(threshold_good=0.65, threshold_soft=0.40)
    assert classify_verdict(score, threshold_perfect=0.85, **base_kw) == "perfect"
    assert classify_verdict(score, threshold_perfect=0.95, **base_kw) == "good"


# -- criterion 22 ----------------------------------------------------------

_KW = dict(threshold_perfect=0.85, threshold_good=0.65, threshold_soft=0.40)


def test_confidence_high_when_known_source_and_far_from_thresholds() -> None:
    """af_source != unknown AND score is >= 0.10 from every threshold."""
    # 0.52 is 0.12 from 0.40 (soft) and 0.13 from 0.65 (good) -> high.
    assert classify_confidence(0.52, "canon", 100.0, 50.0, 20.0, **_KW) == "high"


def test_confidence_medium_when_close_to_threshold() -> None:
    """Within 0.10 of a threshold -> medium."""
    # 0.66 is 0.01 from threshold_good (0.65) -> medium.
    assert classify_confidence(0.66, "sony", 100.0, 50.0, 20.0, **_KW) == "medium"


def test_confidence_low_when_af_unknown() -> None:
    """af_source == 'unknown' forces low regardless of score."""
    assert classify_confidence(0.99, "unknown", 1000.0, 5.0, 3.0, **_KW) == "low"


def test_confidence_low_when_all_sharpness_below_floor() -> None:
    """All three sharpness measurements below 5.0 -> low confidence even with
    a known af_source."""
    assert classify_confidence(0.50, "canon", 0.1, 0.2, 0.3, **_KW) == "low"


def test_confidence_high_just_past_band_boundary() -> None:
    """A score 0.11 away from the nearest threshold is firmly 'high'.

    Note: exact equality at the 0.10 boundary collides with float-precision
    representation (`abs(0.55 - 0.65) == 0.09999999999999998`); the
    implementation's `>= 0.10` is correct per the spec but the FP edge case
    means we can't assert at exactly 0.10.
    """
    assert classify_confidence(0.54, "canon", 100.0, 50.0, 20.0, **_KW) == "high"
