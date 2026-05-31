"""Pure functions: focus score, verdict, and confidence.

No I/O, no logging — these are unit-testable in isolation. The orchestrator
imports them and stitches the result together.
"""

from __future__ import annotations

from typing import Literal

from .result import Confidence, Verdict

EPS = 1e-6
LOW_SIGNAL_FLOOR = 5.0  # criterion 22


def focus_score(
    sharpness_eye: float, sharpness_surround: float, sharpness_global_p95: float
) -> float:
    """Compute the focus score per criterion 23.

    `clip(0.6 * eye_vs_surround + 0.4 * eye_vs_global, 0.0, 1.0)`
    with `eye_vs_surround = sharpness_eye / (sharpness_eye + sharpness_surround + eps)`
    and  `eye_vs_global   = sharpness_eye / (sharpness_eye + sharpness_global_p95 + eps)`.
    """
    eye_vs_surround = sharpness_eye / (sharpness_eye + sharpness_surround + EPS)
    eye_vs_global = sharpness_eye / (sharpness_eye + sharpness_global_p95 + EPS)
    raw = 0.6 * eye_vs_surround + 0.4 * eye_vs_global
    if raw < 0.0:
        return 0.0
    if raw > 1.0:
        return 1.0
    return float(raw)


def classify_verdict(
    score: float,
    *,
    threshold_perfect: float,
    threshold_good: float,
    threshold_soft: float,
) -> Verdict:
    """Map a focus score to one of `perfect|good|soft|missed`.

    `no_af_data` is signalled by the caller passing `None`; never returned
    from here.
    """
    if score >= threshold_perfect:
        return "perfect"
    if score >= threshold_good:
        return "good"
    if score >= threshold_soft:
        return "soft"
    return "missed"


def classify_confidence(
    score: float | None,
    af_source: Literal["canon", "sony", "detector", "hybrid", "unknown"],
    sharpness_eye: float | None,
    sharpness_surround: float | None,
    sharpness_global_p95: float | None,
    *,
    threshold_perfect: float,
    threshold_good: float,
    threshold_soft: float,
) -> Confidence:
    """Confidence band per criterion 22.

    - `low` iff `af_source == "unknown"` OR all three sharpness measurements
      are below `LOW_SIGNAL_FLOOR`.
    - `high` iff `af_source != "unknown"` AND `score` is at least 0.10 away
      from the nearest threshold cutoff.
    - `medium` otherwise.
    """
    sharpnesses = [sharpness_eye, sharpness_surround, sharpness_global_p95]
    all_low = all(
        (s is not None and s < LOW_SIGNAL_FLOOR) for s in sharpnesses
    ) and any(s is not None for s in sharpnesses)

    if af_source == "unknown" or all_low:
        return "low"

    if score is None:
        return "low"

    distances = [
        abs(score - threshold_perfect),
        abs(score - threshold_good),
        abs(score - threshold_soft),
    ]
    if min(distances) >= 0.10:
        return "high"
    return "medium"
