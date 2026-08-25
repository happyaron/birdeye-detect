"""The `FocusResult` dataclass returned by `check_focus` and rendered by CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Verdict = Literal["perfect", "good", "soft", "missed", "no_af_data", "no_detection"]
Confidence = Literal["low", "medium", "high"]
AFSource = Literal["canon", "sony", "detector", "hybrid", "unknown"]
ScoreSubstrate = Literal["libraw", "preview"]


@dataclass
class FocusResult:
    """Per-image focus verdict and supporting numbers."""

    file: str
    verdict: Verdict
    focus_score: float | None
    confidence: Confidence
    eye_location: tuple[int, int] | None
    af_source: AFSource
    sharpness_eye: float | None
    sharpness_surround: float | None
    sharpness_global_p95: float | None
    tenengrad_eye: float | None
    camera: str | None
    lens: str | None
    aperture: float | None
    shutter: str | None
    iso: int | None
    notes: list[str] = field(default_factory=list)
    # True when the surround had fewer than 100 valid interior pixels and the
    # focus-score / verdict pipeline substituted ``sharpness_global_p95`` for
    # the surround term. ``sharpness_surround`` still reports the raw measured
    # value (or ``None`` if no pixels were available). Confidence
    # classification ignores the substituted measurement so the "all three
    # sharpness < 5.0 -> low" rule continues to require three *independent*
    # signals (criterion 22).
    surround_substituted: bool = False
    detection_bbox: tuple[int, int, int, int] | None = None
    detection_confidence: float | None = None
    # Phase 2: conservative crop/exposure suggestions; `[]` for a well-framed,
    # well-exposed photo. Never contains the word "delete" (enforced at the
    # engine level — distant subjects are surfaced as crop hints, not deletes).
    suggestions: list[str] = field(default_factory=list)
    # Phase 2.5 (embedded-JPEG triage): True only when the row was decided by
    # the triage short-circuit (verdict=no_detection without running libraw
    # postprocess). Default False keeps every existing construction site
    # unchanged. Only ``build_triage_skipped_result`` flips it to True.
    triage_skipped: bool = False
    # Phase 2.6 (Mode B): which substrate produced this row's
    # sharpness measurements. Default "libraw" preserves every existing
    # construction site; the Mode B worker is the sole place that flips
    # this to "preview" (spec § 6.7 reviewer rule: exactly two assignment
    # sites — the default here and the Mode B success path).
    score_substrate: ScoreSubstrate = "libraw"
