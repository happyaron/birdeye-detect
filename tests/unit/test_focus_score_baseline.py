"""Focus-score parity test against the 9 golden CR3s.

Locked-in baseline (captured under HEAD pre-change, 2026-05-31):
each example RAW must continue to produce a focus_score bit-identical
(delta < 1e-6) to these values. This is the regression gate for any
refactor of the EXIF read path or decode pipeline.

Skipped automatically when the example RAWs or rawpy/exiftool are
unavailable (CI environments that don't ship the fixtures).
"""

from __future__ import annotations

from pathlib import Path

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"

# Captured pre-change (in this same task) by running ``check_focus`` over
# each example with the default Config. Any deviation > 1e-6 is a
# regression and must be investigated, not relaxed.
_BASELINE: dict[str, float] = {
    "4L3A0006.CR3": 0.5094421507954547,
    "4L3A0250.CR3": 0.5557986524392349,
    "4L3A6854.CR3": 0.5342256816857295,
    "4L3A7090.CR3": 0.5952218097931903,
    "4L3A8766.CR3": 0.5258939933465412,
    "4L3A9134.CR3": 0.5390229061833491,
    "4L3A9501.CR3": 0.5700153859417763,
    "4L3A9700.CR3": 0.5388601864946074,
    "4L3A9900.CR3": 0.5344329336621185,
}


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir()


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example RAWs / rawpy / pyexiftool not available",
)


@pytest.mark.parametrize("name,baseline", sorted(_BASELINE.items()))
def test_focus_score_matches_baseline(name: str, baseline: float) -> None:
    from birdeye.config import Config
    from birdeye.core.check import check_focus

    path = _EXAMPLES_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not present")

    cfg = Config()
    result = check_focus(path, cfg)
    assert result.focus_score is not None, f"{name}: focus_score is None"
    delta = abs(result.focus_score - baseline)
    assert delta < 1e-6, (
        f"{name}: focus_score drifted by {delta:.3e} "
        f"(now={result.focus_score:.12f}, baseline={baseline:.12f})"
    )
