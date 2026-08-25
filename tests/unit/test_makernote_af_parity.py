"""AF point bit-identity between legacy read_exif and new build_exif_from_raw.

Spec: .claude/specs/current.md § 8, criterion 3 / § 10, item 1.

For every CR3 in examples/raw/, build EXIF dicts via both paths,
extract_af_point on each, and assert all 5 fields of AFPoint are equal.
This is the parity proof that backs the focus_score parity claim.

Skipped automatically when example RAWs or rawpy/exiftool are unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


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


def _all_cr3s() -> list[Path]:
    return sorted(_EXAMPLES_DIR.glob("*.CR3"))


@pytest.mark.parametrize("cr3_path", _all_cr3s(), ids=lambda p: p.name)
def test_af_point_bit_identity(cr3_path: Path) -> None:
    """extract_af_point must return the same AFPoint from legacy and new EXIF."""
    from birdeye.af.adapter import extract_af_point
    from birdeye.io.exif import read_exif
    from birdeye.io.exif_from_raw import build_exif_from_raw
    from birdeye.io.raw import _open_raw_from_bytes

    raw_bytes = cr3_path.read_bytes()
    raw_obj = _open_raw_from_bytes(raw_bytes)
    new_exif = build_exif_from_raw(raw_obj, raw_bytes)

    legacy_exif = read_exif(cr3_path)

    af_legacy = extract_af_point(legacy_exif)
    af_new = extract_af_point(new_exif)

    if af_legacy is None and af_new is None:
        pytest.skip(f"{cr3_path.name}: both paths returned no AF point")

    assert af_new is not None, (
        f"{cr3_path.name}: legacy returned AF point but new path returned None"
    )
    assert af_legacy is not None, (
        f"{cr3_path.name}: new path returned AF point but legacy returned None"
    )

    assert af_new.x == af_legacy.x, (
        f"{cr3_path.name}: AF x mismatch: new={af_new.x} legacy={af_legacy.x}"
    )
    assert af_new.y == af_legacy.y, (
        f"{cr3_path.name}: AF y mismatch: new={af_new.y} legacy={af_legacy.y}"
    )
    assert af_new.frame_w == af_legacy.frame_w, (
        f"{cr3_path.name}: frame_w mismatch: new={af_new.frame_w} legacy={af_legacy.frame_w}"
    )
    assert af_new.frame_h == af_legacy.frame_h, (
        f"{cr3_path.name}: frame_h mismatch: new={af_new.frame_h} legacy={af_legacy.frame_h}"
    )
    assert af_new.source == af_legacy.source, (
        f"{cr3_path.name}: source mismatch: new={af_new.source!r} legacy={af_legacy.source!r}"
    )
