"""Assert that build_exif_from_raw produces all required keys with correct types.

Spec: .claude/specs/current.md § 8, criterion 4 / § 10, item 2.

The § 3 audit table defines every key the consumers read. We check that
all "must be present" keys are present with correct Python types.
Keys marked "omitted" (fallback-only, assumption A1) are not asserted.

Skipped automatically when example RAWs or rawpy are unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import rawpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir()


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example RAWs / rawpy not available",
)


# Keys that MUST be present in the new dict, with their required Python types.
# Source: spec § 3 audit table, all rows NOT marked "omitted".
_REQUIRED_KEYS: dict[str, type] = {
    "Make": str,
    "Model": str,
    "LensModel": str,
    "FNumber": float,
    "ExposureTime": str,
    "ISO": int,
    "ImageWidth": int,
    "ImageHeight": int,
    "ExifImageWidth": int,
    "ExifImageHeight": int,
    # Canon-only keys — verified to be present for all R5 examples:
    "CanonImageWidth": int,
    "CanonImageHeight": int,
    "AFImageWidth": int,
    "AFImageHeight": int,
    "AFAreaXPositions": str,
    "AFAreaYPositions": str,
    "AFPointsInFocus": str,
    "AFPointsSelected": str,
}


def _all_cr3s() -> list[Path]:
    return sorted(_EXAMPLES_DIR.glob("*.CR3"))


@pytest.mark.parametrize("cr3_path", _all_cr3s(), ids=lambda p: p.name)
def test_required_keys_present_with_correct_types(cr3_path: Path) -> None:
    """Every required key must be present with the right Python type."""
    from birdeye.io.exif_from_raw import build_exif_from_raw
    from birdeye.io.raw import _open_raw_from_bytes

    raw_bytes = cr3_path.read_bytes()
    raw_obj = _open_raw_from_bytes(raw_bytes)
    exif = build_exif_from_raw(raw_obj, raw_bytes)

    for key, expected_type in _REQUIRED_KEYS.items():
        assert key in exif, (
            f"{cr3_path.name}: required key {key!r} missing from build_exif_from_raw result"
        )
        val = exif[key]
        assert isinstance(val, expected_type), (
            f"{cr3_path.name}: key {key!r} has type {type(val).__name__!r}, "
            f"expected {expected_type.__name__!r} (value={val!r})"
        )


@pytest.mark.parametrize("cr3_path", _all_cr3s(), ids=lambda p: p.name)
def test_af_position_strings_are_space_separated_ints(cr3_path: Path) -> None:
    """AFAreaXPositions / AFAreaYPositions must be parseable as int lists."""
    from birdeye.io.exif_from_raw import build_exif_from_raw
    from birdeye.io.raw import _open_raw_from_bytes

    raw_bytes = cr3_path.read_bytes()
    raw_obj = _open_raw_from_bytes(raw_bytes)
    exif = build_exif_from_raw(raw_obj, raw_bytes)

    for key in ("AFAreaXPositions", "AFAreaYPositions",
                "AFPointsInFocus", "AFPointsSelected"):
        val = exif[key]
        tokens = val.split()
        assert len(tokens) > 0, f"{cr3_path.name}: {key} is empty"
        # All tokens must be parseable as integers
        try:
            [int(t) for t in tokens]
        except ValueError as exc:
            pytest.fail(f"{cr3_path.name}: {key} contains non-integer token: {exc}")
        # No trailing whitespace
        assert not val.endswith(" "), f"{cr3_path.name}: {key} has trailing space"


@pytest.mark.parametrize("cr3_path", _all_cr3s(), ids=lambda p: p.name)
def test_dimensions_match_between_new_and_legacy(cr3_path: Path) -> None:
    """CanonImageWidth/Height must match legacy exiftool for all examples.

    Skipped if exiftool is not installed.
    """
    try:
        import exiftool  # noqa: F401
    except ImportError:
        pytest.skip("pyexiftool not installed")

    from birdeye.io.exif import read_exif
    from birdeye.io.exif_from_raw import build_exif_from_raw
    from birdeye.io.raw import _open_raw_from_bytes

    raw_bytes = cr3_path.read_bytes()
    raw_obj = _open_raw_from_bytes(raw_bytes)
    new_exif = build_exif_from_raw(raw_obj, raw_bytes)
    legacy_exif = read_exif(cr3_path)

    # These are the "match exactly" keys per spec § 3
    for key in ("CanonImageWidth", "CanonImageHeight",
                "AFImageWidth", "AFImageHeight"):
        new_val = new_exif.get(key)
        legacy_val = legacy_exif.get(key)
        if legacy_val is None:
            continue  # exiftool didn't return it; skip comparison
        assert new_val == int(legacy_val), (
            f"{cr3_path.name}: {key} mismatch: new={new_val} legacy={legacy_val}"
        )
