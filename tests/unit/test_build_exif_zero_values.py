"""Test build_exif_from_raw with zero/falsy rawpy field values.

Spec: Required test #6 — truthy-guard regression risk.
Verifies that ISO=0 and aperture=0.0 don't cause downstream crashes in
core/check.py's _exif_str/_exif_float/_exif_int consumers.
"""

from __future__ import annotations

import types
from unittest.mock import MagicMock

from birdeye.io.exif_from_raw import build_exif_from_raw

# ---------------------------------------------------------------------------
# Synthetic rawpy objects
# ---------------------------------------------------------------------------

def _make_raw_obj(
    make: str = "Canon",
    model: str = "Canon EOS R5",
    iso: float = 0.0,
    aperture: float = 0.0,
    shutter: float = 0.002,
    width: int = 1024,
    height: int = 768,
    lens_model: str = "RF100-500mm F4.5-7.1 L IS USM",
):
    """Build a minimal fake rawpy.RawPy-like object."""
    other = types.SimpleNamespace(
        iso_speed=iso,
        aperture=aperture,
        shutter_speed=shutter,
    )
    lens = types.SimpleNamespace(model=lens_model)
    sizes = types.SimpleNamespace(width=width, height=height)

    raw_obj = MagicMock()
    raw_obj.other = other
    raw_obj.lens = lens
    raw_obj.sizes = sizes
    return raw_obj


def _make_minimal_cr3_bytes() -> bytes:
    """Return a minimal synthetic CR3 bytes stream sufficient for parse_make_model."""
    # Reuse the helper from the byte-parser test
    import struct

    _CANON_UUID = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")

    def _tiff_ifd0(make_str: str, model_str: str) -> bytes:
        bo = "<"
        make_b = make_str.encode("ascii") + b"\x00"
        model_b = model_str.encode("ascii") + b"\x00"
        header = b"II" + struct.pack(bo + "HI", 42, 8)
        n_entries = 2
        ifd_start = 8
        data_start = ifd_start + 2 + n_entries * 12 + 4
        make_offset = data_start
        model_offset = make_offset + len(make_b)
        ifd_count = struct.pack(bo + "H", n_entries)
        entry_make = struct.pack(bo + "HHII", 0x010F, 2, len(make_b), make_offset)
        entry_model = struct.pack(bo + "HHII", 0x0110, 2, len(model_b), model_offset)
        next_ifd = struct.pack(bo + "I", 0)
        ifd = ifd_count + entry_make + entry_model + next_ifd
        data = make_b + model_b
        return header + ifd + data

    def _isobmff_atom(atype: str, payload: bytes) -> bytes:
        size = 8 + len(payload)
        return struct.pack(">I", size) + atype.encode("ascii") + payload

    def _build_af_blob(n_points: int = 4) -> bytes:
        bo = "<"
        n_words = (n_points + 15) // 16
        all_shorts = [0, 0, n_points, n_points, 1024, 768, 1024, 768]
        all_shorts += [10] * n_points  # widths
        all_shorts += [10] * n_points  # heights
        all_shorts += [0] * n_points   # xpos
        all_shorts += [0] * n_points   # ypos
        in_focus = [0] * n_words
        if n_words:
            in_focus[0] = 1
        selected = [0] * n_words
        all_shorts += in_focus + selected
        total_bytes = len(all_shorts) * 2
        all_shorts[0] = total_bytes
        return struct.pack(bo + str(len(all_shorts)) + "H", *all_shorts)

    def _build_cmt3(n_points: int = 4) -> bytes:
        bo = "<"
        blob = _build_af_blob(n_points)
        header = b"II" + struct.pack(bo + "HI", 42, 8)
        n_entries = 1
        ifd_start = 8
        data_start = ifd_start + 2 + n_entries * 12 + 4
        blob_count = len(blob) // 2
        blob_offset = data_start
        ifd_count = struct.pack(bo + "H", n_entries)
        entry = struct.pack(bo + "HHII", 0x0026, 3, blob_count, blob_offset)
        next_ifd = struct.pack(bo + "I", 0)
        return header + ifd_count + entry + next_ifd + blob

    cmt1 = _isobmff_atom("CMT1", _tiff_ifd0("Canon", "Canon EOS R5"))
    cmt3 = _isobmff_atom("CMT3", _build_cmt3())
    uuid_payload = _CANON_UUID + cmt1 + cmt3
    uuid_box = _isobmff_atom("uuid", uuid_payload)
    ftyp = _isobmff_atom("ftyp", b"crx " + b"\x00" * 4)
    moov = _isobmff_atom("moov", uuid_box)
    return ftyp + moov


_CR3_BYTES = _make_minimal_cr3_bytes()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBuildExifZeroValues:
    def test_iso_zero_produces_key_with_zero(self):
        """ISO=0 should still produce an ISO key (not be silently omitted)."""
        raw_obj = _make_raw_obj(iso=0.0)
        result = build_exif_from_raw(raw_obj, _CR3_BYTES)
        # The coder uses `if iso is not None` — so iso=0.0 should be included
        # because 0.0 is not None. If the coder used `if iso:`, 0.0 would be
        # omitted — that's the bug we're guarding against.
        assert "ISO" in result, (
            "ISO key missing when iso_speed=0.0. "
            "Coder may have used `if iso:` instead of `if iso is not None:`."
        )

    def test_aperture_zero_produces_key_with_zero(self):
        """aperture=0.0 should still produce an FNumber key."""
        raw_obj = _make_raw_obj(aperture=0.0)
        result = build_exif_from_raw(raw_obj, _CR3_BYTES)
        assert "FNumber" in result, (
            "FNumber key missing when aperture=0.0. "
            "Coder may have used `if aperture:` instead of `if aperture is not None:`."
        )

    def test_exif_int_consumer_handles_zero_iso(self):
        """core/check._exif_int must not crash on ISO=0."""
        from birdeye.core.check import _exif_int
        exif = {"ISO": 0}
        result = _exif_int(exif, "ISO", "ISOSpeed", "ISOSpeedRatings")
        assert result == 0

    def test_exif_float_consumer_handles_zero_aperture(self):
        """core/check._exif_float must not crash on FNumber=0.0."""
        from birdeye.core.check import _exif_float
        exif = {"FNumber": 0.0}
        result = _exif_float(exif, "FNumber", "ApertureValue")
        assert result == 0.0

    def test_build_exif_with_zero_values_does_not_crash(self):
        """Full build_exif_from_raw with iso=0, aperture=0 must not raise."""
        raw_obj = _make_raw_obj(iso=0.0, aperture=0.0)
        result = build_exif_from_raw(raw_obj, _CR3_BYTES)
        assert isinstance(result, dict)
        assert "Make" in result
        assert "Model" in result
