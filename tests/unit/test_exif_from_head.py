"""Spec § 5.4: build_exif_from_head pulls FNumber/ExposureTime/ISO from CMT2."""

from __future__ import annotations

from pathlib import Path

import pytest

from birdeye.io.exif_from_head import (
    ExifFromHeadError,
    build_exif_from_head,
)
from birdeye.io.makernote_af import (
    MakerNoteParseError,
    parse_canon_exif_ifd,
)

_FIXTURES = Path("examples/raw")


def _cr3_fixtures() -> list[Path]:
    if not _FIXTURES.is_dir():
        return []
    return sorted(_FIXTURES.glob("*.CR3"))


def test_parse_canon_exif_ifd_returns_required_fields() -> None:
    for p in _cr3_fixtures():
        head = p.read_bytes()[:262144]
        d = parse_canon_exif_ifd(head)
        assert "FNumber" in d, p.name
        assert "ExposureTime" in d, p.name
        assert "ISO" in d, p.name
        assert isinstance(d["FNumber"], float)
        assert isinstance(d["ISO"], int)


def test_build_exif_from_head_matches_libraw_semantics() -> None:
    """Spec § 8 last bullet / § 11 test 17: the four core fields agree
    semantically between the Mode B head path and the libraw path on
    every example.
    """
    try:
        import rawpy  # noqa: F401
    except ImportError:
        pytest.skip("rawpy unavailable")
    from birdeye.io.exif_from_raw import build_exif_from_raw

    for p in _cr3_fixtures():
        raw_bytes = p.read_bytes()
        head_exif = build_exif_from_head(raw_bytes[:262144])
        with rawpy.imread(str(p)) as raw:
            libraw_exif = build_exif_from_raw(raw, raw_bytes)
        # FNumber: float-equivalent within libraw's float32 precision.
        assert abs(head_exif["FNumber"] - libraw_exif["FNumber"]) < 0.01, p.name
        # ISO: should match exactly.
        assert head_exif["ISO"] == libraw_exif["ISO"], p.name
        # LensModel: identical when both present.
        assert head_exif.get("LensModel") == libraw_exif.get("LensModel"), p.name
        # ExposureTime: numeric comparison rather than string-equal — the
        # head path emits exact rationals (e.g. '0.0025'), libraw emits
        # float64 repr (e.g. '0.0024999999441206455'); same shutter speed.
        head_secs = float(head_exif["ExposureTime"])
        libraw_secs = float(libraw_exif["ExposureTime"])
        assert abs(head_secs - libraw_secs) / max(libraw_secs, 1e-9) < 1e-3, p.name


def test_unsupported_vendor_raises() -> None:
    # Synthetic TIFF with Make="Nikon".
    import struct
    bo = "<"
    header = b"II" + struct.pack(bo + "H", 42) + struct.pack(bo + "I", 8)
    ifd0_n = struct.pack(bo + "H", 2)
    # tag 0x010F Make ASCII "Nikon\0" (6 bytes — too big for inline 4-byte val).
    make_bytes = b"Nikon\x00"
    make_off = 8 + 2 + 12 * 2 + 4  # after ifd0 entries + next-ifd ptr
    e_make = struct.pack(bo + "HHII", 0x010F, 2, 6, make_off)
    model_bytes = b"D850\x00"
    model_off = make_off + len(make_bytes)
    e_model = struct.pack(bo + "HHII", 0x0110, 2, 5, model_off)
    next_ifd = struct.pack(bo + "I", 0)
    data = header + ifd0_n + e_make + e_model + next_ifd + make_bytes + model_bytes
    with pytest.raises(ExifFromHeadError):
        build_exif_from_head(data)


def test_truncated_makernote_raises_recoverably() -> None:
    """A CR3 head with no CMT2 -> ExifFromHeadError (Mode B falls through)."""
    # ftyp + 8-byte moov with no children -> CMT2 lookup fails.
    import struct
    ftyp = struct.pack(">I", 24) + b"ftyp" + b"crx \x00\x00\x00\x01crx isom"
    moov = struct.pack(">I", 8) + b"moov"
    data = ftyp + moov
    with pytest.raises(ExifFromHeadError):
        build_exif_from_head(data)
    # parse_canon_exif_ifd's natural error type:
    with pytest.raises(MakerNoteParseError):
        parse_canon_exif_ifd(data)
