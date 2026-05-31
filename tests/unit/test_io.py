"""Tests for `birdeye.io.raw` and `birdeye.io.exif` with rawpy mocked.

Acceptance criteria covered:
- 20 Embedded preview API exposed (decoded as RGB uint8)

Edge cases:
- Zero-byte RAW -> RawDecodeError (mapped to exit code 3 by the CLI)
- Path does not exist -> RawDecodeError
- RAW with no embedded preview -> preview_jpeg_bytes is None
- Wrong-shape RGB from rawpy -> RawDecodeError
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import birdeye.io.raw as raw_mod
from birdeye.errors import RawDecodeError


class _Thumb:
    """Stand-in for `rawpy.Thumb`."""

    def __init__(self, data, fmt: str = "JPEG"):
        self.data = data

        class _Fmt:
            name = fmt

        self.format = _Fmt()


class _FakeRaw:
    """Stand-in for the object `rawpy.imread(...)` returns."""

    def __init__(self, rgb: np.ndarray, thumb=None) -> None:
        self._rgb = rgb
        self._thumb = thumb

    def postprocess(self, **_kwargs) -> np.ndarray:
        return self._rgb

    def extract_thumb(self):
        return self._thumb

    def close(self) -> None:
        pass


def _install_fake_rawpy(monkeypatch: pytest.MonkeyPatch, fake_obj_or_exc) -> None:
    fake_rawpy = types.SimpleNamespace()

    class _LibRawError(Exception):
        pass

    fake_rawpy.LibRawError = _LibRawError

    def _imread(_path):
        if isinstance(fake_obj_or_exc, Exception):
            raise fake_obj_or_exc
        return fake_obj_or_exc

    fake_rawpy.imread = _imread
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)


# -- criterion 20 ----------------------------------------------------------

def test_decode_raw_exposes_preview_when_present(tmp_path, monkeypatch) -> None:
    """preview_jpeg_bytes is the raw JPEG bytes when the RAW contains a
    JPEG preview — no decode happens in io.raw, the thumbnail writer
    handles that lazily with PIL draft mode."""
    try:
        from io import BytesIO
        from PIL import Image
    except ImportError:
        pytest.skip("PIL not available")

    # Build a real 8x8 JPEG.
    arr = np.full((8, 8, 3), 128, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
    fake = _FakeRaw(rgb=rgb, thumb=_Thumb(data=jpeg_bytes, fmt="JPEG"))
    _install_fake_rawpy(monkeypatch, fake)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")  # nonzero so the size check passes

    decoded = raw_mod.decode_raw(path)
    assert isinstance(decoded.rgb, np.ndarray)
    assert decoded.rgb.dtype == np.uint8
    assert decoded.rgb.shape == (1000, 1000, 3)
    assert decoded.preview_jpeg_bytes is not None
    assert isinstance(decoded.preview_jpeg_bytes, bytes)
    # Should round-trip back through PIL.
    img = Image.open(BytesIO(decoded.preview_jpeg_bytes))
    assert img.size == (8, 8)


def test_decode_raw_preview_is_none_when_absent(tmp_path, monkeypatch) -> None:
    """RAW with no embedded preview -> preview_jpeg_bytes is None."""
    rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
    fake = _FakeRaw(rgb=rgb, thumb=None)
    _install_fake_rawpy(monkeypatch, fake)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    decoded = raw_mod.decode_raw(path)
    assert decoded.preview_jpeg_bytes is None


# -- edge cases ------------------------------------------------------------

def test_zero_byte_raw_raises_raw_decode_error(tmp_path) -> None:
    path = tmp_path / "empty.cr3"
    path.write_bytes(b"")
    with pytest.raises(RawDecodeError) as exc:
        raw_mod.decode_raw(path)
    assert "empty" in str(exc.value).lower() or "decode" in str(exc.value).lower()


def test_missing_file_raises_raw_decode_error(tmp_path) -> None:
    path = tmp_path / "nope.cr3"
    with pytest.raises(RawDecodeError):
        raw_mod.decode_raw(path)


def test_libraw_error_maps_to_raw_decode_error(tmp_path, monkeypatch) -> None:
    """When rawpy.imread raises LibRawError, decode_raw must wrap to
    RawDecodeError (so CLI exit code 3 fires)."""
    # Build a stub rawpy where imread raises the stub's LibRawError.
    fake_rawpy = types.SimpleNamespace()

    class _LibRawError(Exception):
        pass

    fake_rawpy.LibRawError = _LibRawError

    def _imread(_path):
        raise _LibRawError("simulated libraw failure")

    fake_rawpy.imread = _imread
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    with pytest.raises(RawDecodeError):
        raw_mod.decode_raw(path)


def test_unexpected_rgb_shape_raises(tmp_path, monkeypatch) -> None:
    """If rawpy returns a 2-D array instead of (H, W, 3), we must raise."""
    rgb_2d = np.zeros((500, 500), dtype=np.uint8)
    fake = _FakeRaw(rgb=rgb_2d, thumb=None)
    _install_fake_rawpy(monkeypatch, fake)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    with pytest.raises(RawDecodeError):
        raw_mod.decode_raw(path)


def test_decode_raw_close_called_on_success(tmp_path, monkeypatch) -> None:
    """The wrapper must call .close() on the rawpy object (resource hygiene)."""
    closed = {"flag": False}

    class _Tracking(_FakeRaw):
        def close(self) -> None:
            closed["flag"] = True

    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    _install_fake_rawpy(monkeypatch, _Tracking(rgb=rgb, thumb=None))

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    raw_mod.decode_raw(path)
    assert closed["flag"] is True
