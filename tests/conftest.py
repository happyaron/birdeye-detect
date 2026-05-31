"""Top-level test configuration and shared fixtures.

Adds `src/` to `sys.path` so the in-tree `birdeye` package is importable
without a wheel install (the sandbox in CI cannot reach PyPI). Also exposes
synthetic image fixtures and mocked `rawpy` / `pyexiftool` helpers used across
the comprehensive Phase 1 suite.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Ensure the in-tree package is importable. Equivalent to `pip install -e .`
# minus the metadata install, which is enough for unit tests that never invoke
# console-scripts.
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Import the in-tree fixtures helpers eagerly so individual tests can `from
# tests.fixtures import synth_sharp_at` (relative imports work because
# tests/__init__.py exists).
sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# Image fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sharp_at_center() -> np.ndarray:
    """1000x1000 RGB uint8 image with sharp 256x256 patch at (500,500)."""
    from tests.fixtures import synth_sharp_at

    return synth_sharp_at(h=1000, w=1000, center=(500, 500), patch=256, sigma=4.0, seed=0)


@pytest.fixture
def sharp_at_corner() -> np.ndarray:
    """1000x1000 RGB uint8 image with sharp 256x256 patch at (200,200)."""
    from tests.fixtures import synth_sharp_at

    return synth_sharp_at(h=1000, w=1000, center=(200, 200), patch=256, sigma=4.0, seed=0)


@pytest.fixture
def uniform_gray() -> np.ndarray:
    """1000x1000 RGB uint8 constant-grey image."""
    from tests.fixtures import synth_uniform

    return synth_uniform(h=1000, w=1000, value=128)


# ---------------------------------------------------------------------------
# Module-level mocks for rawpy / pyexiftool — neither is installed in the
# sandbox. Tests that need to control decode/exif behaviour use these helpers
# directly via `monkeypatch`.
# ---------------------------------------------------------------------------

class _FakeThumb:
    """Stand-in for `rawpy`'s `Thumb` object."""

    def __init__(self, data: bytes | np.ndarray, fmt: str = "JPEG") -> None:
        self.data = data

        class _Fmt:
            name = fmt

        self.format = _Fmt()


class _FakeRaw:
    """Stand-in for the object returned by `rawpy.imread(...)`."""

    def __init__(
        self,
        rgb: np.ndarray,
        thumb: _FakeThumb | None = None,
    ) -> None:
        self._rgb = rgb
        self._thumb = thumb
        self.closed = False

    def postprocess(self, **kwargs: Any) -> np.ndarray:  # noqa: D401
        return self._rgb

    def extract_thumb(self) -> _FakeThumb | None:
        return self._thumb

    def close(self) -> None:
        self.closed = True


def _install_rawpy_stub(monkeypatch: pytest.MonkeyPatch, fake: _FakeRaw | Exception) -> None:
    """Replace `birdeye.io.raw.rawpy` with a stub that returns `fake`."""
    import birdeye.io.raw as raw_mod

    fake_rawpy = types.SimpleNamespace()

    class _LibRawError(Exception):
        pass

    fake_rawpy.LibRawError = _LibRawError

    def _imread(_path: str) -> _FakeRaw:
        if isinstance(fake, Exception):
            raise fake
        return fake

    fake_rawpy.imread = _imread

    # The raw module imports rawpy lazily inside decode_raw, so replace via
    # sys.modules so the import-from-cache resolves to the stub.
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)
    # Also poke any cached import.
    if hasattr(raw_mod, "rawpy"):
        monkeypatch.setattr(raw_mod, "rawpy", fake_rawpy, raising=False)


@pytest.fixture
def install_rawpy_stub(monkeypatch: pytest.MonkeyPatch):
    """Return a callable that installs a fake `rawpy` for the test."""

    def _factory(fake: _FakeRaw | Exception) -> None:
        _install_rawpy_stub(monkeypatch, fake)

    return _factory


@pytest.fixture
def fake_thumb_jpeg_bytes() -> bytes:
    """Return real JPEG bytes (8x8 RGB) so PIL can decode them."""
    try:
        from io import BytesIO

        from PIL import Image
    except ImportError:
        pytest.skip("PIL not available")
    arr = np.full((8, 8, 3), 128, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Helpers for patching `birdeye.core.check`'s I/O calls so we can drive
# check_focus without touching real RAW / EXIF.
# ---------------------------------------------------------------------------

@pytest.fixture
def patch_check_io(monkeypatch: pytest.MonkeyPatch):
    """Patch `birdeye.core.check.decode_raw`, `read_exif`, and
    `extract_af_point` to return whatever the test wants.

    Returns a callable: `install(rgb, exif, af_point)`.
    """
    import birdeye.core.check as check_mod
    from birdeye.io.raw import RawDecoded

    def _install(
        rgb: np.ndarray,
        exif: dict[str, Any] | None = None,
        af_point: Any = "auto",
    ) -> None:
        exif = exif if exif is not None else {}

        def _decode(_path: Path) -> RawDecoded:
            return RawDecoded(rgb=rgb, preview_jpeg_bytes=None)

        def _read_exif(_path: Path) -> dict[str, Any]:
            return dict(exif)

        monkeypatch.setattr(check_mod, "decode_raw", _decode)
        monkeypatch.setattr(check_mod, "read_exif", _read_exif)

        if af_point != "auto":
            monkeypatch.setattr(
                check_mod, "extract_af_point", lambda _exif: af_point
            )

    return _install


# ---------------------------------------------------------------------------
# Env hygiene: tests that exercise config loading should see a clean env
# regardless of the developer's shell.
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Strip every BIRDEYE_* variable for the duration of the test."""
    for key in list(os.environ):
        if key.startswith("BIRDEYE_"):
            monkeypatch.delenv(key, raising=False)
    return {}
