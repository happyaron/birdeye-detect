"""Issue 1 regression test — EXIF key-shape mismatch.

Real pyexiftool returns keys like ``EXIF:Make`` and
``MakerNotes:AFAreaXPositions``, not bare names. Iteration 1's adapter looked
up bare names directly, so AF point extraction silently returned ``None`` on
real RAW files even though unit tests (which mocked bare-key dicts) passed.

This test exercises the realistic prefixed shape end-to-end:
1. Install a fake ``exiftool`` module whose ``ExifToolHelper`` returns a
   dict with ``Group:Tag`` keys only.
2. Call ``read_exif``.
3. Hand the result to ``extract_af_point`` and assert the AF point is
   non-``None`` and matches the values from the ``MakerNotes:`` group.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from birdeye.af.adapter import extract_af_point
from birdeye.af.types import AFPoint
from birdeye.io.exif import read_exif


class _FakeExifToolHelper:
    """Stand-in for ``exiftool.ExifToolHelper`` returning prefixed keys."""

    def __init__(self, payload: list[dict]) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeExifToolHelper":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute_json(self, *_args, **_kwargs) -> list[dict]:
        return self._payload

    def get_metadata(self, _path: str) -> list[dict]:  # pragma: no cover
        return self._payload


def _install_fake_exiftool(monkeypatch, payload: list[dict]) -> None:
    fake = types.ModuleType("exiftool")
    fake.ExifToolHelper = lambda: _FakeExifToolHelper(payload)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exiftool", fake)


def test_exif_prefixed_keys_yield_bare_lookup(monkeypatch, tmp_path) -> None:
    """A dict with ``EXIF:Make`` / ``MakerNotes:AFAreaXPositions`` etc. must
    be flattened so ``exif.get("AFAreaXPositions")`` returns the value.
    """
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    payload = [
        {
            "SourceFile": str(path),
            "EXIF:Make": "Canon",
            "EXIF:Model": "Canon EOS R5",
            "MakerNotes:CanonImageWidth": 8192,
            "MakerNotes:CanonImageHeight": 5464,
            "MakerNotes:AFAreaXPositions": [3000],
            "MakerNotes:AFAreaYPositions": [2000],
            "MakerNotes:AFPointsInFocus": 1,
        }
    ]
    _install_fake_exiftool(monkeypatch, payload)

    exif = read_exif(path)

    # Bare names must resolve.
    assert exif.get("Make") == "Canon"
    assert exif.get("Model") == "Canon EOS R5"
    assert exif.get("CanonImageWidth") == 8192
    assert exif.get("AFAreaXPositions") == [3000]

    # Original prefixed names are still accessible.
    assert exif.get("MakerNotes:AFAreaXPositions") == [3000]

    # Full AF pipeline must produce a real point, not None.
    # Input (3000, 2000) is center-origin; shifted to top-left:
    # (3000 + 4096, 2000 + 2732) = (7096, 4732).
    af = extract_af_point(exif)
    assert af == AFPoint(x=7096, y=4732, frame_w=8192, frame_h=5464, source="canon")


def test_exif_group_priority_makernotes_beats_exif(monkeypatch, tmp_path) -> None:
    """When the same tag appears in multiple groups, MakerNotes wins."""
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    payload = [
        {
            "SourceFile": str(path),
            "File:Make": "GenericFile",
            "EXIF:Make": "GenericExif",
            "MakerNotes:Make": "Canon",  # this one should win
        }
    ]
    _install_fake_exiftool(monkeypatch, payload)

    exif = read_exif(path)
    assert exif.get("Make") == "Canon"
