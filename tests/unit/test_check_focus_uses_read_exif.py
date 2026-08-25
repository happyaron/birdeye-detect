"""Verify that the single-image check_focus path still calls read_exif.

Spec: .claude/specs/current.md § 8, criterion 10 / § 10, item 7.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

_MINIMAL_EXIF = {
    "Make": "Canon",
    "Model": "Canon EOS R5",
}

_MINIMAL_RGB = np.zeros((100, 100, 3), dtype=np.uint8)


class TestCheckFocusUsesReadExif:
    def test_check_focus_calls_read_exif(self, tmp_path):
        """check_focus (single-image path) must call birdeye.io.exif.read_exif."""
        dummy_file = tmp_path / "shot.cr3"
        dummy_file.write_bytes(b"x")

        from birdeye.config import Config
        from birdeye.io.raw import RawDecoded

        cfg = Config()

        with (
            patch("birdeye.core.check.read_exif", return_value=_MINIMAL_EXIF) as mock_exif,
            patch("birdeye.core.check.decode_raw",
                  return_value=RawDecoded(rgb=_MINIMAL_RGB,
                                         preview_jpeg_bytes=None)),
            patch("birdeye.core.check.extract_af_point", return_value=None),
        ):
            from birdeye.core.check import check_focus
            check_focus(dummy_file, cfg)

        mock_exif.assert_called_once()
        call_arg = mock_exif.call_args[0][0]
        assert Path(call_arg) == dummy_file

    def test_check_focus_does_not_call_build_exif_from_raw(self, tmp_path):
        """Single-image path must NOT call the new in-process builder."""
        dummy_file = tmp_path / "shot.cr3"
        dummy_file.write_bytes(b"x")

        from birdeye.config import Config
        from birdeye.io.raw import RawDecoded

        cfg = Config()

        build_mock = MagicMock(side_effect=AssertionError(
            "build_exif_from_raw must not be called in single-image path"
        ))

        with (
            patch("birdeye.core.check.read_exif", return_value=_MINIMAL_EXIF),
            patch("birdeye.core.check.decode_raw",
                  return_value=RawDecoded(rgb=_MINIMAL_RGB,
                                         preview_jpeg_bytes=None)),
            patch("birdeye.core.check.extract_af_point", return_value=None),
            patch("birdeye.io.exif_from_raw.build_exif_from_raw", build_mock),
        ):
            from birdeye.core.check import check_focus
            # Must not raise the AssertionError from build_mock
            check_focus(dummy_file, cfg)
