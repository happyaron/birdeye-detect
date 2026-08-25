"""Verify that worker_decode (the oversized fallback) still calls read_exif.

Spec: .claude/specs/current.md § 8, criterion 11 / § 10, item 8.

The >128 MB fallback path (worker_decode) is not the hot path and is not
refactored. It must continue to use read_exif, not build_exif_from_raw.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

_MINIMAL_EXIF = {
    "Make": "Canon",
    "Model": "Canon EOS R5",
}

_MINIMAL_RGB = np.zeros((100, 100, 3), dtype=np.uint8)


class TestOversizedWorkerUsesReadExif:
    def test_worker_decode_calls_read_exif(self, tmp_path):
        """worker_decode must import and call io.exif.read_exif."""
        dummy_file = tmp_path / "shot.cr3"
        dummy_file.write_bytes(b"x")

        from birdeye.io.raw import RawDecoded

        read_exif_mock = MagicMock(return_value=_MINIMAL_EXIF)
        decode_raw_mock = MagicMock(
            return_value=RawDecoded(rgb=_MINIMAL_RGB, preview_jpeg_bytes=None)
        )

        # worker_decode does lazy imports; patch the modules it imports from
        with (
            patch("birdeye.io.exif.read_exif", read_exif_mock),
            patch("birdeye.io.raw.decode_raw", decode_raw_mock),
        ):
            from birdeye.pipeline.worker import worker_decode
            result = worker_decode(str(dummy_file), shm_name=None)

        # Should not be an error result
        assert "error" not in result or result.get("error_kind") != "exif"
        read_exif_mock.assert_called_once()

    def test_worker_decode_does_not_call_build_exif_from_raw(self, tmp_path):
        """The oversized fallback must NOT call the new byte parser."""
        dummy_file = tmp_path / "shot.cr3"
        dummy_file.write_bytes(b"x")

        from birdeye.io.raw import RawDecoded

        build_mock = MagicMock(side_effect=AssertionError(
            "build_exif_from_raw must not be called in worker_decode"
        ))

        with (
            patch("birdeye.io.exif.read_exif", return_value=_MINIMAL_EXIF),
            patch("birdeye.io.raw.decode_raw",
                  return_value=RawDecoded(rgb=_MINIMAL_RGB,
                                         preview_jpeg_bytes=None)),
            patch("birdeye.io.exif_from_raw.build_exif_from_raw", build_mock),
        ):
            from birdeye.pipeline.worker import worker_decode
            # Must not raise AssertionError from build_mock
            worker_decode(str(dummy_file), shm_name=None)
