"""Unit tests for _format_shutter_speed in exif_from_raw.py.

Spec: .claude/specs/current.md § 10, item 4.
"""

from __future__ import annotations

import pytest

from birdeye.io.exif_from_raw import _format_shutter_speed


class TestFormatShutterSpeed:
    def test_repr_form_is_used(self):
        """The formatter must use repr() so float precision is preserved."""
        val = 0.00253288975517775
        result = _format_shutter_speed(val)
        # Should round-trip to within 1e-15
        assert abs(float(result) - val) < 1e-15

    def test_known_value_matches_exiftool_output(self):
        """The value documented in the spec for 4L3A0006.CR3."""
        # repr(float) preserves the exact Python float value
        val = 0.00253288975517775
        result = _format_shutter_speed(val)
        # Must be parseable as a float
        assert isinstance(float(result), float)
        # Must be the string form of the float itself
        assert result == repr(float(val))

    @pytest.mark.parametrize("seconds", [
        1 / 8000,   # fast shutter
        1 / 1000,
        1 / 500,
        1 / 250,
        1 / 60,
        1 / 30,
        1.0,
        2.0,
        4.0,
        15.0,
        30.0,
    ])
    def test_range_of_shutter_speeds_round_trip(self, seconds: float):
        result = _format_shutter_speed(seconds)
        assert isinstance(result, str)
        recovered = float(result)
        # Round-trip within floating-point precision
        assert abs(recovered - seconds) < 1e-9 * max(1.0, abs(seconds))

    def test_returns_string(self):
        assert isinstance(_format_shutter_speed(0.001), str)

    def test_zero_is_valid_string(self):
        """Edge: exposure time of 0 (unusual but shouldn't crash)."""
        result = _format_shutter_speed(0.0)
        assert isinstance(result, str)
        assert float(result) == 0.0
