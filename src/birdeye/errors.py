"""Exception hierarchy for birdeye-detect.

Each concrete exception maps to a documented CLI exit code. The mapping itself
lives in `birdeye.cli`; the exceptions only carry intent and a human-readable
message.
"""

from __future__ import annotations


class BirdeyeError(Exception):
    """Root of the birdeye exception hierarchy. Never raise this directly."""


class ConfigError(BirdeyeError):
    """Invalid CLI usage, malformed config file, or bad flag combination.

    Maps to exit code 2.
    """


class RawDecodeError(BirdeyeError):
    """RAW file is unreadable, empty, or corrupt.

    Maps to exit code 3.
    """


class ExifToolMissingError(BirdeyeError):
    """The system `exiftool` binary is not on PATH.

    Maps to exit code 4.
    """


class UnsupportedCameraError(BirdeyeError):
    """RAW decoded fine but the camera body is outside Phase 1 support.

    Maps to exit code 5.
    """
