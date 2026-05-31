"""Issue 8 regression tests — pipeline ordering and exception breadth.

8a: ``check_focus`` reads EXIF before decoding the RAW. When exiftool is
    missing, the user should see exit code 4 fast — not after a 10s RAW
    decode that's going to be unused anyway.

8b: ``main()``'s click handler is narrowed to ``UsageError`` /
    ``BadParameter`` so other ClickException subclasses (or future ones)
    don't accidentally mask a 3/4/5 exit-code mapping.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import birdeye.cli as cli_mod
import birdeye.core.check as check_mod
from birdeye.config import Config
from birdeye.core.check import check_focus
from birdeye.errors import ExifToolMissingError, RawDecodeError


def _default_cfg() -> Config:
    return Config()


# -- issue 8a --------------------------------------------------------------

def test_exiftool_missing_skips_raw_decode(monkeypatch, tmp_path) -> None:
    """When ``read_exif`` raises ``ExifToolMissingError``, ``decode_raw``
    must NOT be called. The fail-fast pipeline ordering ensures users with
    a broken exiftool don't wait on a doomed RAW decode.
    """
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    decode_called = {"flag": False}

    def _raise_exif(_p):
        raise ExifToolMissingError("exiftool not installed")

    def _decode(_p):
        decode_called["flag"] = True
        # Return a dummy so if it's somehow called, the test still observes
        # via the flag rather than crashing.
        from birdeye.io.raw import RawDecoded
        import numpy as np
        return RawDecoded(rgb=np.zeros((1000, 1000, 3), dtype=np.uint8), preview_jpeg_bytes=None)

    monkeypatch.setattr(check_mod, "read_exif", _raise_exif)
    monkeypatch.setattr(check_mod, "decode_raw", _decode)

    with pytest.raises(ExifToolMissingError):
        check_focus(path, _default_cfg())

    assert decode_called["flag"] is False, (
        "decode_raw was called despite exiftool missing — fail-fast order broken"
    )


def test_no_af_data_skips_raw_decode(monkeypatch, tmp_path) -> None:
    """When EXIF reveals no AF data, we can skip the expensive RAW decode
    entirely — the no-AF result only needs EXIF-derived metadata.
    """
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    decode_called = {"flag": False}

    monkeypatch.setattr(check_mod, "read_exif", lambda _p: {})
    monkeypatch.setattr(check_mod, "extract_af_point", lambda _e: None)

    def _decode(_p):
        decode_called["flag"] = True
        raise AssertionError("decode_raw should not be reached on no_af_data")

    monkeypatch.setattr(check_mod, "decode_raw", _decode)

    res = check_focus(path, _default_cfg())
    assert res.verdict == "no_af_data"
    assert decode_called["flag"] is False


# -- issue 8b --------------------------------------------------------------

def test_raw_decode_error_yields_exit_3(tmp_path, monkeypatch) -> None:
    """A ``RawDecodeError`` raised inside ``check_focus`` must surface as
    exit code 3, never get re-mapped to 2 by the click handler.
    """
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    def _raise(_path, _cfg):
        raise RawDecodeError(f"libraw failure for {file_path}")

    monkeypatch.setattr(cli_mod, "check_focus", _raise)

    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["check", str(file_path)])
    assert result.exit_code == 3, (
        f"expected exit code 3 for RawDecodeError, got {result.exit_code}: "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )


def test_main_function_returns_3_for_raw_decode_error(tmp_path, monkeypatch) -> None:
    """Through ``birdeye.cli.main`` (the entry-point used by the console
    script), ``RawDecodeError`` still resolves to exit code 3, even though
    a hypothetical future ClickException wrapping might tempt otherwise.
    """
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    def _raise(_path, _cfg):
        raise RawDecodeError(f"libraw failure for {file_path}")

    monkeypatch.setattr(cli_mod, "check_focus", _raise)

    rc = cli_mod.main(["check", str(file_path)])
    assert rc == 3, f"expected exit code 3, got {rc}"


def test_main_function_returns_4_for_exiftool_missing(tmp_path, monkeypatch) -> None:
    file_path = tmp_path / "shot.cr3"
    file_path.write_bytes(b"x")

    def _raise(_path, _cfg):
        raise ExifToolMissingError("exiftool not found")

    monkeypatch.setattr(cli_mod, "check_focus", _raise)

    rc = cli_mod.main(["check", str(file_path)])
    assert rc == 4, f"expected exit code 4, got {rc}"
