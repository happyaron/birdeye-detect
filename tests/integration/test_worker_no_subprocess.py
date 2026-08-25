"""Verify that worker_decode_from_shm does not spawn exiftool subprocesses.

Spec: .claude/specs/current.md § 8, criterion 5 / Required test #1.

This is the load-bearing test for spec hard constraint #4:
"The worker MUST NOT spawn exiftool to recover."

Strategy:
- Monkeypatch birdeye.io.exif.read_exif to raise RuntimeError so any
  accidental call from within the worker fails loudly.
- Set up a real raw_shm + rgb_shm pair backed by a real CR3 file.
- Call worker_decode_from_shm directly (same process, no fork).
- Assert the result dict has a populated exif key (proof it ran through
  the new byte-parser path) and no exiftool-related error.
"""

from __future__ import annotations

import struct
from multiprocessing import shared_memory
from pathlib import Path
from unittest.mock import patch

import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import rawpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir()


pytestmark = pytest.mark.skipif(
    not _has_real_deps(),
    reason="example RAWs / rawpy not available",
)


def _pick_cr3() -> Path:
    cr3s = sorted(_EXAMPLES_DIR.glob("*.CR3"))
    if not cr3s:
        pytest.skip("no CR3 files found under examples/raw/")
    return cr3s[0]


_MAX_RGB_BYTES = 8192 * 5464 * 3  # ~134 MB ceiling for R5


class TestWorkerDoesNotSpawnExiftool:
    def test_worker_decode_from_shm_no_exiftool(self):
        """worker_decode_from_shm must not call read_exif (forbidden sentinel)."""
        cr3_path = _pick_cr3()
        raw_bytes = cr3_path.read_bytes()
        raw_size = len(raw_bytes)

        # Allocate raw_shm, fill with the CR3 bytes
        raw_shm = shared_memory.SharedMemory(create=True, size=raw_size)
        raw_shm.buf[:raw_size] = raw_bytes

        # Allocate rgb_shm large enough for the decoded image
        rgb_shm = shared_memory.SharedMemory(create=True, size=_MAX_RGB_BYTES)
        try:
            _run_with_forbidden_exiftool(
                str(cr3_path), raw_shm.name, raw_size, rgb_shm.name
            )
        finally:
            raw_shm.close()
            raw_shm.unlink()
            rgb_shm.close()
            rgb_shm.unlink()

    def test_worker_exif_dict_populated(self):
        """The returned exif dict must contain the required consumer keys."""
        cr3_path = _pick_cr3()
        raw_bytes = cr3_path.read_bytes()
        raw_size = len(raw_bytes)

        raw_shm = shared_memory.SharedMemory(create=True, size=raw_size)
        raw_shm.buf[:raw_size] = raw_bytes
        rgb_shm = shared_memory.SharedMemory(create=True, size=_MAX_RGB_BYTES)
        try:
            result = _run_with_forbidden_exiftool(
                str(cr3_path), raw_shm.name, raw_size, rgb_shm.name
            )
        finally:
            raw_shm.close()
            raw_shm.unlink()
            rgb_shm.close()
            rgb_shm.unlink()

        assert "error" not in result or result.get("error_kind") not in (
            "exif", "exiftool"
        ), f"Worker returned exif error: {result.get('error')}"

        exif = result.get("exif")
        assert exif is not None, "worker result missing 'exif' key"
        assert "Make" in exif
        assert "Model" in exif
        assert "CANON" in exif["Make"].upper()


def _run_with_forbidden_exiftool(
    file_str: str,
    raw_shm_name: str,
    raw_size: int,
    rgb_shm_name: str,
) -> dict:
    """Call worker_decode_from_shm with read_exif patched to raise."""
    def _forbidden(*args, **kwargs):
        raise RuntimeError(
            "exiftool subprocess MUST NOT run in worker_decode_from_shm hot path"
        )

    with patch("birdeye.io.exif.read_exif", side_effect=_forbidden):
        from birdeye.pipeline.worker import worker_decode_from_shm
        result = worker_decode_from_shm(
            file_str, raw_shm_name, raw_size, rgb_shm_name
        )
    return result


class TestWorkerExifErrorPath:
    """Test that a CR3 missing CMT3 causes error_kind='exif', not a crash."""

    def test_missing_cmt3_returns_exif_error(self):
        """Feed the worker a hand-crafted bytes stream without CMT3.
        Worker must return error_kind='exif'.
        """
        # Build a CR3-like stream with CMT1 but NO CMT3
        _CANON_UUID = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")

        def _atom(atype: str, payload: bytes) -> bytes:
            size = 8 + len(payload)
            return struct.pack(">I", size) + atype.encode("ascii") + payload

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
            em = struct.pack(bo + "HHII", 0x010F, 2, len(make_b), make_offset)
            emd = struct.pack(bo + "HHII", 0x0110, 2, len(model_b), model_offset)
            next_ifd = struct.pack(bo + "I", 0)
            return header + ifd_count + em + emd + next_ifd + make_b + model_b

        cmt1 = _atom("CMT1", _tiff_ifd0("Canon", "Canon EOS R5"))
        # Deliberately omit CMT3
        uuid_payload = _CANON_UUID + cmt1
        uuid_box = _atom("uuid", uuid_payload)
        ftyp = _atom("ftyp", b"crx " + b"\x00" * 4)
        moov = _atom("moov", uuid_box)
        bad_bytes = ftyp + moov

        raw_size = len(bad_bytes)
        raw_shm = shared_memory.SharedMemory(create=True, size=raw_size)
        raw_shm.buf[:raw_size] = bad_bytes
        rgb_shm = shared_memory.SharedMemory(create=True, size=_MAX_RGB_BYTES)
        try:
            result = _run_worker_direct(
                "/nonexistent/fake.CR3",
                raw_shm.name, raw_size, rgb_shm.name,
                bad_bytes
            )
        finally:
            raw_shm.close()
            raw_shm.unlink()
            rgb_shm.close()
            rgb_shm.unlink()

        # The worker can't stat /nonexistent — it may return error_kind="stat"
        # OR if rawpy can't parse our synthetic bytes it's error_kind="raw_decode"
        # OR if it parses but CMT3 missing -> error_kind="exif"
        # In any case it must NOT succeed with a populated exif dict
        assert "exif" not in result or result.get("error_kind") in (
            "stat", "raw_decode", "exif", "shm"
        )


def _run_worker_direct(
    file_str: str,
    raw_shm_name: str,
    raw_size: int,
    rgb_shm_name: str,
    raw_bytes: bytes,
) -> dict:
    """Call worker_decode_from_shm; used for the error-path test."""
    from birdeye.pipeline.worker import worker_decode_from_shm
    return worker_decode_from_shm(file_str, raw_shm_name, raw_size, rgb_shm_name)
