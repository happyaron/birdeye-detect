"""Locate the embedded full-resolution JPEG preview inside CR3 / ARW files.

Pure stdlib (``struct``, ``os``); no rawpy, no PIL. The locator reads at
most a small head region (≤256 KB by default) and returns the byte
offset + length of the preview JPEG, so the Mode B reader can issue a
single ``pread`` for the preview bytes instead of pulling the whole RAW
file off disk.

CR3 layout (verified empirically on every Canon R5 file under
``examples/raw/``): ``ftyp -> moov -> trak[0] -> mdia/minf/stbl/{stsd,
stco|co64,stsz}``. The first sample of trak[0]'s chunk is a plain JPEG
(starts with ``ff d8 ff``) despite the ``stsd`` format code reading
``CRAW``.

ARW layout: TIFF; IFD0 carries (tag 0x0201 JPEGInterchangeFormat,
0x0202 JPEGInterchangeFormatLength). The thumbnail IFD reachable via
IFD0's NextIFD pointer may carry a larger preview; we scan both and
pick the larger.

Every failure mode returns ``None`` — the caller treats a None
locator result as a fall-through signal, never as an error.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_HEAD_READ_BYTES = 262144  # 256 KB
_JPEG_SOI = b"\xff\xd8\xff"

_MAX_ATOM_DEPTH = 6
_MAX_ATOMS_VISITED = 256


@dataclass(frozen=True)
class PreviewLocation:
    """Result of locating the embedded full-res JPEG preview."""

    offset: int
    size: int
    container: Literal["cr3", "arw"]


class PreviewLocatorError(Exception):
    """Container parsed OK but no preview JPEG found.

    Locator functions catch this internally and surface ``None`` to
    callers; the exception type exists for white-box unit testing.
    """


# ---------------------------------------------------------------------------
# CR3 (ISOBMFF) walker
# ---------------------------------------------------------------------------


def _walk_atoms(
    data: bytes | memoryview,
    start: int,
    end: int,
    depth: int,
    visited: list[int],
    tolerate_truncation: bool = False,
) -> list[tuple[str, int, int, int]]:
    """Return [(atom_type, header_start, payload_start, payload_end), ...]
    for the direct children of [start, end). Bounded recursion / visits.

    When *tolerate_truncation* is True (used at the top level when we may
    only have read a head region of the file), an atom whose declared
    size extends past *end* is recorded as far as we can see and the walk
    stops; we don't raise. Nested walks set this to False because their
    container's bytes are fully present in the head.
    """
    if depth > _MAX_ATOM_DEPTH:
        raise PreviewLocatorError("atom-walk depth budget exceeded")
    children: list[tuple[str, int, int, int]] = []
    pos = start
    while pos + 8 <= end:
        visited[0] += 1
        if visited[0] > _MAX_ATOMS_VISITED:
            raise PreviewLocatorError("atom-walk visit budget exceeded")
        size = struct.unpack_from(">I", data, pos)[0]
        atype = bytes(data[pos + 4:pos + 8]).decode("ascii", errors="replace")
        header_len = 8
        if size == 1:
            if pos + 16 > end:
                if tolerate_truncation:
                    break
                raise PreviewLocatorError("truncated 64-bit atom header")
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header_len = 16
        elif size == 0:
            size = end - pos
        if size < header_len:
            raise PreviewLocatorError(f"atom {atype!r} declared smaller than header")
        if pos + size > end:
            if tolerate_truncation:
                # Atom claims to extend past what we have. Stop scanning
                # but don't bail — earlier children we already recorded
                # are still valid.
                break
            raise PreviewLocatorError(f"atom {atype!r} extends past container")
        children.append((atype, pos, pos + header_len, pos + size))
        pos += size
    return children


def _find_first(
    children: list[tuple[str, int, int, int]], atom: str
) -> tuple[str, int, int, int] | None:
    for c in children:
        if c[0] == atom:
            return c
    return None


def _find_all(
    children: list[tuple[str, int, int, int]], atom: str
) -> list[tuple[str, int, int, int]]:
    return [c for c in children if c[0] == atom]


def _locate_cr3(
    head: bytes | memoryview, file_size: int
) -> PreviewLocation | None:
    """Walk moov -> trak[0] -> mdia/minf/stbl/{stsz, stco|co64}.

    Verifies the preview offset is inside the file, and (when the offset
    falls inside the head we already read) that the bytes start with the
    JPEG SOI magic.
    """
    visited = [0]
    top = _walk_atoms(
        head, 0, len(head), depth=0, visited=visited, tolerate_truncation=True
    )
    moov = _find_first(top, "moov")
    if moov is None:
        return None
    moov_children = _walk_atoms(head, moov[2], moov[3], depth=1, visited=visited)
    traks = _find_all(moov_children, "trak")
    if not traks:
        return None

    # Iterate trak[0] (per spec § 5.1 / § 8); if it doesn't yield a JPEG-SOI
    # preview, walk the remaining traks and pick the largest one whose
    # first-sample bytes start with the JPEG SOI. None of the example
    # fixtures triggers the second case, but the edge case is documented.
    best: PreviewLocation | None = None
    for trak in traks:
        loc = _locate_trak_preview(head, trak, file_size, visited)
        if loc is None:
            continue
        if best is None or loc.size > best.size:
            best = loc
        # Per the spec's "trak[0] + SOI sniff" approach, we prefer trak[0]
        # whenever it has a usable preview. Stop at the first hit.
        if trak is traks[0]:
            return loc
    return best


def _locate_trak_preview(
    head: bytes | memoryview,
    trak: tuple[str, int, int, int],
    file_size: int,
    visited: list[int],
) -> PreviewLocation | None:
    trak_children = _walk_atoms(head, trak[2], trak[3], depth=2, visited=visited)
    mdia = _find_first(trak_children, "mdia")
    if mdia is None:
        return None
    mdia_children = _walk_atoms(head, mdia[2], mdia[3], depth=3, visited=visited)
    minf = _find_first(mdia_children, "minf")
    if minf is None:
        return None
    minf_children = _walk_atoms(head, minf[2], minf[3], depth=4, visited=visited)
    stbl = _find_first(minf_children, "stbl")
    if stbl is None:
        return None
    stbl_children = _walk_atoms(head, stbl[2], stbl[3], depth=5, visited=visited)
    stsz = _find_first(stbl_children, "stsz")
    if stsz is None:
        return None
    co = _find_first(stbl_children, "co64") or _find_first(stbl_children, "stco")
    if co is None:
        return None

    # stsz: version(1) + flags(3) + sample_size(4) + sample_count(4) + [sizes…]
    ss = stsz[2]
    if ss + 12 > len(head):
        return None
    sample_size = struct.unpack_from(">I", head, ss + 4)[0]
    sample_count = struct.unpack_from(">I", head, ss + 8)[0]
    if sample_count == 0:
        return None
    if sample_size != 0:
        first_size = sample_size
    else:
        if ss + 16 > len(head):
            return None
        first_size = struct.unpack_from(">I", head, ss + 12)[0]
    if first_size <= 0:
        return None

    # stco/co64: version(1) + flags(3) + entry_count(4) + offsets[…]
    co_start = co[2]
    if co_start + 8 > len(head):
        return None
    if co[0] == "co64":
        if co_start + 16 > len(head):
            return None
        first_off = struct.unpack_from(">Q", head, co_start + 8)[0]
    else:
        if co_start + 12 > len(head):
            return None
        first_off = struct.unpack_from(">I", head, co_start + 8)[0]

    if first_off <= 0 or first_off + first_size > file_size:
        return None

    # SOI sniff when the offset already lives inside the head we read.
    if first_off + 3 <= len(head):
        if bytes(head[first_off:first_off + 3]) != _JPEG_SOI:
            return None
    # Else: we'll verify at preview read time; locator returns the location
    # under the assumption (Canon convention) that trak[0] is JPEG.

    return PreviewLocation(
        offset=int(first_off), size=int(first_size), container="cr3"
    )


# ---------------------------------------------------------------------------
# ARW (TIFF) walker — best-effort, not fixture-validated. See spec § 5.2.
# ---------------------------------------------------------------------------


_TIFF_LE = b"II"
_TIFF_BE = b"MM"


def _locate_arw(
    head: bytes | memoryview, file_size: int
) -> PreviewLocation | None:
    if len(head) < 8:
        return None
    bom = bytes(head[:2])
    if bom == _TIFF_LE:
        bo = "<"
    elif bom == _TIFF_BE:
        bo = ">"
    else:
        return None
    magic = struct.unpack_from(bo + "H", head, 2)[0]
    if magic != 42:
        return None
    ifd0_off = struct.unpack_from(bo + "I", head, 4)[0]

    best: tuple[int, int] | None = None  # (offset, size)
    ifd_off = ifd0_off
    seen_ifds = 0
    while ifd_off != 0 and seen_ifds < 4:
        seen_ifds += 1
        pair = _scan_ifd_for_jpeg(head, ifd_off, bo)
        if pair is not None:
            off, size = pair
            if off + size <= file_size and size > 0:
                if best is None or size > best[1]:
                    best = (off, size)
        # NextIFD pointer immediately follows the entries block.
        next_off = _read_next_ifd_offset(head, ifd_off, bo)
        if next_off is None or next_off == ifd_off:
            break
        ifd_off = next_off

    if best is None:
        return None
    return PreviewLocation(
        offset=int(best[0]), size=int(best[1]), container="arw"
    )


def _read_next_ifd_offset(
    head: bytes | memoryview, ifd_off: int, bo: str
) -> int | None:
    if ifd_off + 2 > len(head):
        return None
    n = struct.unpack_from(bo + "H", head, ifd_off)[0]
    tail = ifd_off + 2 + 12 * n
    if tail + 4 > len(head):
        return None
    return int(struct.unpack_from(bo + "I", head, tail)[0])


def _scan_ifd_for_jpeg(
    head: bytes | memoryview, ifd_off: int, bo: str
) -> tuple[int, int] | None:
    if ifd_off + 2 > len(head):
        return None
    n = struct.unpack_from(bo + "H", head, ifd_off)[0]
    if ifd_off + 2 + 12 * n > len(head):
        return None
    jpeg_off: int | None = None
    jpeg_len: int | None = None
    pos = ifd_off + 2
    for _ in range(n):
        tag, _typ, _count, val = struct.unpack_from(bo + "HHII", head, pos)
        pos += 12
        if tag == 0x0201:
            jpeg_off = int(val)
        elif tag == 0x0202:
            jpeg_len = int(val)
    if jpeg_off is None or jpeg_len is None or jpeg_len <= 0:
        return None
    return jpeg_off, jpeg_len


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def locate_preview_jpeg_from_bytes(
    head_bytes: bytes | memoryview, file_size: int
) -> PreviewLocation | None:
    """Locate the embedded full-res JPEG given only the head region.

    Returns ``None`` for any failure (unsupported container, malformed
    bytes, missing offsets, SOI sniff mismatch, offset past EOF).
    Never raises on malformed input.
    """
    if not head_bytes or file_size <= 0:
        return None
    head = head_bytes
    try:
        if bytes(head[:4]) == b"\x00\x00\x00\x18" or bytes(head[4:8]) == b"ftyp":
            # ISOBMFF / CR3 (ftyp atom at offset 0 with size 24 on every
            # Canon CR3 in the fixture set; the second check covers atoms
            # with non-24 size too).
            return _locate_cr3(head, file_size)
        if bytes(head[:2]) in (_TIFF_LE, _TIFF_BE):
            return _locate_arw(head, file_size)
    except PreviewLocatorError:
        return None
    except (struct.error, IndexError, ValueError):
        return None
    return None


def locate_preview_jpeg(
    path: Path, head_read_bytes: int = DEFAULT_HEAD_READ_BYTES
) -> PreviewLocation | None:
    """Open *path*, read the head, locate the preview. Never raises.

    Reads at most *head_read_bytes* from offset 0 — the locator must
    NOT touch the rest of the file (criterion 13).
    """
    path = Path(path)
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size <= 0:
        return None
    try:
        with open(path, "rb") as f:
            head = f.read(head_read_bytes)
    except OSError:
        return None
    return locate_preview_jpeg_from_bytes(head, size)


__all__ = [
    "PreviewLocation",
    "PreviewLocatorError",
    "DEFAULT_HEAD_READ_BYTES",
    "locate_preview_jpeg",
    "locate_preview_jpeg_from_bytes",
]
