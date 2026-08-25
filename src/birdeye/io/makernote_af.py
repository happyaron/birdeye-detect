"""In-process MakerNote byte parsers for Canon CR3 and Sony ARW.

Replaces the per-worker exiftool subprocess call in the seq-io batch hot
path. Pure stdlib (struct + bytes slicing). Never opens files, never
spawns subprocesses, never imports rawpy.

Output shape matches what ``io/exif.py::read_exif`` produced for the
keys the consumers in ``af/canon.py`` and ``af/sony.py`` actually read
(see ``.claude/specs/current.md`` § 3 audit table for the full list).
"""

from __future__ import annotations

import struct
from typing import Any


class MakerNoteParseError(Exception):
    """Bytes did not contain the expected MakerNote structure."""


# Canon's UUID atom inside the CR3 ``moov`` carrying CMT1..CMT4 streams.
_CANON_UUID = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")

# Top-level atom walk caps — both depth and visit count are bounded so a
# malformed file can't hang the worker.
_MAX_ATOM_DEPTH = 6
_MAX_ATOMS_VISITED = 256

# TIFF type → element size in bytes.
_TIFF_TYPE_SIZE: dict[int, int] = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    7: 1,   # UNDEFINED
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
}


# ----------------------------------------------------------------------------
# ISOBMFF (CR3) atom walk
# ----------------------------------------------------------------------------


def _walk_atoms(data: bytes | memoryview, start: int, end: int, depth: int,
                visited: list[int], tolerate_truncation: bool = False,
                ) -> dict[str, tuple[int, int]]:
    """Return a mapping of atom type → (payload_start, payload_end) for the
    direct children of the region ``[start, end)``.

    Recursion is bounded by ``_MAX_ATOM_DEPTH``; total atoms visited is
    bounded by ``_MAX_ATOMS_VISITED`` shared across the whole walk.

    When *tolerate_truncation* is True (used at the file top level when
    we may be walking only the head region of a multi-MB file), an atom
    whose declared size extends past *end* terminates the walk without
    raising — atoms already collected before the truncated one are
    still returned.
    """
    if depth > _MAX_ATOM_DEPTH:
        raise MakerNoteParseError("atom-walk depth budget exceeded")

    children: dict[str, tuple[int, int]] = {}
    pos = start
    while pos + 8 <= end:
        visited[0] += 1
        if visited[0] > _MAX_ATOMS_VISITED:
            raise MakerNoteParseError("atom-walk visit budget exceeded")
        size = struct.unpack_from(">I", data, pos)[0]
        atype = bytes(data[pos + 4:pos + 8]).decode("ascii", errors="replace")
        header_len = 8
        if size == 1:
            if pos + 16 > end:
                if tolerate_truncation:
                    break
                raise MakerNoteParseError("truncated 64-bit atom header")
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header_len = 16
        elif size == 0:
            size = end - pos
        if size < header_len:
            raise MakerNoteParseError(f"atom {atype!r} declared smaller than header")
        if pos + size > end:
            if tolerate_truncation:
                break
            raise MakerNoteParseError(f"atom {atype!r} extends past container")

        payload_start = pos + header_len
        payload_end = pos + size
        # The caller might want either the direct payload or to descend; we
        # record the payload range here. If two atoms share a type we keep
        # the first (Canon never duplicates CMTn within the uuid box).
        children.setdefault(atype, (payload_start, payload_end))
        pos = payload_end
    return children


def _find_canon_cmt(data: bytes | memoryview) -> dict[str, tuple[int, int]]:
    """Locate the CMT1/CMT3 atoms inside the Canon UUID box. Returns a dict
    keyed by atom type with (start, end) payload ranges.

    Raises ``MakerNoteParseError`` if the container isn't a CR3 / doesn't
    contain the Canon UUID box.
    """
    n = len(data)
    visited = [0]
    top = _walk_atoms(
        data, 0, n, depth=0, visited=visited, tolerate_truncation=True
    )
    moov = top.get("moov")
    if moov is None:
        raise MakerNoteParseError("no moov atom (not a CR3?)")
    # Find the Canon uuid box: each uuid atom payload begins with 16 bytes
    # of UUID. There can be multiple uuid boxes; we want the Canon one.
    uuid_start = uuid_end = None
    pos = moov[0]
    end = moov[1]
    while pos + 8 <= end:
        visited[0] += 1
        if visited[0] > _MAX_ATOMS_VISITED:
            raise MakerNoteParseError("atom-walk visit budget exceeded")
        size = struct.unpack_from(">I", data, pos)[0]
        atype = bytes(data[pos + 4:pos + 8])
        header_len = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header_len = 16
        elif size == 0:
            size = end - pos
        if size < header_len or pos + size > end:
            raise MakerNoteParseError("uuid atom extends past moov")
        if atype == b"uuid" and pos + header_len + 16 <= pos + size:
            uuid_bytes = bytes(data[pos + header_len:pos + header_len + 16])
            if uuid_bytes == _CANON_UUID:
                uuid_start = pos + header_len + 16
                uuid_end = pos + size
                break
        pos += size

    if uuid_start is None:
        raise MakerNoteParseError("no Canon UUID box inside moov")

    return _walk_atoms(data, uuid_start, uuid_end, depth=2, visited=visited)


# ----------------------------------------------------------------------------
# TIFF IFD walk
# ----------------------------------------------------------------------------


def _parse_tiff_header(data: bytes | memoryview, base: int) -> tuple[str, int]:
    """Return (byte-order code for struct, offset of IFD0 from ``base``)."""
    if base + 8 > len(data):
        raise MakerNoteParseError("TIFF header truncated")
    bom = bytes(data[base:base + 2])
    if bom == b"II":
        bo = "<"
    elif bom == b"MM":
        bo = ">"
    else:
        raise MakerNoteParseError(f"bad TIFF byte order mark {bom!r}")
    magic = struct.unpack_from(bo + "H", data, base + 2)[0]
    if magic != 42:
        raise MakerNoteParseError(f"bad TIFF magic {magic}")
    ifd0_off = struct.unpack_from(bo + "I", data, base + 4)[0]
    return bo, ifd0_off


def _read_ifd(data: bytes | memoryview, base: int, ifd_off: int,
              bo: str) -> list[tuple[int, int, int, int]]:
    """Read a TIFF IFD at ``base + ifd_off``. Returns list of
    (tag, type, count, value_or_offset). Offsets remain relative to ``base``.
    """
    pos = base + ifd_off
    if pos + 2 > len(data):
        raise MakerNoteParseError("IFD count truncated")
    n = struct.unpack_from(bo + "H", data, pos)[0]
    pos += 2
    entries: list[tuple[int, int, int, int]] = []
    if pos + 12 * n > len(data):
        raise MakerNoteParseError("IFD entries truncated")
    for _ in range(n):
        tag, typ, count, val = struct.unpack_from(bo + "HHII", data, pos)
        entries.append((tag, typ, count, val))
        pos += 12
    return entries


def _entry_bytes(data: bytes | memoryview, base: int,
                 entry: tuple[int, int, int, int], bo: str) -> bytes:
    """Return the raw bytes referenced by an IFD entry. When the payload
    fits in the 4-byte inline value field it's read from there; otherwise
    from ``base + value_offset``.
    """
    _tag, typ, count, val = entry
    elem_size = _TIFF_TYPE_SIZE.get(typ)
    if elem_size is None:
        raise MakerNoteParseError(f"unsupported TIFF type {typ}")
    total = elem_size * count
    if total <= 4:
        # Inline. Reconstruct the 4-byte field in the IFD's byte order.
        buf = struct.pack(bo + "I", val)
        return buf[:total]
    off = base + val
    if off + total > len(data):
        raise MakerNoteParseError("IFD entry value extends past TIFF stream")
    return bytes(data[off:off + total])


def _read_ascii(data: bytes | memoryview, base: int,
                entry: tuple[int, int, int, int], bo: str) -> str:
    raw = _entry_bytes(data, base, entry, bo)
    return raw.rstrip(b"\x00").decode("ascii", errors="replace")


def _find_entry(entries: list[tuple[int, int, int, int]], tag: int
                ) -> tuple[int, int, int, int] | None:
    for e in entries:
        if e[0] == tag:
            return e
    return None


# ----------------------------------------------------------------------------
# Public: Make/Model
# ----------------------------------------------------------------------------


def _read_make_model_from_tiff(data: bytes | memoryview, base: int
                               ) -> tuple[str, str]:
    bo, ifd0_off = _parse_tiff_header(data, base)
    entries = _read_ifd(data, base, ifd0_off, bo)
    make_e = _find_entry(entries, 0x010F)
    model_e = _find_entry(entries, 0x0110)
    if make_e is None or model_e is None:
        raise MakerNoteParseError("IFD0 missing Make/Model")
    return _read_ascii(data, base, make_e, bo), _read_ascii(data, base, model_e, bo)


def parse_make_model(raw_bytes: bytes | memoryview) -> tuple[str, str]:
    """Read IFD0 Make (0x010F) and Model (0x0110) from raw bytes.

    Detects CR3 vs TIFF (ARW) by the first 4 bytes.
    """
    if len(raw_bytes) < 16:
        raise MakerNoteParseError("file too short to be a RAW container")
    head = bytes(raw_bytes[:4])
    if head[:2] in (b"II", b"MM"):
        # TIFF (ARW)
        return _read_make_model_from_tiff(raw_bytes, 0)
    # CR3: ISOBMFF. CMT1 holds IFD0 with Make/Model.
    atoms = _find_canon_cmt(raw_bytes)
    cmt1 = atoms.get("CMT1")
    if cmt1 is None:
        raise MakerNoteParseError("no CMT1 atom inside Canon UUID box")
    return _read_make_model_from_tiff(raw_bytes, cmt1[0])


# ----------------------------------------------------------------------------
# Canon CanonAFInfo2 (CMT3, tag 0x0026)
# ----------------------------------------------------------------------------


def _decode_int16_array(blob: bytes, bo: str, signed: bool, count: int,
                        offset_words: int) -> list[int]:
    """Decode ``count`` int16 / uint16 starting at ``offset_words * 2`` bytes."""
    start = offset_words * 2
    end = start + count * 2
    if end > len(blob):
        raise MakerNoteParseError(
            f"CanonAFInfo2 array of {count} ints overruns blob"
        )
    code = "h" if signed else "H"
    return list(struct.unpack(bo + str(count) + code, blob[start:end]))


def _format_ints(values: list[int]) -> str:
    return " ".join(str(v) for v in values)


def _parse_canon_af_blob(blob: bytes, bo: str) -> dict[str, Any]:
    """Decode the CanonAFInfo2 SHORT[] blob per exiftool's %canonAFInfo2.

    Returns a dict carrying the eight keys the Canon AF adapter consumes.
    """
    if len(blob) < 16:
        raise MakerNoteParseError("CanonAFInfo2 blob too short")
    af_info_size = struct.unpack_from(bo + "H", blob, 0)[0]
    if af_info_size != len(blob):
        # AFInfoSize is in bytes. exiftool's Canon.pm asserts the same; a
        # mismatch is a strong signal we mis-located the tag or the format
        # is unfamiliar.
        raise MakerNoteParseError(
            f"CanonAFInfo2 size mismatch: header says {af_info_size}, blob is {len(blob)}"
        )
    n_points = struct.unpack_from(bo + "H", blob, 4)[0]
    if n_points == 0 or n_points > 4096:
        raise MakerNoteParseError(f"implausible NumAFPoints {n_points}")

    # Width / height fields are stored as SHORT but represent unsigned
    # dimensions (R5: 8192 fits in uint16 — would overflow int16).
    canon_w = struct.unpack_from(bo + "H", blob, 8)[0]
    canon_h = struct.unpack_from(bo + "H", blob, 10)[0]
    af_w = struct.unpack_from(bo + "H", blob, 12)[0]
    af_h = struct.unpack_from(bo + "H", blob, 14)[0]

    # Layout from offset 8 (in int16 units):
    #   widths[n], heights[n], xpos[n], ypos[n], in_focus[w], selected[w]
    # where w = ceil(n / 16).
    n_words = (n_points + 15) // 16
    expected_words = 8 + 4 * n_points + 2 * n_words
    expected_bytes = expected_words * 2
    if expected_bytes > len(blob):
        raise MakerNoteParseError(
            f"CanonAFInfo2 blob {len(blob)} bytes too small for "
            f"{n_points} points (need {expected_bytes})"
        )

    xpos = _decode_int16_array(blob, bo, signed=True, count=n_points,
                               offset_words=8 + 2 * n_points)
    ypos = _decode_int16_array(blob, bo, signed=True, count=n_points,
                               offset_words=8 + 3 * n_points)
    in_focus = _decode_int16_array(blob, bo, signed=False, count=n_words,
                                   offset_words=8 + 4 * n_points)
    selected = _decode_int16_array(blob, bo, signed=False, count=n_words,
                                   offset_words=8 + 4 * n_points + n_words)

    return {
        "CanonImageWidth": int(canon_w),
        "CanonImageHeight": int(canon_h),
        "AFImageWidth": int(af_w),
        "AFImageHeight": int(af_h),
        "AFAreaXPositions": _format_ints(xpos),
        "AFAreaYPositions": _format_ints(ypos),
        "AFPointsInFocus": _format_ints(in_focus),
        "AFPointsSelected": _format_ints(selected),
    }


def parse_canon_af(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Parse Canon CR3 MakerNote CanonAFInfo2 (CMT3 tag 0x0026)."""
    atoms = _find_canon_cmt(raw_bytes)
    cmt3 = atoms.get("CMT3")
    if cmt3 is None:
        raise MakerNoteParseError("no CMT3 atom inside Canon UUID box")
    base = cmt3[0]
    bo, ifd0_off = _parse_tiff_header(raw_bytes, base)
    entries = _read_ifd(raw_bytes, base, ifd0_off, bo)
    af_entry = _find_entry(entries, 0x0026)
    if af_entry is None:
        raise MakerNoteParseError("CanonAFInfo2 tag (0x0026) absent from CMT3")
    blob = _entry_bytes(raw_bytes, base, af_entry, bo)
    return _parse_canon_af_blob(blob, bo)


# ----------------------------------------------------------------------------
# Sony Tag9402 (FocalPlaneAFPointLocation source)
# ----------------------------------------------------------------------------


def _walk_sony_makernote(data: bytes | memoryview) -> tuple[int, str, int]:
    """Locate the Sony MakerNote IFD in an ARW. Returns
    (base_for_offsets, byte_order, ifd_offset_relative_to_base).
    """
    bo0, ifd0_off = _parse_tiff_header(data, 0)
    ifd0 = _read_ifd(data, 0, ifd0_off, bo0)
    exif_ptr = _find_entry(ifd0, 0x8769)
    if exif_ptr is None:
        raise MakerNoteParseError("ARW IFD0 missing ExifIFD pointer (0x8769)")
    exif_ifd_off = exif_ptr[3]
    exif_entries = _read_ifd(data, 0, exif_ifd_off, bo0)
    mn_entry = _find_entry(exif_entries, 0x927C)
    if mn_entry is None:
        raise MakerNoteParseError("ExifIFD missing MakerNote (0x927C)")
    # MakerNote value is an UNDEFINED blob; treat the 4-byte field as an
    # offset relative to the TIFF base when payload > 4 bytes.
    _tag, _typ, count, val = mn_entry
    if count <= 4:
        raise MakerNoteParseError("Sony MakerNote unexpectedly inline")
    mn_start = val  # relative to file start (TIFF base = 0).
    # Some Sony bodies prepend a literal "SONY DSC \x00\x00\x00" (12 bytes)
    # to the MakerNote before the IFD. Others (A1, A1 II) start the IFD
    # immediately. Detect by sniffing for the prefix.
    prefix = bytes(data[mn_start:mn_start + 12])
    if prefix.startswith(b"SONY DSC"):
        # Per exiftool Sony.pm, when this prefix is present the offsets
        # inside the MakerNote IFD are relative to the *MakerNote start*.
        ifd_base = mn_start
        ifd_off = 12
        bo = bo0
    else:
        # Plain IFD layout. Offsets remain relative to file start.
        ifd_base = 0
        ifd_off = mn_start
        bo = bo0
    return ifd_base, bo, ifd_off


# ----------------------------------------------------------------------------
# CMT2 (Canon ExifIFD) — FNumber, ExposureTime, ISO, LensModel
# ----------------------------------------------------------------------------


def _format_shutter_seconds(seconds: float) -> str:
    """Match ``io.exif_from_raw._format_shutter_speed`` so Mode B rows have
    the same string shape libraw-sourced rows do."""
    return repr(float(seconds))


def _read_rational(blob: bytes, bo: str) -> float:
    num, den = struct.unpack(bo + "II", blob[:8])
    if den == 0:
        raise MakerNoteParseError("rational denominator is zero")
    return num / den


def _read_srational(blob: bytes, bo: str) -> float:
    num, den = struct.unpack(bo + "ii", blob[:8])
    if den == 0:
        raise MakerNoteParseError("srational denominator is zero")
    return num / den


def _read_uint(entry: tuple[int, int, int, int], bo: str,
               blob: bytes) -> int:
    _tag, typ, count, val = entry
    if typ in (3,):  # SHORT
        if count >= 1:
            # SHORT inline: low 2 bytes of val (in IFD byte order).
            return int(struct.unpack(bo + "H", struct.pack(bo + "I", val)[:2])[0])
    if typ in (4,):  # LONG
        if count >= 1:
            return int(val)
    if typ in (1,):  # BYTE
        return int(val & 0xFF)
    # For other types, fall back to first blob bytes.
    if len(blob) >= 4:
        return int(struct.unpack(bo + "I", blob[:4])[0])
    if len(blob) >= 2:
        return int(struct.unpack(bo + "H", blob[:2])[0])
    raise MakerNoteParseError(f"cannot read uint from type {typ}")


def _parse_exif_ifd(
    raw_bytes: bytes | memoryview, base: int, bo: str, ifd_off: int
) -> dict[str, Any]:
    """Read FNumber / ExposureTime / ISO / LensModel from a TIFF-style
    ExifIFD that is rooted at offset ``base`` (so all entry offsets are
    relative to ``base``).

    Recognized tags:
      0x829A ExposureTime   (RATIONAL)
      0x829D FNumber        (RATIONAL)
      0x8827 ISO            (SHORT, count >= 1)
      0xA434 LensModel      (ASCII)
      0xA002 ExifImageWidth  (optional)
      0xA003 ExifImageHeight (optional)
    """
    entries = _read_ifd(raw_bytes, base, ifd_off, bo)

    # Also walk the nested ExifIFD pointer if present (tag 0x8769) — some
    # bodies store the actual fields one level down.
    sub_ptr = _find_entry(entries, 0x8769)
    if sub_ptr is not None:
        sub_off = sub_ptr[3]
        try:
            sub_entries = _read_ifd(raw_bytes, base, sub_off, bo)
            entries = entries + sub_entries
        except MakerNoteParseError:
            pass

    out: dict[str, Any] = {}
    fnum_e = _find_entry(entries, 0x829D)
    exp_e = _find_entry(entries, 0x829A)
    iso_e = _find_entry(entries, 0x8827)
    lens_e = _find_entry(entries, 0xA434)
    w_e = _find_entry(entries, 0xA002)
    h_e = _find_entry(entries, 0xA003)

    if fnum_e is not None:
        blob = _entry_bytes(raw_bytes, base, fnum_e, bo)
        try:
            if fnum_e[1] == 5:  # RATIONAL
                out["FNumber"] = float(_read_rational(blob, bo))
            elif fnum_e[1] == 10:  # SRATIONAL
                out["FNumber"] = float(_read_srational(blob, bo))
        except MakerNoteParseError:
            pass

    if exp_e is not None:
        blob = _entry_bytes(raw_bytes, base, exp_e, bo)
        try:
            if exp_e[1] == 5:
                secs = float(_read_rational(blob, bo))
            elif exp_e[1] == 10:
                secs = float(_read_srational(blob, bo))
            else:
                secs = None  # type: ignore[assignment]
            if secs is not None:
                out["ExposureTime"] = _format_shutter_seconds(secs)
        except MakerNoteParseError:
            pass

    if iso_e is not None:
        blob = _entry_bytes(raw_bytes, base, iso_e, bo)
        try:
            out["ISO"] = int(_read_uint(iso_e, bo, blob))
        except MakerNoteParseError:
            pass

    if lens_e is not None and lens_e[1] == 2:
        try:
            out["LensModel"] = _read_ascii(raw_bytes, base, lens_e, bo)
        except MakerNoteParseError:
            pass

    if w_e is not None:
        try:
            blob = _entry_bytes(raw_bytes, base, w_e, bo)
            out["ExifImageWidth"] = int(_read_uint(w_e, bo, blob))
        except MakerNoteParseError:
            pass
    if h_e is not None:
        try:
            blob = _entry_bytes(raw_bytes, base, h_e, bo)
            out["ExifImageHeight"] = int(_read_uint(h_e, bo, blob))
        except MakerNoteParseError:
            pass
    return out


def parse_canon_exif_ifd(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Read FNumber / ExposureTime / ISO / LensModel from CMT2 (Canon's
    ExifIFD) inside a CR3.

    Raises ``MakerNoteParseError`` if CMT2 is absent or any of the three
    core fields (FNumber, ExposureTime, ISO) is missing — the Mode B
    pipeline treats this as "fall through to full mode for this file"
    rather than emit a row with partial EXIF (spec § 5.4).
    """
    atoms = _find_canon_cmt(raw_bytes)
    cmt2 = atoms.get("CMT2")
    if cmt2 is None:
        raise MakerNoteParseError("no CMT2 atom inside Canon UUID box")
    base = cmt2[0]
    bo, ifd0_off = _parse_tiff_header(raw_bytes, base)
    out = _parse_exif_ifd(raw_bytes, base, bo, ifd0_off)
    for required in ("FNumber", "ExposureTime", "ISO"):
        if required not in out:
            raise MakerNoteParseError(
                f"CMT2 missing required tag {required}"
            )
    return out


def parse_sony_exif_ifd(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Read FNumber / ExposureTime / ISO / LensModel from an ARW ExifIFD.

    TODO(sony-fixture): unvalidated; ARW is best-effort in this repo.
    Raises ``MakerNoteParseError`` on any missing required field.
    """
    bo, ifd0_off = _parse_tiff_header(raw_bytes, 0)
    ifd0 = _read_ifd(raw_bytes, 0, ifd0_off, bo)
    exif_ptr = _find_entry(ifd0, 0x8769)
    if exif_ptr is None:
        raise MakerNoteParseError("ARW IFD0 missing ExifIFD pointer (0x8769)")
    exif_off = exif_ptr[3]
    out = _parse_exif_ifd(raw_bytes, 0, bo, exif_off)
    for required in ("FNumber", "ExposureTime", "ISO"):
        if required not in out:
            raise MakerNoteParseError(
                f"ARW ExifIFD missing required tag {required}"
            )
    return out


def parse_sony_af(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Parse Sony ARW MakerNote for FocalPlaneAFPointLocation.

    TODO(sony-fixture): no ARW fixture exists in ``examples/raw/`` at the
    time of writing. Body-specific Tag9402 X/Y offsets follow exiftool's
    Sony.pm %Tag9402 documentation; the implementation must be validated
    against a real ARW before it ships to production batch runs.
    """
    base, bo, ifd_off = _walk_sony_makernote(raw_bytes)
    entries = _read_ifd(raw_bytes, base, ifd_off, bo)
    tag_9402 = _find_entry(entries, 0x9402)
    if tag_9402 is None:
        raise MakerNoteParseError("Sony MakerNote missing Tag9402")
    blob = _entry_bytes(raw_bytes, base, tag_9402, bo)
    # Per exiftool Sony.pm %Tag9402, FocalPlaneAFPointLocation lives at
    # offsets 0x04 (X) and 0x06 (Y) for A7/A9-class bodies — two SHORTs.
    # A1 / A1 II override these in subtables; without a fixture we use
    # the documented defaults and fail fast if the values are implausible.
    if len(blob) < 8:
        raise MakerNoteParseError("Tag9402 blob too short for AF point")
    x, y = struct.unpack_from(bo + "HH", blob, 4)
    if x == 0 and y == 0:
        raise MakerNoteParseError("Tag9402 reports no AF point")
    return {"FocalPlaneAFPointLocation": f"{int(x)} {int(y)}"}
