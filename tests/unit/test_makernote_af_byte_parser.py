"""Unit tests for the MakerNote byte parser (makernote_af.py).

Tests pure-Python struct parsing using synthetic crafted bytes.
No rawpy, no exiftool, no disk I/O.

Spec: .claude/specs/current.md § 10, item 3.
"""

from __future__ import annotations

import struct

import pytest

from birdeye.io.makernote_af import (
    _CANON_UUID,
    MakerNoteParseError,
    _parse_canon_af_blob,
    parse_canon_af,
    parse_make_model,
)

# ---------------------------------------------------------------------------
# Helpers: build minimal synthetic ISOBMFF / TIFF bytes
# ---------------------------------------------------------------------------

def _tiff_ifd0(make: str, model: str) -> bytes:
    """Build a minimal little-endian TIFF stream with IFD0 Make + Model."""
    bo = "<"
    make_b = make.encode("ascii") + b"\x00"
    model_b = model.encode("ascii") + b"\x00"

    # TIFF header: II + magic(42) + IFD0 offset (8)
    header = b"II" + struct.pack(bo + "HI", 42, 8)

    # IFD0 has 2 entries: Make (0x010F) and Model (0x0110)
    n_entries = 2
    # After the IFD: 2 (n) + 2*12 (entries) + 4 (next IFD ptr) = 30
    # Data area starts at offset 8 + 30 = 38
    ifd_start = 8
    data_start = ifd_start + 2 + n_entries * 12 + 4

    make_offset = data_start
    model_offset = make_offset + len(make_b)

    ifd_count = struct.pack(bo + "H", n_entries)
    # tag, type=ASCII(2), count, value_or_offset
    entry_make = struct.pack(bo + "HHII", 0x010F, 2, len(make_b), make_offset)
    entry_model = struct.pack(bo + "HHII", 0x0110, 2, len(model_b), model_offset)
    next_ifd = struct.pack(bo + "I", 0)

    ifd = ifd_count + entry_make + entry_model + next_ifd
    data = make_b + model_b

    return header + ifd + data


def _isobmff_atom(atype: str, payload: bytes) -> bytes:
    """Build an ISOBMFF box: 4-byte size + 4-byte type + payload."""
    size = 8 + len(payload)
    return struct.pack(">I", size) + atype.encode("ascii") + payload


def _canon_uuid_box(children_bytes: bytes) -> bytes:
    """Wrap children bytes in the Canon UUID box."""
    payload = _CANON_UUID + children_bytes
    return _isobmff_atom("uuid", payload)


def _cr3_with_cmt1_cmt3(make: str, model: str,
                          canon_af_dict: dict | None = None,
                          n_points: int = 4) -> bytes:
    """Build a minimal CR3 ISOBMFF byte stream with CMT1 and CMT3.

    CMT1 carries IFD0 with Make/Model.
    CMT3 carries a Canon MakerNote IFD with a synthetic CanonAFInfo2 blob.
    """
    cmt1_payload = _tiff_ifd0(make, model)
    cmt1_atom = _isobmff_atom("CMT1", cmt1_payload)

    if canon_af_dict is not None:
        # Use caller-supplied override (e.g. for size-mismatch test)
        cmt3_payload = _build_cmt3_tiff(canon_af_dict["_raw_blob"])
    else:
        cmt3_payload = _build_cmt3_with_af(n_points=n_points)
    cmt3_atom = _isobmff_atom("CMT3", cmt3_payload)

    uuid_contents = cmt1_atom + cmt3_atom
    uuid_box = _canon_uuid_box(uuid_contents)
    ftyp_atom = _isobmff_atom("ftyp", b"crx " + b"\x00" * 4)
    moov_atom = _isobmff_atom("moov", uuid_box)
    return ftyp_atom + moov_atom


def _build_af_blob(n_points: int = 4,
                   xpos: list[int] | None = None,
                   ypos: list[int] | None = None,
                   canon_w: int = 1024,
                   canon_h: int = 768) -> bytes:
    """Craft a CanonAFInfo2 SHORT[] blob for n_points AF points."""
    bo = "<"
    if xpos is None:
        xpos = [10 * i for i in range(n_points)]
    if ypos is None:
        ypos = [5 * i for i in range(n_points)]

    n_words = (n_points + 15) // 16
    # Build the int16 array:
    # [0] AFInfoSize (bytes), [1] AFAreaMode, [2] NumAFPoints, [3] ValidAFPoints
    # [4] CanonImageWidth, [5] CanonImageHeight, [6] AFImageWidth, [7] AFImageHeight
    # then widths[n], heights[n], xpos[n], ypos[n], in_focus[w], selected[w]
    header = [0, 0, n_points, n_points, canon_w, canon_h, canon_w, canon_h]
    widths = [10] * n_points
    heights = [10] * n_points
    in_focus = [0] * n_words
    selected = [0] * n_words
    # Set first point in focus
    if n_words > 0:
        in_focus[0] = 1

    all_shorts = header + widths + heights + xpos + ypos + in_focus + selected
    total_bytes = len(all_shorts) * 2
    # Patch AFInfoSize (first element) to actual byte count
    all_shorts[0] = total_bytes
    return struct.pack(bo + str(len(all_shorts)) + "H", *all_shorts)


def _build_cmt3_with_af(n_points: int = 4) -> bytes:
    """Build a CMT3 TIFF stream containing a CanonAFInfo2 entry at tag 0x0026."""
    bo = "<"
    blob = _build_af_blob(n_points=n_points)

    # TIFF header: II + magic(42) + IFD0 offset (8)
    header = b"II" + struct.pack(bo + "HI", 42, 8)

    # IFD0 with 1 entry: CanonAFInfo2 (0x0026), type=SHORT(3)
    n_entries = 1
    ifd_start = 8
    data_start = ifd_start + 2 + n_entries * 12 + 4

    blob_count = len(blob) // 2  # number of SHORTs
    blob_offset = data_start

    ifd_count = struct.pack(bo + "H", n_entries)
    # type=3 (SHORT), count=blob_count, value=offset to blob
    entry = struct.pack(bo + "HHII", 0x0026, 3, blob_count, blob_offset)
    next_ifd = struct.pack(bo + "I", 0)

    ifd = ifd_count + entry + next_ifd
    return header + ifd + blob


def _build_cmt3_tiff(blob: bytes) -> bytes:
    """Build a CMT3 TIFF stream wrapping an arbitrary blob."""
    return _build_cmt3_raw(blob)


def _build_cmt3_raw(blob: bytes) -> bytes:
    bo = "<"
    header = b"II" + struct.pack(bo + "HI", 42, 8)
    n_entries = 1
    ifd_start = 8
    data_start = ifd_start + 2 + n_entries * 12 + 4
    blob_count = len(blob) // 2
    blob_offset = data_start
    ifd_count = struct.pack(bo + "H", n_entries)
    entry = struct.pack(bo + "HHII", 0x0026, 3, blob_count, blob_offset)
    next_ifd = struct.pack(bo + "I", 0)
    ifd = ifd_count + entry + next_ifd
    return header + ifd + blob


# ---------------------------------------------------------------------------
# Tests: parse_make_model on synthetic CR3
# ---------------------------------------------------------------------------

class TestParseMakeModelCR3:
    def test_returns_make_and_model(self):
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5")
        make, model = parse_make_model(data)
        assert make == "Canon"
        assert model == "Canon EOS R5"

    def test_sony_arw_tiff_path(self):
        """TIFF header at offset 0 (ARW) -> reads IFD0 Make/Model directly."""
        tiff = _tiff_ifd0("SONY", "ILCE-1")
        # Add ExifIFD pointer to keep the TIFF parseable as a basic IFD;
        # parse_make_model only needs Make/Model so this minimal TIFF is enough.
        make, model = parse_make_model(tiff)
        assert make == "SONY"
        assert model == "ILCE-1"

    def test_raises_on_garbage_bytes(self):
        with pytest.raises(MakerNoteParseError):
            parse_make_model(b"\xff\xfe\xfd\xfc" * 100)

    def test_raises_on_too_short(self):
        with pytest.raises(MakerNoteParseError):
            parse_make_model(b"\x00" * 4)

    def test_raises_on_no_moov(self):
        # Valid ISOBMFF-looking bytes but no moov
        ftyp_atom = _isobmff_atom("ftyp", b"crx " + b"\x00" * 4)
        # Not a TIFF (no II/MM at start), not a valid CR3
        with pytest.raises(MakerNoteParseError):
            parse_make_model(ftyp_atom * 2)

    def test_raises_when_no_canon_uuid(self):
        ftyp_atom = _isobmff_atom("ftyp", b"crx " + b"\x00" * 4)
        # moov with no uuid child at all
        dummy_child = _isobmff_atom("free", b"\x00" * 8)
        moov_atom = _isobmff_atom("moov", dummy_child)
        data = ftyp_atom + moov_atom
        with pytest.raises(MakerNoteParseError):
            parse_make_model(data)


# ---------------------------------------------------------------------------
# Tests: parse_canon_af on synthetic CR3
# ---------------------------------------------------------------------------

class TestParseCanonAF:
    def test_returns_required_keys(self):
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5", n_points=4)
        result = parse_canon_af(data)
        for key in ("CanonImageWidth", "CanonImageHeight", "AFImageWidth",
                    "AFImageHeight", "AFAreaXPositions", "AFAreaYPositions",
                    "AFPointsInFocus", "AFPointsSelected"):
            assert key in result, f"missing key {key!r}"

    def test_dimensions_are_int(self):
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5", n_points=4)
        result = parse_canon_af(data)
        assert isinstance(result["CanonImageWidth"], int)
        assert isinstance(result["CanonImageHeight"], int)
        assert result["CanonImageWidth"] == 1024
        assert result["CanonImageHeight"] == 768

    def test_xpos_format_space_separated(self):
        n = 4
        xpos = [10, 20, 30, 40]
        blob = _build_af_blob(n_points=n, xpos=xpos, ypos=[0]*n)
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5",
                                    canon_af_dict={"_raw_blob": blob}, n_points=n)
        result = parse_canon_af(data)
        tokens = result["AFAreaXPositions"].split()
        assert len(tokens) == n
        assert [int(t) for t in tokens] == xpos

    def test_ypos_format_space_separated(self):
        n = 4
        ypos = [5, 15, 25, 35]
        blob = _build_af_blob(n_points=n, xpos=[0]*n, ypos=ypos)
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5",
                                    canon_af_dict={"_raw_blob": blob}, n_points=n)
        result = parse_canon_af(data)
        tokens = result["AFAreaYPositions"].split()
        assert [int(t) for t in tokens] == ypos

    def test_in_focus_bitmask_words(self):
        n = 4
        blob = _build_af_blob(n_points=n)  # in_focus[0] = 1
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5",
                                    canon_af_dict={"_raw_blob": blob})
        result = parse_canon_af(data)
        tokens = result["AFPointsInFocus"].split()
        # ceil(4/16) = 1 word
        assert len(tokens) == 1
        assert int(tokens[0]) == 1

    def test_no_trailing_whitespace(self):
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5", n_points=4)
        result = parse_canon_af(data)
        for key in ("AFAreaXPositions", "AFAreaYPositions",
                    "AFPointsInFocus", "AFPointsSelected"):
            assert not result[key].endswith(" "), f"{key!r} has trailing space"

    def test_raises_when_no_cmt3(self):
        """CR3 without CMT3 -> MakerNoteParseError."""
        cmt1_payload = _tiff_ifd0("Canon", "Canon EOS R5")
        cmt1_atom = _isobmff_atom("CMT1", cmt1_payload)
        # Omit CMT3 entirely
        uuid_box = _canon_uuid_box(cmt1_atom)
        ftyp_atom = _isobmff_atom("ftyp", b"crx " + b"\x00" * 4)
        moov_atom = _isobmff_atom("moov", uuid_box)
        data = ftyp_atom + moov_atom
        with pytest.raises(MakerNoteParseError, match="CMT3"):
            parse_canon_af(data)

    def test_raises_on_af_size_mismatch(self):
        """CanonAFInfo2 blob with AFInfoSize != len(blob) -> MakerNoteParseError."""
        n = 4
        blob = bytearray(_build_af_blob(n_points=n))
        # Corrupt the AFInfoSize field (first uint16) to a wrong value
        struct.pack_into("<H", blob, 0, 9999)
        blob = bytes(blob)
        data = _cr3_with_cmt1_cmt3("Canon", "Canon EOS R5",
                                    canon_af_dict={"_raw_blob": blob})
        with pytest.raises(MakerNoteParseError, match="size mismatch"):
            parse_canon_af(data)


# ---------------------------------------------------------------------------
# Tests: _parse_canon_af_blob directly (synthetic unit)
# ---------------------------------------------------------------------------

class TestParseCanonAFBlob:
    def test_known_9_point_layout(self):
        n = 9
        xpos = list(range(0, n * 5, 5))  # [0, 5, 10, ..., 40]
        ypos = list(range(0, n * 3, 3))  # [0, 3, 6, ..., 24]
        blob = _build_af_blob(n_points=n, xpos=xpos, ypos=ypos,
                              canon_w=8192, canon_h=5464)
        result = _parse_canon_af_blob(blob, "<")
        assert result["CanonImageWidth"] == 8192
        assert result["CanonImageHeight"] == 5464
        assert len(result["AFAreaXPositions"].split()) == n
        assert len(result["AFAreaYPositions"].split()) == n
        # ceil(9/16) = 1 word
        assert len(result["AFPointsInFocus"].split()) == 1

    def test_large_n_points_1053(self):
        """1053-point layout similar to Canon EOS R5."""
        n = 1053
        blob = _build_af_blob(n_points=n, canon_w=8192, canon_h=5464)
        result = _parse_canon_af_blob(blob, "<")
        assert len(result["AFAreaXPositions"].split()) == n
        assert len(result["AFPointsInFocus"].split()) == (n + 15) // 16  # 66

    def test_raises_on_too_short_blob(self):
        with pytest.raises(MakerNoteParseError, match="too short"):
            _parse_canon_af_blob(b"\x00" * 8, "<")

    def test_raises_on_zero_n_points(self):
        blob = bytearray(32)
        # AFInfoSize=32, AFAreaMode=0, NumAFPoints=0
        struct.pack_into("<HHH", blob, 0, 32, 0, 0)
        with pytest.raises(MakerNoteParseError, match="NumAFPoints"):
            _parse_canon_af_blob(bytes(blob), "<")


# ---------------------------------------------------------------------------
# Tests: atom walk depth / visit budget
# ---------------------------------------------------------------------------

class TestAtomWalkBudget:
    def test_depth_budget_exceeded(self):
        """Deeply nested atoms trigger the depth-budget guard."""
        from birdeye.io.makernote_af import _MAX_ATOM_DEPTH, _walk_atoms
        # Build a deeply-nested chain of atoms (depth > _MAX_ATOM_DEPTH)
        # by creating a blob that recurses when descend() is called
        # We test it indirectly: start a walk at a fabricated region
        # with content that itself has children deeper than the limit.
        # The simplest way: just check that MakerNoteParseError is raised
        # when depth parameter is already at the limit.
        data = _isobmff_atom("test", b"\x00" * 8)
        visited = [0]
        with pytest.raises(MakerNoteParseError, match="depth budget"):
            _walk_atoms(data, 0, len(data), depth=_MAX_ATOM_DEPTH + 1,
                        visited=visited)

    def test_visit_budget_exceeded(self):
        """More than _MAX_ATOMS_VISITED atoms triggers visit-budget guard."""
        from birdeye.io.makernote_af import _MAX_ATOMS_VISITED, _walk_atoms
        # Build _MAX_ATOMS_VISITED+1 tiny atoms in a flat list
        tiny = _isobmff_atom("free", b"")  # 8 bytes
        data = tiny * (_MAX_ATOMS_VISITED + 2)
        visited = [0]
        with pytest.raises(MakerNoteParseError, match="visit budget"):
            _walk_atoms(data, 0, len(data), depth=0, visited=visited)


# ---------------------------------------------------------------------------
# Error path: random garbage input
# ---------------------------------------------------------------------------

class TestGarbageInput:
    @pytest.mark.parametrize("seed", [0, 1, 42, 99, 255])
    def test_random_garbage_raises_makernote_parse_error(self, seed):
        """Any garbage bytes MUST raise MakerNoteParseError, not a raw exception."""
        import numpy as np
        rng = np.random.default_rng(seed)
        garbage = bytes(rng.integers(0, 256, 512, dtype=np.uint8))
        with pytest.raises(MakerNoteParseError):
            parse_make_model(garbage)

    def test_empty_bytes_raises(self):
        with pytest.raises(MakerNoteParseError):
            parse_make_model(b"")

    def test_very_short_bytes_raises(self):
        with pytest.raises(MakerNoteParseError):
            parse_make_model(b"\x00" * 10)
