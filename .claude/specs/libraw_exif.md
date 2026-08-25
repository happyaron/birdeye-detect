# Feature: Eliminate exiftool from the seq-io batch hot path

## Goal

Replace the per-worker `exiftool` subprocess call (`io/exif.py::read_exif`) in the seq-io batch hot path with a two-source EXIF builder: (a) values libraw already decoded into `rawpy.RawPy.other` / `.lens` / `.sizes` / `.color_desc`, and (b) a small in-process MakerNote byte parser that reads the raw bytes already sitting in the `raw_shm` slot. The seq-io decode worker must end up making **zero `exiftool` subprocess calls per file** during a healthy run, lifting the HDD reader from ~91 MB/s toward the disk's ~150 MB/s sequential rate by removing the second concurrent read stream documented in `docs/PERFORMANCE.md` § 5.

## Non-goals

- No change to `birdeye check FILE` (single-image): keeps calling `io/exif.py::read_exif` exactly as today. Phase 1 surface is frozen.
- No change to the oversized-ARW fallback (`worker_decode`, the >128 MB path that opens the file itself): keeps `read_exif`. Rare path, not the bottleneck.
- No new fallback to spawn `exiftool` in workers when the byte parser fails — the file is skipped instead.
- No change to focus-score math, AF adapter logic, output schemas, exit codes, CLI flags, or the `EXIF dict` consumer surface.
- No removal of the `exiftool` binary / `pyexiftool` dependency from the project. They remain required for `birdeye check` and the oversized-ARW path.

## Hard constraints (reviewer enforces)

1. **Focus-score parity.** `tests/unit/test_focus_score_baseline.py` (9 baselined CR3s under `examples/raw/`) must continue to pass with `|delta| < 1e-6` for every example. Tester runs this against the seq-io batch path with `--workers ≥ 2` on the same examples *and* against the single-image `check_focus` path (which uses the legacy exiftool reader, so its result is the locked-in oracle).
2. **EXIF dict shape preserved.** Every key currently read by `core/check.py`, `af/adapter.py`, `af/canon.py`, `af/sony.py` must still be present in the new dict with the same Python type and same string-format convention. See § 3 for the audit table; that table is the reviewer's checklist.
3. **AF point fidelity.** `extract_af_point(exif)` must return an `AFPoint` with bit-identical `(x, y, frame_w, frame_h, source)` to today's output, for every example RAW, under the new EXIF source. Tested by direct adapter comparison plus the focus-score baseline (which depends on the AF point).
4. **No exiftool fallback in workers.** If the byte parser raises or returns the error sentinel, the worker returns `{"error": ..., "error_kind": "exif"}` and the file is counted as skipped (existing counter semantics). The worker MUST NOT spawn `exiftool` to recover. Reviewer greps `worker.py` and `io/makernote_af.py` for `read_exif`, `exiftool`, `ExifTool` — must find zero hits in the `worker_decode_from_shm` call graph.
5. **`metrics/` does no I/O.** Byte parsing lives in `io/`, never in `metrics/`. The new module is `src/birdeye/io/makernote_af.py`.
6. **Channel order RGB end-to-end, coordinates `(x, y)` top-left origin** per CLAUDE.md.
7. **All 236 existing tests pass** plus the focus-score baseline plus the new unit tests the tester will add for the byte parser.
8. **Single-image `birdeye check FILE` path unchanged.** `core/check.py::check_focus` still calls `read_exif(path)`. Not refactored.
9. **Oversized-ARW fallback (`worker_decode`) unchanged.** Still calls `read_exif(path)`. Documented as the surviving non-hot-path use of exiftool in workers.

## 3. Consumed-EXIF-key audit

Every key the codebase reads from `exif[...]` / `exif.get(...)` and its new provenance under this change. Reviewer cross-checks this table against `src/birdeye/{af,core,output,suggest,detect}` greps; any miss is a blocker.

Provenance legend:
- `rawpy.other` = `RawPy.other` namedtuple (libraw `imgdata.other`)
- `rawpy.lens` = `RawPy.lens` namedtuple
- `rawpy.sizes` = `RawPy.sizes` namedtuple (raw_width / raw_height etc.)
- `idata` = libraw `imgdata.idata.make` / `.model` — exposed by reading the first IFD0 entries (Make/Model TIFF tags 0x010F / 0x0110) from the `CMT1` atom inside CR3, or IFD0 of the ARW TIFF. Implemented in `makernote_af.py` to avoid depending on libraw C API surface that rawpy doesn't re-export.
- `maker_af` = `io/makernote_af.py` byte parser

| Key                        | Consumed by                                         | Current source (exiftool)               | New source                                                                                  | Type    | Notes |
|----------------------------|-----------------------------------------------------|-----------------------------------------|----------------------------------------------------------------------------------------------|---------|-------|
| `Make`                     | `af/adapter.py` (vendor dispatch), `core/check.py`  | EXIF `Make` (IFD0 tag 0x010F)           | `idata` (parsed from IFD0 in `makernote_af.py`)                                              | `str`   | Compared by `.upper()` substring; "CANON" / "SONY" must match. Today: `'Canon'` / `'SONY'`. |
| `Model`                    | `af/adapter.py`, `af/canon.py::is_supported_canon`, `af/sony.py::is_supported_sony`, `core/check.py` | EXIF `Model` (IFD0 tag 0x0110) | `idata`              | `str`   | Adapter does `.upper()` substring on `SUPPORTED_MODELS` ("EOS R5", "EOS R7", "ILCE-1", "ILCE-1M2"). Today: `'Canon EOS R5'`. |
| `LensModel`                | `core/check.py` (lens field)                        | EXIF `LensModel`                        | `rawpy.lens.model`                                                                           | `str`   | Confirmed populated for Canon RF (e.g. `'RF100-500mm F4.5-7.1 L IS USM'`). |
| `Lens`                     | `core/check.py` (lens fallback)                     | EXIF `Lens` (Canon-only, focal length)  | omitted in new dict                                                                          | —       | `_exif_str` falls through to `LensModel` first; `Lens` was a fallback when LensModel absent. We deliberately drop this fallback — `rawpy.lens.model` is always populated for the supported bodies. Recorded as **explicit assumption A1**. |
| `LensID`                   | `core/check.py` (lens 2nd fallback)                 | MakerNotes `LensID` (Canon numeric ID)  | omitted in new dict                                                                          | —       | Same rationale as `Lens`. Assumption A1. |
| `FNumber`                  | `core/check.py::_exif_float` (aperture field)       | EXIF `FNumber` (numeric mode)           | `rawpy.other.aperture` cast to `float`                                                       | `float` | Today: `7.336…` (exiftool `-n`). rawpy reports `7.0999…`. **These differ** because exiftool sometimes computes effective aperture from `ApertureValue` (APEX), while libraw reads the IFD `FNumber` directly. Reviewer must check this won't change the `result.aperture` value beyond cosmetic; **focus_score is not a function of aperture**, so parity test still passes. Recorded as **explicit assumption A2**. |
| `ApertureValue`            | `core/check.py::_exif_float` (aperture 2nd choice)  | EXIF `ApertureValue`                    | omitted                                                                                      | —       | Only used as fallback after `FNumber`. `rawpy.other.aperture` is always populated. Assumption A1. |
| `ExposureTime`             | `core/check.py::_exif_str` (shutter field)          | EXIF `ExposureTime` (string, numeric mode emits `'0.00246…'`) | `format_shutter(rawpy.other.shutter_speed)` — string `'0.00246078330057593'` form preserved (full repr of float, see § 4.2). | `str`   | Reviewer checks the formatter produces the same string the existing CSV / SQLite tests expect. New helper in `io/exif_from_raw.py` (see § 4.1). |
| `ShutterSpeedValue`        | `core/check.py::_exif_str` (shutter 2nd choice)     | EXIF `ShutterSpeedValue`                | omitted                                                                                      | —       | Fallback only. Assumption A1. |
| `ISO`                      | `core/check.py::_exif_int` (iso field)              | EXIF `ISO` (numeric mode int)           | `int(rawpy.other.iso_speed)`                                                                 | `int`   | rawpy returns `20000.0`, cast to `20000`. |
| `ISOSpeed`, `ISOSpeedRatings` | `core/check.py::_exif_int` (iso fallbacks)       | EXIF                                    | omitted                                                                                      | —       | Fallback only. Assumption A1. |
| `CanonImageWidth`          | `af/canon.py` (1st frame-width source)              | MakerNotes `CanonImageWidth`            | `maker_af` — parsed from CanonAFInfo2 sensor-dim fields (see § 5.4)                          | `int`   | Today: `8192`. Critical for Canon AF coord scaling. |
| `CanonImageHeight`         | `af/canon.py` (1st frame-height source)             | MakerNotes `CanonImageHeight`           | `maker_af` — same source                                                                     | `int`   | Today: `5464`. |
| `AFImageWidth`             | `af/canon.py` (2nd fallback)                        | MakerNotes `AFImageWidth`               | `maker_af` — falls back to same CanonAFInfo2 dims                                            | `int`   | We populate the same value for both keys so the existing fallback chain in `canon.py:102-111` keeps working. |
| `AFImageHeight`            | `af/canon.py` (2nd fallback)                        | MakerNotes `AFImageHeight`              | `maker_af`                                                                                   | `int`   | Same. |
| `ImageWidth`               | `af/canon.py` (3rd fallback) / `af/sony.py` (1st)   | EXIF `ImageWidth`                       | `int(rawpy.sizes.width)` (postprocessed dim, NOT raw_width)                                  | `int`   | Sony only relies on this. For Canon it's a fallback that's not reached when `CanonImageWidth` is set. |
| `ImageHeight`              | `af/canon.py` / `af/sony.py`                        | EXIF `ImageHeight`                      | `int(rawpy.sizes.height)`                                                                    | `int`   | Same. |
| `ExifImageWidth`           | `af/canon.py` / `af/sony.py` (last fallback)        | EXIF `ExifImageWidth`                   | `int(rawpy.sizes.width)` (same value)                                                        | `int`   | We populate both `ImageWidth` and `ExifImageWidth` to keep the fallback chain identical. |
| `ExifImageHeight`          | same                                                | EXIF `ExifImageHeight`                  | `int(rawpy.sizes.height)`                                                                    | `int`   | Same. |
| `SonyRawImageSize`         | `af/sony.py` (last fallback for width)              | MakerNotes `SonyRawImageSize`           | omitted                                                                                      | —       | Fallback only; ImageWidth/Height always populated. Assumption A1. |
| `AFAreaXPositions`         | `af/canon.py`                                       | MakerNotes CanonAFInfo2 (int16[])       | `maker_af` (see § 5.4)                                                                       | `str`   | Format MUST match today: space-separated decimal int16 string, e.g. `'46 0 0 0 ...'` of length `n_points`. `_as_list` (`af/canon.py:30-42`) splits on whitespace, so the string form is what the adapter consumes. |
| `AFAreaYPositions`         | `af/canon.py`                                       | MakerNotes CanonAFInfo2 (int16[])       | `maker_af`                                                                                   | `str`   | Same format. |
| `AFAreaXPosition`          | `af/canon.py` (fallback when `Positions` absent)    | (rare)                                  | omitted                                                                                      | —       | Always populate the plural form. Assumption A1. |
| `AFAreaYPosition`          | `af/canon.py`                                       | (rare)                                  | omitted                                                                                      | —       | Same. |
| `AFPointsInFocus`          | `af/canon.py` (preferred in-focus source)           | MakerNotes CanonAFInfo2 (uint16[] bitmask) | `maker_af`                                                                                | `str`   | Format MUST match: space-separated decimal int values of the 16-bit words, length `ceil(n_points/16)`. e.g. `'1 0 0 0 ...'` of length 66 for 1053 points. See `_parse_in_focus_indices` in `af/canon.py:55-87`. |
| `AFPointsSelected`         | `af/canon.py` (fallback)                            | MakerNotes CanonAFInfo2                 | `maker_af`                                                                                   | `str`   | Same format. |
| `FocalPlaneAFPointLocation`| `af/sony.py`                                        | MakerNotes Sony tag (varies by body)    | `maker_af` (see § 6)                                                                         | `str`   | Format MUST match: `"x y"` pixel coords or `"0.5 0.5"` normalized — parser at `af/sony.py:76-127` accepts both. We emit the **pixel** form, two integers separated by a single space, e.g. `'4096 2732'`. |
| `AFPointSelected`          | `af/sony.py` (legacy zone-name fallback)            | MakerNotes Sony zone name               | omitted                                                                                      | —       | Legacy A7-class fallback. Supported Sony bodies (A1, A1 II) always populate `FocalPlaneAFPointLocation`. Assumption A3. |

**Reviewer checklist.** Grep these patterns and confirm every hit appears above:
```
grep -rn "exif\.get(\|exif\[" src/birdeye/
```
Expected hits: `core/check.py` (5), `af/adapter.py` (2), `af/canon.py` (8), `af/sony.py` (6). Total: 21. If new hits appear, the audit is stale and the spec needs an amendment.

## 4. Module layout + signatures

### 4.1 New module: `src/birdeye/io/exif_from_raw.py`

```python
def build_exif_from_raw(raw_obj: rawpy.RawPy, raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Construct the EXIF dict the worker pipeline expects, from libraw +
    a MakerNote byte parse. Never spawns exiftool. Never opens the file.

    On any parse failure (missing IFD0 Make/Model, missing CanonAFInfo2,
    malformed MakerNote), raises ExifFromRawError. The worker maps that to
    error_kind="exif" and skips the file.

    Pure function: no logging side effects, no file I/O.
    """
```

```python
def _format_shutter_speed(seconds: float) -> str:
    """Reproduce exiftool's numeric-mode ExposureTime string for parity
    with the legacy reader. Returns the full-precision repr of the float,
    e.g. 0.0025 -> '0.00253288975517775'. Matches the actual pre-change
    value captured from examples/raw/4L3A0006.CR3 (§ 3 row 'ExposureTime')."""
```

This module **does** import `rawpy` (the worker already does). It imports `makernote_af` for the AF byte parse.

### 4.2 New module: `src/birdeye/io/makernote_af.py`

```python
class MakerNoteParseError(Exception):
    """Bytes did not contain the expected MakerNote structure."""

def parse_make_model(raw_bytes: bytes | memoryview) -> tuple[str, str]:
    """Read IFD0 Make (0x010F) and Model (0x0110) from the bytes.

    For CR3 (ISO BMFF container): locate the 'CMT1' atom inside
    moov/uuid(85c0b687-820f-11e0-8111-f4ce462b6a48)/CMT1 and parse it as
    a standard little-endian TIFF IFD (header 'II*\\x00' then IFD0
    offset). Read Make and Model ASCII tags.

    For ARW (TIFF container at file offset 0): parse the TIFF header
    directly and walk IFD0 for Make/Model.

    Raises MakerNoteParseError on any malformed structure.
    """

def parse_canon_af(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Return a dict containing CanonImageWidth, CanonImageHeight,
    AFImageWidth, AFImageHeight, AFAreaXPositions, AFAreaYPositions,
    AFPointsInFocus, AFPointsSelected — all formatted to match the
    legacy exiftool flattened dict (see § 3 table).

    Source: Canon CR3 'CMT3' atom (MakerNote IFD), tag 0x0026 (CanonAFInfo2),
    parsed per the exiftool Canon.pm %canonAFInfo2 layout (§ 5).

    Raises MakerNoteParseError on parse failure.
    """

def parse_sony_af(raw_bytes: bytes | memoryview) -> dict[str, Any]:
    """Return a dict containing FocalPlaneAFPointLocation.

    Image dimensions (ImageWidth/Height/ExifImageWidth/Height) come from
    ``rawpy.sizes`` and are added by ``build_exif_from_raw``, not by this
    parser — keeps the byte parser focused on tags that don't live in libraw.

    Source: Sony ARW MakerNote IFD inside ExifIFD's MakerNote tag
    (0x927C), structure documented in exiftool Sony.pm (§ 6).

    Raises MakerNoteParseError on parse failure.
    """
```

### 4.3 Modified module: `src/birdeye/pipeline/worker.py`

Only `worker_decode_from_shm` changes. It still reads the raw bytes from `raw_shm`, but EXIF construction happens **after** opening `raw_obj` and **before** the postprocess close, so libraw's `other` / `lens` / `sizes` are still valid attributes on `raw_obj`.

New ordering inside `worker_decode_from_shm`:
1. `raw_bytes = bytes(raw_shm.buf[:raw_size])`
2. `raw_obj = rawpy.imread(BytesIO(raw_bytes))`
3. `exif = build_exif_from_raw(raw_obj, raw_bytes)` — wrapped in `try/except ExifFromRawError` → return `error_kind="exif"`, no fallback to `read_exif`.
4. `decoded = _postprocess_and_preview(raw_obj, "<bytes>")` — note: this closes `raw_obj`. EXIF was already built.
5. Continue as today (rgb → rgb_shm, etc.).

The current code path uses `decode_raw_from_bytes(raw_bytes)` which constructs `raw_obj` and immediately runs postprocess inside the function. We need to split this — either expose a new helper `io/raw.py::decode_raw_from_bytes_with_raw_obj` that returns `(raw_obj, decoded)` deferred, or restructure `worker_decode_from_shm` to inline the rawpy.imread call. **Suggested:** add a private helper `io/raw.py::_open_raw_from_bytes(data) -> raw_obj` and have the worker call it, then call `build_exif_from_raw(raw_obj, raw_bytes)`, then call `_postprocess_and_preview(raw_obj, "<bytes>")`. This keeps the I/O-vs-decode split coherent.

### 4.4 Unmodified

- `io/exif.py::read_exif` — still used by `core/check.py` and `worker_decode` (oversized fallback).
- `io/raw.py::decode_raw`, `decode_raw_from_bytes` — still used by `check_focus` (single image) and `worker_decode` (oversized).
- `af/adapter.py`, `af/canon.py`, `af/sony.py` — completely unchanged.

## 5. Canon CR3 MakerNote AF byte-parse design

### 5.1 Container path

Canon CR3 is an ISO/IEC 14496-12 ISOBMFF (MP4-family) container. Atoms relevant to EXIF:

```
ftyp                              (8..N bytes; brand 'crx ')
moov
  uuid (UUID = 85c0b687-820f-11e0-8111-f4ce462b6a48)
    CNCV                          (Canon compressor version)
    CCTP / CTBO                   (compression tables, ignored)
    CMT1                          (TIFF stream — main IFD0, ExifIFD root)
    CMT2                          (TIFF stream — ExifIFD content)
    CMT3                          (TIFF stream — Canon MakerNote IFD)
    CMT4                          (TIFF stream — GPS IFD)
```

References:
- exiftool source: `lib/Image/ExifTool/QuickTime.pm` (`ProcessMOV`, the `uuid` handler that recognizes the Canon UUID and dispatches CMT1..CMT4 to `Image::ExifTool::Exif::ProcessExif`).
- libraw source: `internal/dcraw_common.cpp::parseCR3` — confirms the same atom names and layout.
- Community reference: Laurent Clévy's CR3 reverse-engineering notes, https://github.com/lclevy/canon_cr3 .

**Parser strategy.** The byte parser walks the top-level ISOBMFF atom list from offset 0:
- Each atom header: 4-byte big-endian `size` then 4-byte ASCII `type`. If `size == 1`, read the next 8 bytes as 64-bit big-endian `largesize`. If `size == 0`, atom extends to EOF.
- Skip `ftyp`, descend into `moov`, walk children, descend into `uuid` if its first 16 bytes after the box header match the Canon UUID `85 C0 B6 87 82 0F 11 E0 81 11 F4 CE 46 2B 6A 48`. Then walk children looking for `CMT1` (IFD0 with Make/Model) and `CMT3` (MakerNote with CanonAFInfo2).
- Each `CMTn` atom payload is a complete TIFF stream: `II*\x00` (little-endian) or `MM\x00*` (big-endian — Canon uses LE) header, then 4-byte offset to IFD0.

**Search budget.** Implementation MUST cap atom-walk depth at 6 and total atoms visited at 256 to bound parse time on malformed files. On exceeding either, raise `MakerNoteParseError`.

### 5.2 TIFF IFD walk

Standard TIFF IFD (per TIFF 6.0 spec):
- 2 bytes: number of entries `N`
- `N` × 12-byte entries: `tag (uint16) | type (uint16) | count (uint32) | value_or_offset (uint32)`
- 4 bytes: next-IFD offset (we ignore — CMT1 / CMT3 each have one IFD only).

Type codes used:
- 1 = BYTE (uint8)
- 2 = ASCII (NUL-terminated string)
- 3 = SHORT (uint16)
- 4 = LONG (uint32)
- 7 = UNDEFINED (opaque bytes; CanonAFInfo2 is type SHORT in the actual CR3 — but exiftool's Canon.pm treats it as int16[] regardless)

When `count × sizeof(type) > 4`, `value_or_offset` is a file-relative offset into the *same TIFF stream* (i.e. relative to the start of the CMTn atom payload, NOT relative to the CR3 file). The parser MUST resolve offsets against the CMTn atom start.

### 5.3 IFD0 Make / Model

In CMT1, walk IFD0. Read:
- Tag `0x010F` (Make), type ASCII → decode as ASCII, strip trailing NUL. Today: `'Canon'`.
- Tag `0x0110` (Model), type ASCII. Today: `'Canon EOS R5'` or `'Canon EOS R7'`.

These map to `exif['Make']` and `exif['Model']`.

### 5.4 CanonAFInfo2 (CMT3, tag 0x0026)

The MakerNote IFD lives in CMT3. Walk it for tag `0x0026` (decimal 38), the `CanonAFInfo2` blob. Per exiftool `lib/Image/ExifTool/Canon.pm` `%canonAFInfo2`:

The blob is an array of int16 (SHORT) values. Layout (offsets in int16 units from start of blob):

| offset (int16) | field                  | type      | notes |
|----------------|------------------------|-----------|-------|
| 0              | AFInfoSize             | int16     | length of blob in bytes — sanity check |
| 1              | AFAreaMode             | int16     | (not consumed by adapter) |
| 2              | NumAFPoints            | int16     | `n_points` — drives the next four arrays' lengths |
| 3              | ValidAFPoints          | int16     | (not consumed) |
| 4              | CanonImageWidth        | int16     | unsigned — stored signed by libraw; we read as uint16 |
| 5              | CanonImageHeight       | int16     | unsigned |
| 6              | AFImageWidth           | int16     | unsigned — same as CanonImageWidth in practice for R5/R7 |
| 7              | AFImageHeight          | int16     | unsigned |
| 8 .. 8+n-1     | AFAreaWidths[n_points] | int16     | (not consumed by adapter) |
| 8+n .. 8+2n-1  | AFAreaHeights[n_points]| int16     | (not consumed) |
| 8+2n .. 8+3n-1 | AFAreaXPositions[n_points] | int16 | **signed** — center-origin (per adapter at `canon.py:139-144`) |
| 8+3n .. 8+4n-1 | AFAreaYPositions[n_points] | int16 | signed |
| 8+4n .. 8+4n+w-1 | AFPointsInFocus     | uint16[w] | bitmask, `w = ceil(n_points/16)` |
| 8+4n+w .. 8+4n+2w-1 | AFPointsSelected | uint16[w] | bitmask |

Endianness: same as the enclosing CMT3 TIFF stream (Canon uses little-endian).

Width/height are stored as int16 but represent unsigned pixel dimensions; for R5 (8192) this overflows int16 (max 32767, so fine) and remains positive. **Do NOT reinterpret as signed for the dimension fields.** For the `AFAreaXPositions` / `AFAreaYPositions` arrays the values ARE signed (small magnitudes around 0; today's example: `46`, `56`).

**Output formatting (must match exiftool numeric-mode output):**
- `CanonImageWidth`, `CanonImageHeight`, `AFImageWidth`, `AFImageHeight`: Python `int`.
- `AFAreaXPositions`, `AFAreaYPositions`: space-separated decimal strings of length `n_points`, NO trailing whitespace. Example for R5 (`n_points = 1053`): `'46 0 0 0 ...'` (1053 tokens).
- `AFPointsInFocus`, `AFPointsSelected`: space-separated decimal strings of length `ceil(n_points/16)`. Example for R5 (`66 words`): `'1 0 0 0 ...'` (66 tokens).

Cross-check with the live values captured in the investigation (exiftool numeric mode, file `4L3A0006.CR3`):
- `AFAreaXPositions`: 1053 tokens, first non-zero is `46` at index 0 — value matches.
- `AFPointsInFocus`: 66 tokens, first is `1` — value matches.

### 5.5 Tag-walk implementation notes

- Tag IDs in MakerNote IFD: Canon uses `0x0026` for CanonAFInfo2. Walk all 12-byte entries; the parser bails on the first match.
- Offsets in CMT3 are relative to the CMT3 atom payload start. The Canon UUID atom's `CMT3` payload bytes form a self-contained TIFF stream — no fixups required.
- If the count × element_size of CanonAFInfo2 doesn't fit in the 4-byte inline value field (which it never will — even minimum-config R5 needs `2*(8 + 4*1053 + 2*66) = ~8.5 KB`), read the offset and seek within the CMT3 atom.

### 5.6 What we do NOT parse from Canon MakerNote

- Lens information, AF microadjustment, custom functions, etc. — out of scope; covered by `rawpy.lens` or already omitted from the consumed-key list.

## 6. Sony ARW MakerNote AF byte-parse design

### 6.1 Container

ARW is a plain TIFF file (header at offset 0: `'II*\x00'` little-endian). IFD0 carries Make/Model directly — same TIFF walk as § 5.2/5.3, but starting at file offset 0 instead of inside a CMT1 atom.

### 6.2 Sony AF location

Sony stores `FocalPlaneAFPointLocation` in MakerNotes IFD, reached via:
- IFD0 → ExifIFD pointer (tag `0x8769`) → MakerNote (tag `0x927C`).
- Sony's MakerNote starts with the literal `'SONY DSC \x00\x00\x00'` (12 bytes) followed by a TIFF-style IFD (offsets relative to the MakerNote start).

Reference: exiftool `lib/Image/ExifTool/Sony.pm` `%Image::ExifTool::Sony::Main`.

For the A1 (`ILCE-1`) and A1 II (`ILCE-1M2`), `FocalPlaneAFPointLocation` is computed by exiftool from MakerNote tag `0x9402` `Tag9402` substructure — a binary subblob whose internal offsets are body-specific. Reference: `Sony.pm %Tag9402` table.

### 6.3 Body-specific layout

**Note:** there is no live ARW in `examples/raw/` (all 9 examples are CR3). The Sony byte-parse implementation cannot be fixture-validated in this repo. It must be guarded by `if make == 'SONY':` and **the spec instructs the coder to fall back to `MakerNoteParseError` aggressively** — if the parser can't locate Tag9402 or its body-specific X/Y offsets, the file is skipped (not exiftool-recovered). When a Sony tester later provides a sample ARW, a follow-up patch lands the exact byte offsets (initial implementation can rely on exiftool's documented offsets but should explicitly flag this as untested in the code with a `TODO(sony-fixture)` comment). See risk § 9.

### 6.4 Output formatting

- `FocalPlaneAFPointLocation`: `f"{x} {y}"` — two integers, single space. Adapter `_parse_pair` (`af/sony.py:76`) splits this back to `(x, y)`.
- `ImageWidth`, `ImageHeight`, `ExifImageWidth`, `ExifImageHeight`: from `rawpy.sizes.width` / `.height`.

## 7. Error / fallback semantics

| Failure mode                              | Where it surfaces                       | Action                                                                                |
|-------------------------------------------|-----------------------------------------|---------------------------------------------------------------------------------------|
| `rawpy.imread` raises (corrupt RAW)       | `_open_raw_from_bytes`                  | `return {..., "error_kind": "raw_decode"}` — same as today.                            |
| `build_exif_from_raw` raises `ExifFromRawError` (e.g. MakerNote parse fails, IFD0 has no Make/Model) | `worker_decode_from_shm` | `return {..., "error_kind": "exif", "error": str(exc)}`. **No exiftool fallback.** Counter `skipped` increments. |
| `parse_canon_af` finds the file but no CanonAFInfo2 tag (e.g. firmware that omits MakerNote) | `parse_canon_af` raises → `build_exif_from_raw` re-raises as `ExifFromRawError` | Same: `error_kind="exif"`. |
| `parse_sony_af` can't locate Tag9402 (unknown body)                                | same | Same: `error_kind="exif"`. |
| Unknown vendor (Make != Canon, Make != Sony) | `build_exif_from_raw` builds the dict with Make/Model only; the AF adapter returns `None` (existing `af/adapter.py:56` path) | File is processed; verdict is `no_af_data`. Same as today. |
| Parser exception other than `MakerNoteParseError` (e.g. struct.error, IndexError) | catch and wrap | Reraise as `ExifFromRawError`. Worker returns `error_kind="exif"`. |
| Healthy run                               | —                                       | Worker makes **zero** subprocess calls. `iostat avg-queue-depth` toward 1.0. |

**Reviewer enforcement:** the worker code path under `worker_decode_from_shm` must not import `subprocess`, `pyexiftool`, or `io.exif`. CI-friendly check: a unit test imports the worker module with `subprocess.Popen` patched to raise on call, then calls `worker_decode_from_shm` on a fixture and asserts no exception from the sentinel.

## 8. Acceptance criteria

All testable, all pytest-able, all numeric where applicable.

1. **Focus-score parity (existing test).** `pytest tests/unit/test_focus_score_baseline.py` passes on all 9 examples with `|delta| < 1e-6`. Tester runs this via `check_focus` (single-image path) — unchanged baseline.

2. **Focus-score parity through seq-io batch.** New test `tests/integration/test_batch_focus_score_parity.py`: run `birdeye batch examples/raw/ --workers 2 --output csv --out-dir <tmpdir>`, read `results.csv`, assert `focus_score` for each of the 9 baselined files matches `_BASELINE` from `test_focus_score_baseline.py` with `|delta| < 1e-6`. **This is the integration gate.**

3. **AF point bit-identity.** New test `tests/unit/test_makernote_af_parity.py`: for each CR3 in `examples/raw/`, build the EXIF dict via `read_exif(path)` and via `build_exif_from_raw(raw_obj, raw_bytes)`. Call `extract_af_point(exif_legacy)` and `extract_af_point(exif_new)`; assert `AFPoint` equality on all five fields `(x, y, frame_w, frame_h, source)`.

4. **EXIF key audit assertion.** New test `tests/unit/test_exif_key_audit.py`: for each example, assert that every key listed in the § 3 "consumed" column is present in `build_exif_from_raw(...)` with the correct Python type. Reviewer's safety net against the audit drifting from the code.

5. **Worker subprocess count.** New test `tests/integration/test_worker_no_subprocess.py`: monkey-patch `subprocess.Popen` to raise `AssertionError("forbidden")`, invoke `worker_decode_from_shm` on a CR3 from `examples/raw/`, assert no AssertionError raised. Confirms the worker's hot path is subprocess-free.

6. **Existing tests pass.** `pytest tests/` reports the same 236 / 236 pass count plus any new tests; no regressions.

7. **Ruff clean.** `ruff check src/ tests/` reports zero new issues.

8. **Profile-stages improvement (informational, not gating).** Run `birdeye batch examples/raw/ --workers 8 --profile-stages --output csv --out-dir <tmpdir>` before and after, with cache cleared between runs. Acceptance threshold: **median `decode_wall` per file drops by ≥ 100 ms** vs. the legacy reader (currently ~2.0 s on HDD; expected ~1.85 s once the exiftool subprocess is removed from each worker). On SSD the gain is smaller; the test is informational only because 9 files is too few to be statistically significant — the real validation is on a 200+ file shoot, deferred to the reviewer's hand-off run.

9. **Error_kind="exif" pathway works.** New test feeds the worker a hand-crafted bytes stream that's a valid CR3 container minus its `CMT3` atom, asserts the worker returns `error_kind="exif"` and `error` mentions `"MakerNote"` or `"CanonAFInfo2"`.

10. **Single-image `birdeye check FILE` unchanged.** New test asserts that `check_focus(path, cfg)` for an example file still calls `read_exif` (mock-patch `birdeye.io.exif.read_exif` and assert `called`). The single-image path is **not** refactored.

11. **Oversized fallback unchanged.** New test asserts `worker_decode` (the >128 MB path) still calls `read_exif`. Same monkey-patch technique.

## 9. Risk + mitigation

| Risk                                                                          | Likelihood | Impact | Mitigation                                                                                                                                                            |
|-------------------------------------------------------------------------------|------------|--------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CR3 firmware variant changes CanonAFInfo2 layout                              | low        | high   | Parser validates `AFInfoSize` (offset 0) against the computed expected size from `NumAFPoints` (offset 2). Mismatch → `MakerNoteParseError`, file skipped. Fixture test on every supported R5/R7 firmware would be ideal; only one firmware represented in examples — flag for future. |
| Canon body other than R5/R7 (e.g. R3, R6 mark II) reaches the worker          | low        | medium | `af/adapter.py::extract_af_point` raises `UnsupportedCameraError` after model check — but the worker already runs the byte parser *before* the adapter dispatch. If the parser's tag/offset assumptions don't hold for R3 the parser fails first → `error_kind="exif"`, file skipped. **Acceptable for Phase 2.** Adding R3 support is a separate spec. |
| Sony ARW byte-parse can't be fixture-validated in this repo                   | high       | medium | Implementation lands behind aggressive `MakerNoteParseError` raising. CI tests skip Sony parity (no ARW in `examples/raw/`). Hand-off includes: "next time a Sony ARW is added to `examples/raw/`, add it to `_BASELINE` and re-run parity tests." |
| Sony `FocalPlaneAFPointLocation` coordinate normalization differs from exiftool | medium     | high   | Adapter at `af/sony.py:127-166` handles BOTH pixel and normalized forms. We emit pixel form. Adapter's `_parse_pair` hint detection treats integer-only tokens as pixel — safe. Recorded as assumption A4. |
| Older Canon CR2 file reaches the worker (no CMT3, plain TIFF MakerNote)       | low        | low    | Parser can't find `moov`/`uuid`/`CMT3` — `MakerNoteParseError` immediately. File skipped. CR2 is not in scope for Phase 2 (not in `discovery.py` glob). |
| `rawpy.other.aperture` numerically differs from exiftool's `FNumber`           | high       | low    | Already documented (§ 3 row `FNumber`, assumption A2). `result.aperture` value will shift cosmetically. Focus-score does not depend on aperture. CSV column will show different (still valid) value for the same file. |
| Output formatter difference for `ExposureTime` string                          | medium     | low    | `_format_shutter_speed` reproduces exiftool's repr for the 9 baselined files. New unit test in § 8 #4 asserts the string matches what `read_exif` returns. |
| Pickle-pass cost of the new dict differs from the legacy dict                  | low        | low    | New dict is smaller (we omit `AFAreaWidths`, `AFAreaHeights`, and dozens of unconsumed exiftool tags). Pickle round-trip cost decreases marginally. Not a regression vector. |

## 10. Test plan handed to the test-engineer

Files to add:

1. `tests/unit/test_makernote_af_parity.py` — per-CR3 `extract_af_point` equality between legacy and new EXIF dicts. Skip if `pyexiftool` or `examples/raw/` missing.

2. `tests/unit/test_exif_key_audit.py` — per-CR3, assert all keys in § 3 are present in `build_exif_from_raw(...)`, with correct type. Skip if rawpy missing.

3. `tests/unit/test_makernote_af_byte_parser.py` — pure unit tests on the byte parser:
   - Synthetic minimal CR3 atom tree → assert IFD0 Make/Model parsed.
   - Synthetic CanonAFInfo2 blob with known small `n_points` (e.g. 4) → assert AFAreaXPositions / etc. formatted strings round-trip.
   - Malformed: missing CMT3 → raises `MakerNoteParseError`.
   - Malformed: CanonAFInfo2 size mismatch → raises `MakerNoteParseError`.
   - Atom-walk depth budget exceeded → raises `MakerNoteParseError`.

4. `tests/unit/test_format_shutter_speed.py` — pure unit tests on the shutter formatter:
   - Float input `0.00253288975517775` → string equality with what `read_exif` returned for `4L3A0006.CR3`.
   - Range of float inputs (1/8000 .. 30s) → assert output is a valid string parseable back to within 1e-9 of input.

5. `tests/integration/test_batch_focus_score_parity.py` — run `birdeye batch examples/raw/ --workers 2 --output csv`, parse CSV, assert focus_score matches `_BASELINE` for all 9 files within 1e-6.

6. `tests/integration/test_worker_no_subprocess.py` — monkey-patch `subprocess.Popen` to fail, run `worker_decode_from_shm` on a CR3, assert no subprocess spawned.

7. `tests/unit/test_check_focus_uses_read_exif.py` — assert `check_focus` (single-image path) still calls `io.exif.read_exif` via mock.

8. `tests/unit/test_oversized_worker_uses_read_exif.py` — assert `worker_decode` (oversized fallback) still calls `read_exif`.

Skip markers all use existing `_has_real_deps()` style from `test_focus_score_baseline.py`.

## 11. Explicit assumptions (recorded; reviewer / tester may push back)

- **A1.** All consumed-EXIF fallback keys (`Lens`, `LensID`, `ApertureValue`, `ShutterSpeedValue`, `ISOSpeed`, `ISOSpeedRatings`, `AFAreaXPosition` singular, `AFAreaYPosition` singular, `SonyRawImageSize`, `AFPointSelected`) can be **omitted** from the new dict because their preferred sibling key is always populated by libraw/rawpy on supported bodies (R5, R7, A1, A1 II). Verified for R5 on the 9 example CR3s; assumed for R7 and Sony bodies.

- **A2.** `rawpy.other.aperture` (≈ `7.1`) vs. exiftool `FNumber` (`7.336…`) numeric difference is acceptable; `result.aperture` may change cosmetically for batch-pipeline rows but not for single-image-check rows. Focus-score is independent. If the reviewer wants exact parity, the spec must be amended to extract `FNumber` from IFD0 / ExifIFD in the byte parser — adds ~30 lines, no behavioral change otherwise.

- **A3.** Sony bodies supported by Phase 1/2 (`ILCE-1`, `ILCE-1M2`) populate `FocalPlaneAFPointLocation` (or its source `Tag9402` subblob); the legacy `AFPointSelected` zone-name fallback is dead code for these bodies and need not be reproduced.

- **A4.** Sony coordinate emission as integer pixel pair (`"X Y"`) is correctly interpreted as pixel-form by `af/sony.py::_parse_pair` (hint detection: both tokens parse to int via `isdigit()` → hint `"pixel"`).

- **A5.** rawpy version 0.22.1 (libraw 0.22) is the minimum supported version — confirmed by `r.lens` and `r.other` namedtuple attributes being present. The project's existing pyproject.toml may already pin this; if not, the implementation should add a minimum-version assertion at module import time.

- **A6.** All 9 example CR3s come from R5 + RF100-500. R7 layout is assumed identical (same Canon MakerNote schema; both use CanonAFInfo2 v2 per exiftool). A reviewer or tester with an R7 file can confirm before merge; absent that, this is documented as a residual risk.

- **A7.** The HDD-path performance improvement (target: median `decode_wall` -≥100 ms per file) is informational, not a hard pass criterion in CI, because example RAWs run on whatever the developer's local disk is and the 9-file sample is too small. The reviewer manually validates on a 200+ file shoot per `docs/PERFORMANCE.md` § 8.

- **A8.** No new project dependencies. The byte parser is pure-Python `struct` + `bytes` slicing. Justified: adding e.g. `bitstruct` would buy nothing.
