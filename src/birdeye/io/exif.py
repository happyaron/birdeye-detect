"""EXIF reading via `pyexiftool`.

We open a single `ExifTool` instance, read all tags for the file, and return
the result as a plain `dict[str, Any]`. The caller hands this dict to the AF
adapter and uses it to populate camera/lens/aperture/etc on the result.

pyexiftool returns keys in `Group:Tag` form (e.g. ``EXIF:Make``,
``MakerNotes:AFAreaXPositions``). Adapters look up bare tag names, so we
flatten the dict: bare names always win, and the original prefixed form is
retained alongside for adapters that want to disambiguate sources.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..errors import ExifToolMissingError

log = logging.getLogger(__name__)

# Group precedence when the same bare tag appears in multiple groups. Higher
# index wins (so the last group inserted into the bare-name dict overwrites
# previous ones). MakerNotes carries the camera-internal AF data, EXIF is the
# standard, File is informational.
_GROUP_PRIORITY: tuple[str, ...] = (
    "File",
    "Composite",
    "EXIF",
    "MakerNotes",
)


def _split_group(key: str) -> tuple[str, str]:
    """``'EXIF:Make' -> ('EXIF', 'Make')``. Bare keys come back as ``('', key)``."""
    if ":" in key:
        group, bare = key.split(":", 1)
        return group, bare
    return "", key


def _priority(group: str) -> int:
    """Higher number => later overwrite => wins."""
    try:
        return _GROUP_PRIORITY.index(group)
    except ValueError:
        # Unknown / empty group: rank below File so anything beats it, but
        # above "no group at all" by treating unknowns as priority -1.
        return -1


def read_exif(path: Path) -> dict[str, Any]:
    """Return the full EXIF metadata dictionary for `path`.

    The returned dict contains both the original prefixed keys (e.g.
    ``EXIF:Make``) and a bare form (``Make``). When the same bare tag appears
    in multiple groups, ``MakerNotes`` > ``EXIF`` > ``File`` (see
    ``_GROUP_PRIORITY``).

    Raises
    ------
    ExifToolMissingError
        If the system ``exiftool`` binary or pyexiftool is unavailable.
    """
    path = Path(path)
    try:
        import exiftool  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ExifToolMissingError(
            "pyexiftool is not installed; cannot read EXIF"
        ) from exc

    try:
        with exiftool.ExifToolHelper() as et:
            # `execute_json` returns the raw exiftool JSON output with full
            # `Group:Tag` keys; `get_metadata` is a thin wrapper that does the
            # same. We call `execute_json` with `-G` to guarantee prefixed
            # keys regardless of exiftool version defaults.
            try:
                results = et.execute_json("-G", "-n", str(path))
            except AttributeError:
                # Older pyexiftool versions only expose get_metadata.
                results = et.get_metadata(str(path))
    except FileNotFoundError as exc:
        # raised by pyexiftool when the `exiftool` binary is not on PATH
        raise ExifToolMissingError(
            "system 'exiftool' binary not found on PATH; install exiftool"
        ) from exc
    except OSError as exc:
        raise ExifToolMissingError(
            f"could not launch exiftool: {exc}"
        ) from exc

    if not results:
        log.warning("exiftool returned no metadata for %s", path)
        return {}

    raw = results[0]

    # Two-pass build:
    #  1) Insert every prefixed key as-is so adapters can disambiguate.
    #  2) Insert bare keys in group-priority order, so the highest-priority
    #     group wins when the same bare tag appears in multiple groups.
    flat: dict[str, Any] = {}
    bare_winners: dict[str, tuple[int, Any]] = {}
    for key, value in raw.items():
        flat[key] = value
        group, bare = _split_group(key)
        if bare == key and group == "":
            # Already a bare key (older pyexiftool path). Treat as lowest
            # priority so prefixed entries can still overwrite.
            current = bare_winners.get(bare)
            if current is None:
                bare_winners[bare] = (-2, value)
            continue
        pri = _priority(group)
        current = bare_winners.get(bare)
        if current is None or pri >= current[0]:
            bare_winners[bare] = (pri, value)

    for bare, (_pri, value) in bare_winners.items():
        flat[bare] = value
    return flat
