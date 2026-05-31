"""Dispatch from EXIF dict to the right vendor AF adapter.

The vendor decision is made on EXIF `Make`/`Model`, not the file extension.
Unknown vendors return `None`; unsupported bodies of a known vendor raise
`UnsupportedCameraError` so the CLI can map that to exit code 5.
"""

from __future__ import annotations

import logging
from typing import Any

from ..errors import UnsupportedCameraError
from . import canon as canon_adapter
from . import sony as sony_adapter
from .types import AFPoint

log = logging.getLogger(__name__)


def _vendor(exif: dict[str, Any]) -> str:
    return str(exif.get("Make", "")).strip().upper()


def extract_af_point(exif: dict[str, Any]) -> AFPoint | None:
    """Return the in-focus AF point or `None` if AF metadata is absent.

    Raises
    ------
    UnsupportedCameraError
        If the EXIF `Make` is recognized but the `Model` is outside the
        Phase 1 supported list.
    """
    make = _vendor(exif)
    model = str(exif.get("Model", "")).strip()

    if not make and not model:
        return None

    if "CANON" in make:
        if not canon_adapter.is_supported_canon(exif):
            raise UnsupportedCameraError(
                f"unsupported Canon body in Phase 1: {model!r} "
                f"(supported: {canon_adapter.SUPPORTED_MODELS})"
            )
        return canon_adapter.extract(exif)

    if "SONY" in make:
        if not sony_adapter.is_supported_sony(exif):
            raise UnsupportedCameraError(
                f"unsupported Sony body in Phase 1: {model!r} "
                f"(supported: {sony_adapter.SUPPORTED_FRIENDLY})"
            )
        return sony_adapter.extract(exif)

    # Unknown vendor: don't raise — let the caller see verdict="no_af_data".
    log.debug("unknown EXIF Make %r; cannot extract AF point", make)
    return None
