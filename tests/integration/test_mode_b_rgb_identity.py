"""Spec § 7.3 — RGB bit-identity invariant.

For every CR3 in ``examples/raw/``, the Mode B decoded RGB equals
``rawpy.RawPy.extract_thumb`` decoded RGB.

Note: byte-level sha256 of the JPEG stream is NOT equal (rawpy injects
a synthesized APP1/Exif segment). The right invariant is
``numpy.array_equal`` on the decoded RGB ndarrays — that's what § 5.3
of the spec asserts and what this test enforces.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import rawpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and len(list(_EXAMPLES_DIR.glob("*.CR3"))) >= 1


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example RAWs / rawpy / PIL not available",
    ),
    pytest.mark.skipif(
        os.environ.get("BIRDEYE_SKIP_SHIPGATE") == "1",
        reason="ship-gate disabled via BIRDEYE_SKIP_SHIPGATE=1",
    ),
]


def test_mode_b_rgb_matches_rawpy_extract_thumb() -> None:
    import rawpy
    from PIL import Image

    from birdeye.io.preview_locator import locate_preview_jpeg

    for p in sorted(_EXAMPLES_DIR.glob("*.CR3")):
        loc = locate_preview_jpeg(p)
        assert loc is not None, p.name
        with open(p, "rb") as f:
            f.seek(loc.offset)
            jpeg_bytes = f.read(loc.size)
        arr_b = np.asarray(
            Image.open(BytesIO(jpeg_bytes)).convert("RGB"), dtype=np.uint8
        )
        with rawpy.imread(str(p)) as raw:
            thumb = raw.extract_thumb()
        arr_rawpy = np.asarray(
            Image.open(BytesIO(thumb.data)).convert("RGB"), dtype=np.uint8
        )
        assert np.array_equal(arr_b, arr_rawpy), p.name
