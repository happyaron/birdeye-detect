"""Spec § 7.4 — Sharpness scalar parity between Mode B substrate and
rawpy ``extract_thumb`` substrate.

Spec § 7.3 (covered by test_mode_b_rgb_identity.py) asserts the
*pixels* coming out of Mode B's locator+decode are byte-identical to
rawpy's ``extract_thumb`` decoded pixels. This test asserts that the
*scoring math run on those identical pixels* produces identical scalar
metrics — i.e. that the substrate equivalence carries through every
sharpness function the focus-scoring stack uses.

For each CR3 in ``examples/raw/``:

  (a) Decode rawpy.extract_thumb() bytes → PIL → RGB ndarray.
  (b) Decode Mode B preview locator output → PIL → RGB ndarray.
  (c) Convert both to grayscale via the same code path
      (``core.check._to_gray``).
  (d) Run the same sharpness functions on both grays at a deterministic
      eye location (image center, with the project's default
      ``crop_radius``).
  (e) Assert |delta| < 1e-9 on every metric:
        - sharpness_eye   (variance_of_laplacian on eye crop)
        - sharpness_surround (surround variance_of_laplacian)
        - sharpness_global_p95
        - tenengrad_eye
        - focus_score (composite)

If § 7.3 passes but § 7.4 fails, something in the float32 sharpness
pipeline is producing different scalars for byte-identical inputs —
a real bug for the orchestrator to escalate to the coder.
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
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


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


def _decode_rawpy_thumb(path: Path) -> np.ndarray:
    import rawpy
    from PIL import Image

    with rawpy.imread(str(path)) as raw:
        thumb = raw.extract_thumb()
    img = Image.open(BytesIO(thumb.data)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _decode_mode_b(path: Path) -> np.ndarray:
    from PIL import Image

    from birdeye.io.preview_locator import locate_preview_jpeg

    loc = locate_preview_jpeg(path)
    assert loc is not None, path.name
    # Use pread to match production's read path (Mode B reader uses os.pread
    # on a fresh fd). Either path returns the same bytes; pread documents
    # the bound more clearly.
    fd = os.open(str(path), os.O_RDONLY)
    try:
        jpeg_bytes = os.pread(fd, loc.size, loc.offset)
    finally:
        os.close(fd)
    assert len(jpeg_bytes) == loc.size
    img = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _sharpness_metrics(rgb: np.ndarray) -> dict[str, float]:
    """Run the same sharpness scalars ``_check_focus_with_payload`` runs.

    Returns a dict the test can compare element-by-element.
    """
    from birdeye.core.check import _to_gray
    from birdeye.core.verdict import focus_score as compute_focus_score
    from birdeye.metrics import sharpness as sharp

    gray = _to_gray(rgb)
    h, w = gray.shape
    # Deterministic eye location: image center.
    eye_xy = (w // 2, h // 2)
    crop_radius = 80  # the project's default

    lap_map = sharp.compute_laplacian_map(gray)

    eye_crop = sharp.crop_eye(gray, eye_xy, crop_radius)
    sharpness_eye = sharp.variance_of_laplacian(eye_crop)
    tenengrad_eye = sharp.tenengrad(eye_crop)

    # Surround at the project's default inner/outer.
    surround_var, _n_surround = sharp.surround_variance_of_laplacian(
        gray, eye_xy, 120, 240, lap_map=lap_map,
    )

    global_p95 = sharp.global_p95_sharpness(
        gray,
        tile=64,
        exclude_center=eye_xy,
        exclude_half_side=int(round(1.5 * crop_radius)),
        lap_map=lap_map,
    )

    score = compute_focus_score(sharpness_eye, surround_var, global_p95)

    return {
        "sharpness_eye": float(sharpness_eye),
        "sharpness_surround": float(surround_var),
        "sharpness_global_p95": float(global_p95),
        "tenengrad_eye": float(tenengrad_eye),
        "focus_score": float(score),
    }


def test_mode_b_sharpness_parity_against_rawpy_thumb() -> None:
    """For every CR3 in examples/raw/, sharpness scalars on the Mode B
    substrate equal those on the rawpy.extract_thumb substrate within
    |delta| < 1e-9.

    This is the parity test that complements § 7.3 (byte-identical RGB).
    """
    files = sorted(_EXAMPLES_DIR.glob("*.CR3"))
    assert files, "no CR3 fixtures available"

    tol = 1e-9
    failures: list[str] = []
    for p in files:
        arr_thumb = _decode_rawpy_thumb(p)
        arr_b = _decode_mode_b(p)
        # Cross-check that § 7.3's invariant holds for this file before we
        # ask § 7.4 of it; otherwise a § 7.3 regression masquerades as a
        # § 7.4 regression here.
        assert np.array_equal(arr_thumb, arr_b), (
            f"{p.name}: § 7.3 RGB bit-identity already broken; § 7.4 cannot run"
        )

        m_thumb = _sharpness_metrics(arr_thumb)
        m_b = _sharpness_metrics(arr_b)

        for key in m_thumb:
            delta = abs(m_thumb[key] - m_b[key])
            if delta >= tol:
                failures.append(
                    f"{p.name}: {key} thumb={m_thumb[key]!r} "
                    f"b={m_b[key]!r} delta={delta!r}"
                )

    assert not failures, (
        "Sharpness parity failed on the following (file, metric) pairs:\n"
        + "\n".join(failures)
    )
