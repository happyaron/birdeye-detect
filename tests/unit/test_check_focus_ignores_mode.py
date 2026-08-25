"""Spec § 3.5 / § 7.17 — single-image ``check_focus`` ignores ``cfg.mode``.

Mode B is batch-only. The single-image path must:
  - Produce a result identical (field-by-field) under ``mode="fast"`` and
    ``mode="full"``.
  - Always report ``score_substrate="libraw"`` — ``check_focus`` decodes
    through rawpy, so the preview substrate never applies to it.
  - Not reach the Mode B modules at all (no ``preview_locator`` /
    ``worker_preview`` / ``validate_fast`` import from this call graph).
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import birdeye.core.check as check_mod
from birdeye.af.types import AFPoint
from birdeye.config import load

_MODE_B_MODULES = (
    "birdeye.io.preview_locator",
    "birdeye.io.exif_from_head",
    "birdeye.pipeline.worker_preview",
    "birdeye.validate_fast",
)


def _midtone_rgb(h: int = 1024, w: int = 1024, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(80, 180, size=(h, w, 3), dtype=np.uint8)


def _install_check_io(
    monkeypatch: pytest.MonkeyPatch, rgb: np.ndarray, exif: dict[str, Any]
) -> None:
    from birdeye.io.raw import RawDecoded

    monkeypatch.setattr(
        check_mod, "decode_raw",
        lambda _p: RawDecoded(rgb=rgb, preview_jpeg_bytes=None),
    )
    monkeypatch.setattr(check_mod, "read_exif", lambda _p: dict(exif))
    monkeypatch.setattr(
        check_mod, "extract_af_point",
        lambda _e: AFPoint(
            x=512, y=512, frame_w=1024, frame_h=1024, source="canon",
        ),
    )


def test_check_focus_with_mode_fast_matches_mode_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    raw = tmp_path / "x.CR3"
    raw.write_bytes(b"FAKERAW")
    _install_check_io(
        monkeypatch,
        _midtone_rgb(),
        {
            "Make": "Canon",
            "Model": "Canon EOS R5",
            "LensModel": "RF 100-500mm",
            "FNumber": 5.6,
            "ExposureTime": "1/2000",
            "ISO": 800,
        },
    )

    cfg_full, _ = load(cli_overrides={"workers": 1, "mode": "full"}, env={})
    cfg_fast, _ = load(cli_overrides={"workers": 1, "mode": "fast"}, env={})
    assert cfg_fast.mode == "fast"

    res_full = check_mod.check_focus(raw, cfg_full)
    res_fast = check_mod.check_focus(raw, cfg_fast)

    # The substrate is libraw on both: check_focus never runs the Mode B path.
    assert res_full.score_substrate == "libraw"
    assert res_fast.score_substrate == "libraw"
    assert asdict(res_fast) == asdict(res_full)


_IMPORT_PROBE = textwrap.dedent(
    r"""
    import json, sys, types
    from pathlib import Path

    import numpy as np

    import birdeye.core.check as check_mod
    from birdeye.af.types import AFPoint
    from birdeye.config import load
    from birdeye.io.raw import RawDecoded

    raw = Path(sys.argv[1])
    raw.write_bytes(b"FAKERAW")
    rgb = np.random.default_rng(11).integers(
        80, 180, size=(256, 256, 3), dtype=np.uint8
    )
    check_mod.decode_raw = lambda _p: RawDecoded(rgb=rgb, preview_jpeg_bytes=None)
    check_mod.read_exif = lambda _p: {"Make": "Canon", "Model": "Canon EOS R5"}
    check_mod.extract_af_point = lambda _e: AFPoint(
        x=128, y=128, frame_w=256, frame_h=256, source="canon",
    )

    cfg, _ = load(cli_overrides={"workers": 1, "mode": "fast"}, env={})
    check_mod.check_focus(raw, cfg)
    print(json.dumps(sorted(m for m in sys.modules if m.startswith("birdeye"))))
    """
)


def test_check_focus_does_not_import_mode_b_modules(tmp_path: Path) -> None:
    """``cfg.mode="fast"`` must not drag the Mode B modules into the
    single-image call graph.

    Runs in a subprocess: checking ``sys.modules`` in-process would only
    report what *this* session imported, and clearing entries to force a
    clean read corrupts import state for every later test (a popped
    submodule leaves a stale attribute on its parent package, so the next
    ``from ..io.x import y`` builds a second module object).
    """
    script = tmp_path / "probe.py"
    script.write_text(_IMPORT_PROBE)
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "x.CR3")],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    imported = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    leaked = sorted(set(_MODE_B_MODULES) & imported)
    assert not leaked, f"single-image check_focus must not pull in {leaked}"
