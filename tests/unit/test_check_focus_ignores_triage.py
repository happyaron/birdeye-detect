"""Spec § 6.11 — single-image ``check_focus`` silently ignores ``cfg.triage``.

The triage feature is batch-only. The single-image path must:
  - Not import the triage helpers in ``pipeline/batch.py``.
  - Produce a result identical (field-by-field) regardless of whether
    ``cfg.triage`` is True or False.
  - Always set ``triage_skipped=False`` on the returned :class:`FocusResult`
    (default; only ``build_triage_skipped_result`` sets it True, and the
    single-image path never calls that helper).
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import birdeye.core.check as check_mod
from birdeye.af.types import AFPoint
from birdeye.config import load


def _midtone_rgb(h: int = 1024, w: int = 1024, seed: int = 7) -> np.ndarray:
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


def _result_dict(res) -> dict[str, Any]:
    """Reduce a FocusResult to a comparable dict, stripping the file path
    (absolute & both runs share it anyway)."""
    d = asdict(res)
    return d


def test_check_focus_with_triage_true_matches_triage_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    raw = tmp_path / "x.CR3"
    raw.write_bytes(b"FAKERAW")
    rgb = _midtone_rgb()
    exif = {
        "Make": "Canon",
        "Model": "Canon EOS R5",
        "LensModel": "RF 100-500mm",
        "FNumber": 5.6,
        "ExposureTime": "1/2000",
        "ISO": 800,
    }
    _install_check_io(monkeypatch, rgb, exif)

    cfg_off, _ = load(
        cli_overrides={"workers": 1, "triage": False},
        env={},
    )
    cfg_on, _ = load(
        cli_overrides={
            "workers": 1, "triage": True, "triage_conf": 0.10,
        },
        env={},
    )

    res_off = check_mod.check_focus(raw, cfg_off)
    res_on = check_mod.check_focus(raw, cfg_on)

    # Field-by-field equality. triage_skipped must be False on both
    # because check_focus never sets it.
    assert res_off.triage_skipped is False
    assert res_on.triage_skipped is False
    assert _result_dict(res_on) == _result_dict(res_off)


def test_check_focus_does_not_import_batch_triage_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    """Reachable imports from ``check_focus`` must not pull in
    ``pipeline.batch``'s triage helpers. The cheapest auditable check:
    after a call, no module name containing 'validate_triage' is present
    (the only module added by the feature whose name is unambiguously
    triage-only).
    """
    # Force a clean import: drop batch + validate_triage from sys.modules
    # if a prior test imported them.
    for k in list(sys.modules):
        if k.endswith(".pipeline.batch") or k.endswith(".validate_triage"):
            sys.modules.pop(k, None)

    raw = tmp_path / "x.CR3"
    raw.write_bytes(b"FAKERAW")
    _install_check_io(monkeypatch, _midtone_rgb(), {"Make": "Canon", "Model": "Canon EOS R5"})

    cfg_on, _ = load(
        cli_overrides={"workers": 1, "triage": True},
        env={},
    )
    check_mod.check_focus(raw, cfg_on)

    # validate_triage is the only-triage module; should never get imported
    # by the single-image path.
    assert "birdeye.validate_triage" not in sys.modules, (
        "single-image check_focus must not pull in validate_triage"
    )
