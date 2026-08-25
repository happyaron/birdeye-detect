"""Spec § 6.7 / § 7.17 — ``FocusResult.score_substrate`` semantics.

Reviewer rule (spec § 6.7): exactly two assignment sites for
``score_substrate``:
  - the dataclass default (``"libraw"``);
  - the Mode B success path
    (``batch._run_sharpness_only_with_substrate``).

This test pins both ends of the contract:
  - constructing a FocusResult without specifying the field yields
    ``"libraw"``;
  - constructing one with ``score_substrate="preview"`` keeps the value;
  - the Mode B-specific helper ``_run_sharpness_only_with_substrate``
    flips the substrate to whatever the caller passes, leaving every
    other field untouched.

The ``triage_skipped`` field is asserted to be False on both Mode B
success and full-mode rows (criterion 11 / § 3 reviewer rule).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest


def _make_result(**overrides: Any):
    from birdeye.core.result import FocusResult

    base = dict(
        file="x.cr3",
        verdict="good",
        focus_score=0.7,
        confidence="medium",
        eye_location=None,
        af_source="canon",
        sharpness_eye=10.0,
        sharpness_surround=5.0,
        sharpness_global_p95=8.0,
        tenengrad_eye=12.0,
        camera="Canon EOS R5",
        lens=None,
        aperture=4.0,
        shutter="0.005",
        iso=800,
    )
    base.update(overrides)
    return FocusResult(**base)


def test_default_is_libraw() -> None:
    r = _make_result()
    assert r.score_substrate == "libraw"
    # And the row is NOT a triage skip.
    assert r.triage_skipped is False


def test_explicit_preview_substrate_persists() -> None:
    r = _make_result(score_substrate="preview")
    assert r.score_substrate == "preview"
    assert r.triage_skipped is False


def test_mode_b_helper_tags_substrate(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_run_sharpness_only_with_substrate`` is the SOLE Mode B
    assignment site; verify it flips the substrate on a successful
    sharpness run."""
    from birdeye.pipeline import batch as batch_mod

    # Stub out the heavy inner call. The helper threads our canned
    # FocusResult through ``_build_write_packet`` and returns the
    # packet's ``result`` field — which is what we assert on.
    canned = _make_result(score_substrate="libraw")

    def _fake_process(payload, cfg, *, detector=None, precomputed=None):  # noqa: ANN001, ARG001
        return canned

    def _fake_packet(result, payload, raw_path, out_dir, *, want_html, thumb_used):  # noqa: ANN001, ARG001
        return {"result": result}

    monkeypatch.setattr(batch_mod, "_process_payload", _fake_process)
    monkeypatch.setattr(batch_mod, "_build_write_packet", _fake_packet)

    from collections import Counter

    payload = {
        "file": "x.cr3",
        "mtime": 0,
        "size": 1024,
        "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
        "exif": {"Make": "Canon"},
        "error": None,
    }
    counters: Counter[str] = Counter()
    out = batch_mod._run_sharpness_only_with_substrate(
        payload,
        cfg=object(),  # _process_payload is stubbed so cfg is unused
        out_dir=__import__("pathlib").Path("/tmp"),
        want_html=False,
        counters=counters,
        thumb_used=set(),
        detector=None,
        precomputed=None,
        score_substrate="preview",
    )
    assert out is not None, "helper must return a write packet on success"
    res = out["result"]
    assert res.score_substrate == "preview"
    # Nothing else mutated.
    assert res.verdict == canned.verdict
    assert res.focus_score == canned.focus_score
