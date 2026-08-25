"""Spec § 6.6 — triage extract failure falls through to full path.

When ``extract_thumb`` returns no usable JPEG, the worker is expected to
fall through to the full demosaic so no file is silently dropped. The
``triage_extract_failed`` counter is bumped; ``triage_skipped`` stays
False on the resulting row.

We monkey-patch the worker's ``_extract_thumb_bytes`` helper to always
report failure. Because the worker module is re-imported in spawned
subprocesses, the monkey-patch only applies in the **main process** —
so this test forces ``workers=1`` (inline path) where the worker is
called in-process.

Note: ``--workers 1`` runs the inline path, which uses ``_worker_decode``
(not ``_worker_decode_from_shm``). The inline path does NOT exercise the
triage code at all — so this test instead drives the seq-io path with
``workers=2`` and patches the per-worker module by stubbing the function
in the spawned process via a module-level marker file. That's brittle;
the simpler robust approach: patch ``_decode_triage_preview`` on the
main side to always raise, simulating "extract succeeded → decode
failed → fall through". The pipeline branch for that case is the same
fall-through code path (spec § 4.5 / § 7).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import birdeye.pipeline.batch as batch_mod
from birdeye.config import load

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "raw"


def _has_real_deps() -> bool:
    try:
        import exiftool  # noqa: F401
        import rawpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return _EXAMPLES_DIR.is_dir() and any(_EXAMPLES_DIR.glob("*.CR3"))


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_real_deps(),
        reason="example CR3 / rawpy / pyexiftool / PIL not available",
    ),
]


def test_extract_failure_falls_through_to_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env  # noqa: ARG001
) -> None:
    """Simulate a triage decode failure by making ``_decode_triage_preview``
    always raise. The seq-io dispatch loop catches this, increments the
    ``triage_extract_failed`` counter, and re-dispatches the file for full
    decode using the still-held raw_shm slot.

    Assertions:
      - The file lands in the CSV with a populated ``focus_score`` (the
        full path ran).
      - ``triage_skipped`` is ``false``.
    """
    src = next(_EXAMPLES_DIR.glob("*.CR3"))
    target = tmp_path / src.name
    target.write_bytes(src.read_bytes())

    # Force every triage preview decode to fail. The seq-io dispatch
    # loop catches this and falls through to full decode (re-dispatch
    # with triage_first=False).
    def _boom(jpeg_bytes: bytes, target_size: int) -> object:  # noqa: ARG001
        raise OSError("simulated PIL decode failure")

    monkeypatch.setattr(batch_mod, "_decode_triage_preview", _boom)

    cfg, _ = load(
        cli_overrides={
            "workers": 2,
            "triage": True,
            "triage_conf": 0.10,
            "output_formats": ("csv",),
            "force": True,
            "strategy": "af-first",
        },
        env={},
    )
    rc = batch_mod.run_batch(tmp_path, cfg)
    assert rc == 0

    csv_path = tmp_path / ".birdeye" / "results.csv"
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1

    row = rows[0]
    assert row["triage_skipped"].lower() == "false", (
        f"row should not be marked triage_skipped on extract failure; "
        f"got {row['triage_skipped']!r}"
    )
    # The full path ran: focus_score is populated.
    assert row["focus_score"], (
        f"focus_score should be populated after fall-through; got {row!r}"
    )
    # And the verdict is one the full path can produce (not the
    # triage-skip-only sentinel).
    assert row["verdict"] in {
        "perfect", "good", "soft", "missed", "no_af_data", "no_detection",
    }
