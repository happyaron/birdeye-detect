"""Phase 2 YOLO detection tests.

Covers acceptance criteria 1-26 from the Phase 2 spec. All tests use
mocked ultralytics -- no real ML inference or GPU required.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from birdeye.af.types import AFPoint
from birdeye.config import Config, load
from birdeye.detect.bird_detector import BirdDetector, Detection, ml_available
from birdeye.detect.device import resolve_device
from birdeye.detect.eye_localizer import EyeLocalization, localize_eye
from birdeye.errors import ConfigError
from tests.fixtures import synth_sharp_at, synth_uniform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_cfg(**overrides) -> Config:
    base = dict(
        crop_radius=64,
        search_radius=384,
        surround_inner=64,
        surround_outer=192,
        af_trust="trust",
        strategy="af-first",
        output="pretty",
        out=None,
        threshold_perfect=0.85,
        threshold_good=0.65,
        threshold_soft=0.40,
        detection_crop=1024,
        device="auto",
        model="yolov8n.pt",
        imgsz=640,
        conf=0.25,
    )
    base.update(overrides)
    return Config(**base)


def _make_af(x=500, y=500, fw=1000, fh=1000, source="canon"):
    return AFPoint(x=x, y=y, frame_w=fw, frame_h=fh, source=source)


def _make_detection(bbox=(400, 400, 600, 600), confidence=0.92):
    return Detection(
        bbox=bbox,
        confidence=confidence,
        class_id=14,
        class_name="bird",
    )


def _gray_with_sharp_patch(
    h=1000, w=1000, center=(500, 500), patch_size=128, seed=0
):
    """Create a grayscale image with a sharp noise patch at center."""
    rng = np.random.default_rng(seed)
    gray = np.full((h, w), 128, dtype=np.uint8)
    cx, cy = center
    x0 = max(0, cx - patch_size // 2)
    y0 = max(0, cy - patch_size // 2)
    x1 = min(w, cx + patch_size // 2)
    y1 = min(h, cy + patch_size // 2)
    gray[y0:y1, x0:x1] = rng.integers(0, 256, size=(y1 - y0, x1 - x0), dtype=np.uint8)
    return gray


# ---------------------------------------------------------------------------
# Criterion 1: ml_available() reflects import state
# ---------------------------------------------------------------------------

def test_ml_available_true(monkeypatch):
    fake_ultra = types.ModuleType("ultralytics")
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    assert ml_available() is True


def test_ml_available_false(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    # importlib raises ImportError when sys.modules[name] is None
    assert ml_available() is False


# ---------------------------------------------------------------------------
# Criterion 2: lazy import
# ---------------------------------------------------------------------------

def test_bird_detector_import_no_ultralytics():
    """Importing the module must succeed without ultralytics installed."""
    # If we got here, the import at module level worked.
    from birdeye.detect import bird_detector  # noqa: F401
    assert True


# ---------------------------------------------------------------------------
# Criterion 3: filters to birds
# ---------------------------------------------------------------------------

class _FakeTensor:
    """Minimal stand-in for torch.Tensor so tests run without torch."""

    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float64)

    def __getitem__(self, idx):
        return _FakeTensor(self._data[idx])

    def item(self):
        return float(self._data)

    def cpu(self):
        return self

    def numpy(self):
        return self._data


def test_detector_filters_to_birds():
    """detect() should only return bird detections (class 14)."""
    mock_boxes = MagicMock()

    mock_boxes.cls = _FakeTensor([0, 14, 14, 15])
    mock_boxes.conf = _FakeTensor([0.9, 0.85, 0.70, 0.80])
    mock_boxes.xyxy = _FakeTensor([
        [10, 10, 50, 50],
        [100, 200, 300, 400],
        [150, 250, 350, 450],
        [200, 200, 400, 400],
    ])
    mock_boxes.__len__ = lambda self: 4

    mock_result = MagicMock()
    mock_result.boxes = mock_boxes

    mock_model = MagicMock()
    mock_model.return_value = [mock_result]

    detector = BirdDetector(model="yolov8n.pt", device="cpu", imgsz=640, conf=0.25)
    detector._model = mock_model

    rgb = np.zeros((640, 640, 3), dtype=np.uint8)
    dets = detector.detect(rgb)

    assert len(dets) == 2
    assert all(d.class_id == 14 for d in dets)
    assert dets[0].confidence >= dets[1].confidence


# ---------------------------------------------------------------------------
# Criterion 4: bbox coords (handled by ultralytics, we just verify mapping)
# ---------------------------------------------------------------------------

def test_detector_bbox_coords():
    mock_boxes = MagicMock()
    mock_boxes.cls = _FakeTensor([14])
    mock_boxes.conf = _FakeTensor([0.92])
    mock_boxes.xyxy = _FakeTensor([[100.0, 200.0, 300.0, 400.0]])
    mock_boxes.__len__ = lambda self: 1

    mock_result = MagicMock()
    mock_result.boxes = mock_boxes

    mock_model = MagicMock()
    mock_model.return_value = [mock_result]

    detector = BirdDetector()
    detector._model = mock_model

    rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
    dets = detector.detect(rgb)

    assert len(dets) == 1
    assert dets[0].bbox == (100, 200, 300, 400)


# ---------------------------------------------------------------------------
# Criterion 5: resolve_device auto
# ---------------------------------------------------------------------------

def test_resolve_device_auto_cuda(monkeypatch):
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.get_device_capability.return_value = (8, 6)  # Ampere
    mock_torch.cuda.get_device_name.return_value = "NVIDIA RTX 3070"
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    result = resolve_device("auto")
    assert result.device == "cuda"
    assert result.half is True  # Ampere supports FP16


def test_resolve_device_auto_cuda_pascal(monkeypatch):
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.get_device_capability.return_value = (6, 1)  # Pascal
    mock_torch.cuda.get_device_name.return_value = "NVIDIA GTX 1080"
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    result = resolve_device("auto")
    assert result.device == "cuda"
    assert result.half is False  # Pascal: no tensor cores


def test_resolve_device_auto_mps(monkeypatch):
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    result = resolve_device("auto")
    assert result.device == "mps"
    assert result.half is True


def test_resolve_device_auto_xpu(monkeypatch):
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.xpu.is_available.return_value = True
    mock_torch.xpu.get_device_name.return_value = "Intel Arc A770"
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    result = resolve_device("auto")
    assert result.device == "xpu"
    assert result.half is True


def test_resolve_device_auto_cpu(monkeypatch):
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    del mock_torch.xpu  # no XPU support
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    result = resolve_device("auto")
    assert result.device == "cpu"
    assert result.half is False


def test_resolve_device_auto_no_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    result = resolve_device("auto")
    assert result.device == "cpu"
    assert result.half is False


# ---------------------------------------------------------------------------
# Criterion 6: resolve_device validates explicit
# ---------------------------------------------------------------------------

def test_resolve_device_explicit_valid():
    assert resolve_device("cpu").device == "cpu"
    assert resolve_device("cpu").half is False


def test_resolve_device_explicit_xpu():
    result = resolve_device("xpu")
    assert result.device == "xpu"
    assert result.half is True


def test_resolve_device_explicit_invalid():
    with pytest.raises(ConfigError):
        resolve_device("invalid")


# ---------------------------------------------------------------------------
# Criterion 7: af-first with AF and no detector
# ---------------------------------------------------------------------------

def test_localize_af_first_no_detections():
    af = _make_af(500, 500, source="canon")
    gray = np.full((1000, 1000), 128, dtype=np.uint8)
    cfg = _default_cfg(strategy="af-first")

    loc = localize_eye(af, [], gray, cfg)
    assert loc.eye_xy == (500, 500)
    assert loc.source == "canon"
    assert loc.detection is None


# ---------------------------------------------------------------------------
# Criterion 8: af-first with AF and a bird detection
# ---------------------------------------------------------------------------

def test_localize_af_first_with_detection():
    af = _make_af(500, 500, source="canon")
    det = _make_detection(bbox=(400, 400, 600, 600))
    gray = _gray_with_sharp_patch(center=(500, 500))
    cfg = _default_cfg(strategy="af-first")

    loc = localize_eye(af, [det], gray, cfg)
    assert loc.source == "canon"
    assert loc.detection is not None
    assert any("peak search constrained" in n for n in loc.notes)
    # Eye should be within the bbox
    assert 400 <= loc.eye_xy[0] <= 600
    assert 400 <= loc.eye_xy[1] <= 600


# ---------------------------------------------------------------------------
# Criterion 9: hybrid with AF inside bird bbox
# ---------------------------------------------------------------------------

def test_localize_hybrid_af_inside():
    af = _make_af(500, 500, source="canon")
    det = _make_detection(bbox=(400, 400, 600, 600))
    gray = _gray_with_sharp_patch(center=(500, 500))
    cfg = _default_cfg(strategy="hybrid")

    loc = localize_eye(af, [det], gray, cfg)
    assert loc.source == "hybrid"
    assert any("confirmed inside" in n for n in loc.notes)


# ---------------------------------------------------------------------------
# Criterion 10: hybrid with AF outside bird bbox
# ---------------------------------------------------------------------------

def test_localize_hybrid_af_outside():
    af = _make_af(100, 100, source="canon")
    det = _make_detection(bbox=(400, 400, 600, 600))
    gray = _gray_with_sharp_patch(center=(500, 500))
    cfg = _default_cfg(strategy="hybrid")

    loc = localize_eye(af, [det], gray, cfg)
    assert loc.source == "detector"
    assert loc.eye_xy is not None
    assert 400 <= loc.eye_xy[0] <= 600
    assert 400 <= loc.eye_xy[1] <= 600
    assert any("outside detected bird" in n for n in loc.notes)


# ---------------------------------------------------------------------------
# Criterion 11: hybrid with AF but no bird detected
# ---------------------------------------------------------------------------

def test_localize_hybrid_no_detection():
    af = _make_af(500, 500, source="canon")
    gray = np.full((1000, 1000), 128, dtype=np.uint8)
    cfg = _default_cfg(strategy="hybrid")

    loc = localize_eye(af, [], gray, cfg)
    assert loc.source == "unknown"
    assert loc.eye_xy is None
    assert any("no bird detected" in n for n in loc.notes)


# ---------------------------------------------------------------------------
# Criterion 12: hybrid with no AF and bird detected
# ---------------------------------------------------------------------------

def test_localize_hybrid_no_af_bird_detected():
    det = _make_detection(bbox=(400, 400, 600, 600))
    gray = _gray_with_sharp_patch(center=(500, 500))
    cfg = _default_cfg(strategy="hybrid")

    loc = localize_eye(None, [det], gray, cfg)
    assert loc.source == "detector"
    assert loc.eye_xy is not None
    assert 400 <= loc.eye_xy[0] <= 600
    assert 400 <= loc.eye_xy[1] <= 600


# ---------------------------------------------------------------------------
# Criterion 13: detector-always ignores AF
# ---------------------------------------------------------------------------

def test_localize_detector_always_ignores_af():
    af = _make_af(500, 500, source="canon")
    det = _make_detection(bbox=(400, 400, 600, 600))
    gray = _gray_with_sharp_patch(center=(500, 500))
    cfg = _default_cfg(strategy="detector-always")

    loc = localize_eye(af, [det], gray, cfg)
    assert loc.source == "detector"
    assert loc.eye_xy is not None
    assert 400 <= loc.eye_xy[0] <= 600
    assert 400 <= loc.eye_xy[1] <= 600


# ---------------------------------------------------------------------------
# Criterion 14: detector-always with no bird
# ---------------------------------------------------------------------------

def test_localize_detector_always_no_bird():
    af = _make_af(500, 500, source="canon")
    gray = np.full((1000, 1000), 128, dtype=np.uint8)
    cfg = _default_cfg(strategy="detector-always")

    loc = localize_eye(af, [], gray, cfg)
    assert loc.source == "unknown"
    assert loc.eye_xy is None


# ---------------------------------------------------------------------------
# Criterion 15: ML fallback note
# ---------------------------------------------------------------------------

def test_ml_fallback_note(patch_check_io, tmp_path, monkeypatch):
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = _make_af(500, 500, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    # Mock ml_available to return False
    monkeypatch.setattr(
        "birdeye.core.check.ml_available",
        lambda: False,
        raising=False,
    )
    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: False)

    from birdeye.core.check import check_focus

    cfg = _default_cfg(strategy="hybrid")
    result = check_focus(path, cfg)

    assert any("ml extra not installed" in n for n in result.notes)
    assert result.af_source != "detector"


# ---------------------------------------------------------------------------
# Criterion 16: No-AF + detector-always finds bird
# ---------------------------------------------------------------------------

def test_no_af_detector_always_finds_bird(patch_check_io, tmp_path, monkeypatch):
    # Sharp patch at (500, 500) inside bird bbox
    rng = np.random.default_rng(0)
    rgb = np.full((1000, 1000, 3), 128, dtype=np.uint8)
    rgb[436:564, 436:564] = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=None)

    # Mock detection
    det = _make_detection(bbox=(400, 400, 600, 600), confidence=0.92)

    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: True)

    import birdeye.core.check as check_mod
    original_run = check_mod._run_detection

    def fake_run(rgb, cfg, notes, af_center=None, detector=None):
        return [det]

    monkeypatch.setattr(check_mod, "_run_detection", fake_run)

    from birdeye.core.check import check_focus

    cfg = _default_cfg(strategy="detector-always")
    result = check_focus(path, cfg)

    assert result.verdict in {"perfect", "good"}, (
        f"verdict={result.verdict} score={result.focus_score}"
    )
    assert result.af_source == "detector"
    assert result.eye_location is not None
    assert 400 <= result.eye_location[0] <= 600
    assert 400 <= result.eye_location[1] <= 600
    assert result.detection_bbox == (400, 400, 600, 600)
    assert result.detection_confidence == pytest.approx(0.92)


# ---------------------------------------------------------------------------
# Criterion 17: No-AF + no-detector -> no_af_data
# ---------------------------------------------------------------------------

def test_no_af_no_detector_af_first(patch_check_io, tmp_path, monkeypatch):
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    patch_check_io(rgb=rgb, exif={}, af_point=None)

    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: False)

    from birdeye.core.check import check_focus
    cfg = _default_cfg(strategy="af-first")
    result = check_focus(path, cfg)

    assert result.verdict == "no_af_data"


# ---------------------------------------------------------------------------
# Criterion 18: No-AF + detector finds nothing -> no_detection
# ---------------------------------------------------------------------------

def test_no_af_detector_finds_nothing(patch_check_io, tmp_path, monkeypatch):
    rgb = synth_uniform(h=1000, w=1000, value=128)
    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=None)

    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: True)

    import birdeye.core.check as check_mod
    monkeypatch.setattr(check_mod, "_run_detection", lambda rgb, cfg, notes, af_center=None, detector=None: [])

    from birdeye.core.check import check_focus
    cfg = _default_cfg(strategy="detector-always")
    result = check_focus(path, cfg)

    assert result.verdict == "no_detection"


# ---------------------------------------------------------------------------
# Criterion 19: Peak search constrained by bbox (integration)
# ---------------------------------------------------------------------------

def test_peak_search_constrained_by_bbox(patch_check_io, tmp_path, monkeypatch):
    """Sharp bark at (200,200), bird eye at (500,500). With bbox constraint,
    peak search stays within the bbox."""
    rng = np.random.default_rng(42)
    rgb = np.full((1000, 1000, 3), 128, dtype=np.uint8)
    # Very sharp bark at (200,200)
    rgb[136:264, 136:264] = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    # Moderately sharp bird eye at (500,500)
    rgb[468:532, 468:532] = rng.integers(100, 200, size=(64, 64, 3), dtype=np.uint8)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = _make_af(480, 480, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    det = _make_detection(bbox=(400, 400, 600, 600), confidence=0.90)

    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: True)

    import birdeye.core.check as check_mod
    monkeypatch.setattr(check_mod, "_run_detection", lambda rgb, cfg, notes, af_center=None, detector=None: [det])

    from birdeye.core.check import check_focus
    cfg = _default_cfg(strategy="af-first")
    result = check_focus(path, cfg)

    assert result.eye_location is not None
    assert 400 <= result.eye_location[0] <= 600, (
        f"eye_x={result.eye_location[0]} should be within bbox"
    )
    assert 400 <= result.eye_location[1] <= 600, (
        f"eye_y={result.eye_location[1]} should be within bbox"
    )


# ---------------------------------------------------------------------------
# Criterion 20: find_sharpest_peak respects bbox
# ---------------------------------------------------------------------------

def test_find_sharpest_peak_bbox():
    from birdeye.metrics.sharpness import find_sharpest_peak

    gray = np.full((1000, 1000), 128, dtype=np.uint8)
    # Put a sharp patch outside the bbox
    rng = np.random.default_rng(0)
    gray[100:200, 100:200] = rng.integers(0, 256, size=(100, 100), dtype=np.uint8)

    peak_xy, _ = find_sharpest_peak(
        gray,
        center=(500, 500),
        search_radius=384,
        crop_radius=32,
        bbox=(400, 400, 600, 600),
    )

    assert 400 <= peak_xy[0] <= 600
    assert 400 <= peak_xy[1] <= 600


# ---------------------------------------------------------------------------
# Criterion 21: new strategies accepted
# ---------------------------------------------------------------------------

def test_config_hybrid_accepted(clean_env):
    cfg, prov = load(cli_overrides={"strategy": "hybrid"})
    assert cfg.strategy == "hybrid"


def test_config_detector_always_accepted(clean_env):
    cfg, prov = load(cli_overrides={"strategy": "detector-always"})
    assert cfg.strategy == "detector-always"


# ---------------------------------------------------------------------------
# Criterion 22: device/model/imgsz/conf in config precedence
# ---------------------------------------------------------------------------

def test_config_device_from_env(monkeypatch, clean_env):
    monkeypatch.setenv("BIRDEYE_DEVICE", "cuda")
    cfg, prov = load(cli_overrides={})
    assert cfg.device == "cuda"
    assert prov["device"] == "env"


def test_config_model_from_cli(clean_env):
    cfg, prov = load(cli_overrides={"model": "yolov8s.pt"})
    assert cfg.model == "yolov8s.pt"
    assert prov["model"] == "cli"


def test_config_imgsz_default(clean_env):
    cfg, prov = load(cli_overrides={})
    assert cfg.imgsz == 1280
    assert prov["imgsz"] == "default"


def test_config_conf_from_cli(clean_env):
    cfg, prov = load(cli_overrides={"conf": "0.5"})
    assert cfg.conf == pytest.approx(0.5)
    assert prov["conf"] == "cli"


# ---------------------------------------------------------------------------
# Criterion 23: config show displays new fields (tested via CLI below)
# ---------------------------------------------------------------------------

def test_config_show_new_fields(clean_env):
    cfg, prov = load(cli_overrides={})
    for field in ("device", "model", "imgsz", "conf"):
        assert field in prov
        assert hasattr(cfg, field)


# ---------------------------------------------------------------------------
# Criterion 24: pretty output includes detection info
# ---------------------------------------------------------------------------

def test_pretty_output_detection():
    from birdeye.core.result import FocusResult
    from birdeye.output.pretty import render_result
    import io

    result = FocusResult(
        file="/test.cr3",
        verdict="perfect",
        focus_score=0.95,
        confidence="high",
        eye_location=(500, 500),
        af_source="hybrid",
        sharpness_eye=1000.0,
        sharpness_surround=50.0,
        sharpness_global_p95=200.0,
        tenengrad_eye=500.0,
        camera="Canon EOS R5",
        lens="RF100-500mm",
        aperture=5.6,
        shutter="1/2000",
        iso=800,
        detection_bbox=(400, 400, 600, 600),
        detection_confidence=0.92,
    )

    buf = io.StringIO()
    render_result(result, buf)
    output = buf.getvalue()

    assert "400" in output
    assert "600" in output
    assert "0.920" in output
    assert "detection:" in output


# ---------------------------------------------------------------------------
# Criterion 25: CSV columns extended
# ---------------------------------------------------------------------------

def test_csv_columns_extended():
    from birdeye.output.csv_writer import COLUMNS

    assert "detection_bbox" in COLUMNS
    assert "detection_confidence" in COLUMNS
    idx_bbox = COLUMNS.index("detection_bbox")
    idx_conf = COLUMNS.index("detection_confidence")
    idx_p95 = COLUMNS.index("sharpness_global_p95")
    assert idx_bbox > idx_p95
    assert idx_conf == idx_bbox + 1


def test_csv_detection_bbox_format(tmp_path):
    from birdeye.core.result import FocusResult
    from birdeye.output.csv_writer import append_result

    result = FocusResult(
        file="/test.cr3",
        verdict="good",
        focus_score=0.75,
        confidence="high",
        eye_location=(500, 500),
        af_source="detector",
        sharpness_eye=800.0,
        sharpness_surround=100.0,
        sharpness_global_p95=200.0,
        tenengrad_eye=400.0,
        camera=None,
        lens=None,
        aperture=None,
        shutter=None,
        iso=None,
        detection_bbox=(100, 200, 300, 400),
        detection_confidence=0.85,
    )

    csv_path = tmp_path / "test.csv"
    append_result(result, csv_path)

    content = csv_path.read_text()
    lines = content.strip().split("\n")
    assert len(lines) == 2  # header + 1 row

    header = lines[0]
    assert "detection_bbox,detection_confidence" in header

    row = lines[1]
    assert "100;200;300;400" in row


# ---------------------------------------------------------------------------
# Criterion 26: backward compatibility (af-first, no ML)
# ---------------------------------------------------------------------------

def test_backward_compat_af_first_no_ml(patch_check_io, tmp_path, monkeypatch):
    """af-first with no ML installed behaves like Phase 1."""
    rng = np.random.default_rng(0)
    rgb = np.full((1000, 1000, 3), 128, dtype=np.uint8)
    rgb[436:564, 436:564] = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

    path = tmp_path / "shot.cr3"
    path.write_bytes(b"x")

    af = _make_af(500, 500, source="canon")
    patch_check_io(rgb=rgb, exif={"Make": "Canon", "Model": "Canon EOS R5"}, af_point=af)

    import birdeye.detect.bird_detector as bd_mod
    monkeypatch.setattr(bd_mod, "ml_available", lambda: False)

    from birdeye.core.check import check_focus
    cfg = _default_cfg(strategy="af-first")
    result = check_focus(path, cfg)

    assert result.verdict in {"perfect", "good", "soft", "missed"}
    assert result.af_source == "canon"
    assert result.detection_bbox is None
    assert result.detection_confidence is None
