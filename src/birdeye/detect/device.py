"""Auto-detect compute device and precision for ML inference.

Supports NVIDIA CUDA, Apple MPS, Intel XPU (Arc), and CPU fallback.
Lazy-imports torch so the module loads without ML deps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..errors import ConfigError

log = logging.getLogger(__name__)

_VALID_DEVICES = {"cuda", "mps", "cpu", "xpu", "auto"}


@dataclass
class DeviceConfig:
    """Resolved device and precision settings."""

    device: str
    half: bool  # FP16 inference
    gpu_name: str | None = None


# NVIDIA architectures and their FP16 capability.
# Pascal (compute 6.x): no tensor cores, FP16 is 1/64th speed — use FP32.
# Turing (compute 7.x): tensor cores, FP16 works but mixed-precision overhead.
# Ampere (compute 8.x): excellent FP16.
# Ada Lovelace (compute 8.9): excellent FP16.
# Hopper (compute 9.x): excellent FP16.
_NVIDIA_FP16_COMPUTE_MIN = 7.0  # Turing and above


def _nvidia_supports_fp16() -> bool:
    """Check if the current NVIDIA GPU supports efficient FP16."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        cap = torch.cuda.get_device_capability(0)
        compute = cap[0] + cap[1] / 10.0
        name = torch.cuda.get_device_name(0)
        if compute < _NVIDIA_FP16_COMPUTE_MIN:
            log.info(
                "%s (compute %.1f) — FP16 disabled (no tensor cores)",
                name, compute,
            )
            return False
        log.info("%s (compute %.1f) — FP16 enabled", name, compute)
        return True
    except Exception:
        return False


def _get_gpu_name(device: str) -> str | None:
    try:
        import torch
        if device == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if device == "mps":
            return "Apple Silicon (MPS)"
        if device == "xpu":
            return torch.xpu.get_device_name(0)
    except Exception:
        pass
    return None


def resolve_device(requested: str = "auto") -> DeviceConfig:
    """Return the device string and precision for ultralytics/torch.

    ``"auto"`` probes for CUDA, then MPS, then XPU, falling back to CPU.
    Precision is auto-selected per GPU architecture.
    """
    if requested not in _VALID_DEVICES:
        raise ConfigError(
            f"device must be one of {sorted(_VALID_DEVICES)}, got {requested!r}"
        )

    if requested != "auto":
        half = _should_use_half(requested)
        return DeviceConfig(
            device=requested, half=half, gpu_name=_get_gpu_name(requested),
        )

    try:
        import torch
    except ImportError:
        return DeviceConfig(device="cpu", half=False)

    if torch.cuda.is_available():
        half = _nvidia_supports_fp16()
        return DeviceConfig(
            device="cuda", half=half,
            gpu_name=torch.cuda.get_device_name(0),
        )

    try:
        if torch.backends.mps.is_available():
            return DeviceConfig(
                device="mps", half=True,
                gpu_name="Apple Silicon (MPS)",
            )
    except AttributeError:
        pass

    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return DeviceConfig(
                device="xpu", half=True,
                gpu_name=torch.xpu.get_device_name(0),
            )
    except Exception:
        pass

    return DeviceConfig(device="cpu", half=False)


def _should_use_half(device: str) -> bool:
    """Determine FP16 support for an explicitly requested device."""
    if device == "cpu":
        return False
    if device == "mps":
        return True
    if device == "xpu":
        return True
    if device == "cuda":
        return _nvidia_supports_fp16()
    return False
