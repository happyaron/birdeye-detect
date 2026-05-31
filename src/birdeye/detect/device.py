"""Auto-detect compute device for ML inference.

Pure function, no I/O. Lazy-imports torch so the module loads without ML deps.
"""

from __future__ import annotations

from ..errors import ConfigError

_VALID_DEVICES = {"cuda", "mps", "cpu"}


def resolve_device(requested: str = "auto") -> str:
    """Return the compute device string for ultralytics/torch.

    ``"auto"`` probes torch for CUDA, then MPS, falling back to CPU.
    Explicit values are validated against ``{"cuda", "mps", "cpu"}``.
    If torch is not installed, always returns ``"cpu"``.
    """
    if requested != "auto":
        if requested not in _VALID_DEVICES:
            raise ConfigError(
                f"device must be one of {sorted(_VALID_DEVICES)} or 'auto', "
                f"got {requested!r}"
            )
        return requested

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except AttributeError:
        pass
    return "cpu"
