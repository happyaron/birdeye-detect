"""Conservative crop and exposure suggestion engine (Phase 2).

Pure NumPy. No I/O. Default behavior is silence — most photos produce ``[]``.
See `engine.compute_suggestions` for the entry point.
"""

from __future__ import annotations

from .engine import compute_suggestions

__all__ = ["compute_suggestions"]
