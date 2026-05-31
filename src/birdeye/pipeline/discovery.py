"""Filesystem walker for the batch pipeline.

Pure I/O — no model loading, no EXIF probing. Returns a deterministically
sorted list of RAW paths. Hidden directories (leading ``.``) are skipped, as
is an optional explicit ``skip_dir`` (used to keep the batch's own out-dir
from being re-discovered when it lives inside the input tree).
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

RAW_EXTENSIONS: tuple[str, ...] = (".cr3", ".arw")


def _is_raw(path: Path) -> bool:
    return path.suffix.lower() in RAW_EXTENSIONS


def _walk_recursive(root: Path, skip_dir: Path | None) -> list[Path]:
    skip_resolved = skip_dir.resolve() if skip_dir is not None else None
    found: list[Path] = []
    # iterative DFS so we can prune hidden / skipped directories without
    # paying for an entries-then-filter pass through os.walk.
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except (OSError, PermissionError) as exc:
            log.debug("could not iterate %s: %s", current, exc)
            continue
        for entry in entries:
            try:
                if entry.is_symlink():
                    # follow only regular-file targets on the same filesystem
                    try:
                        target = entry.resolve(strict=True)
                    except (OSError, RuntimeError) as exc:
                        log.debug("symlink %s unreadable: %s", entry, exc)
                        continue
                    if not target.is_file():
                        log.debug("symlink %s targets non-file; skipping", entry)
                        continue
                    if _is_raw(entry):
                        found.append(entry)
                    continue
                if entry.is_dir():
                    if entry.name.startswith("."):
                        continue
                    if skip_resolved is not None and entry.resolve() == skip_resolved:
                        continue
                    stack.append(entry)
                elif entry.is_file() and _is_raw(entry):
                    found.append(entry)
            except OSError as exc:
                log.debug("stat failed for %s: %s", entry, exc)
                continue
    return found


def _walk_flat(root: Path) -> list[Path]:
    try:
        entries = list(root.iterdir())
    except (OSError, PermissionError) as exc:
        log.debug("could not iterate %s: %s", root, exc)
        return []
    return [e for e in entries if e.is_file() and _is_raw(e)]


def discover(
    root: Path, recursive: bool = True, skip_dir: Path | None = None
) -> list[Path]:
    """Return RAW (.CR3 / .ARW) paths under ``root``, lexicographically sorted.

    ``root`` must exist and be a directory; the CLI validates this before
    calling. When ``recursive=False`` only top-level entries are searched.
    """
    root = Path(root)
    if not root.exists() or not root.is_dir():
        return []
    if recursive:
        paths = _walk_recursive(root, skip_dir=skip_dir)
    else:
        paths = _walk_flat(root)
    return sorted(paths, key=lambda p: str(p))
