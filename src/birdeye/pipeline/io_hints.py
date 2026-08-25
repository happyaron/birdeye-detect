"""OS-level I/O hints for the batch pipeline.

Two helpers:

- :func:`is_rotational` checks whether a path lives on a spinning HDD via
  ``/sys/block/<dev>/queue/rotational``. Used to log a hint when the user's
  ``--workers`` setting will likely cause seek thrashing.
- :func:`prefetch_file` calls ``posix_fadvise(WILLNEED + SEQUENTIAL)`` on a
  path so the kernel can readahead the file into page cache while the
  decode worker waits its turn in the pool. Best-effort: silent failure.

Both are no-ops on platforms that don't expose the relevant syscalls
(Windows, macOS for ``rotational``; macOS lacks ``posix_fadvise`` entirely).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def is_rotational(path: Path) -> bool | None:
    """Return True if *path* lives on a spinning disk, False if SSD/NVMe.

    Returns None on any platform/filesystem where we can't tell — caller
    treats unknown as "don't warn".

    Linux-only; reads ``/sys/block/<dev>/queue/rotational``. ZFS / LVM /
    BTRFS / etc. report their underlying device unless layered too deeply.
    """
    # os.major / os.minor are Unix-only (HAVE_DEVICE_MACROS); on Windows
    # the attributes don't exist at all, so probe before calling.
    os_major = getattr(os, "major", None)
    os_minor = getattr(os, "minor", None)
    if os_major is None or os_minor is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    # Major/minor of the device this inode lives on.
    major = os_major(st.st_dev)
    minor = os_minor(st.st_dev)
    # Walk /sys/block to find the device name. Disk partitions live under
    # /sys/block/<dev>/<partN>; we want the parent disk.
    try:
        sys_block = Path("/sys/block")
        if not sys_block.is_dir():
            return None
        for dev in sys_block.iterdir():
            dev_file = dev / "dev"
            if not dev_file.exists():
                continue
            try:
                d_major, d_minor = dev_file.read_text().strip().split(":")
                if int(d_major) == major:
                    # Whole-disk match — check rotational flag.
                    if int(d_minor) == minor:
                        rot = (dev / "queue" / "rotational").read_text().strip()
                        return rot == "1"
                    # Partition: walk children.
                    for part in dev.iterdir():
                        pdev = part / "dev"
                        if not pdev.exists():
                            continue
                        try:
                            pma, pmi = pdev.read_text().strip().split(":")
                            if int(pma) == major and int(pmi) == minor:
                                rot = (
                                    dev / "queue" / "rotational"
                                ).read_text().strip()
                                return rot == "1"
                        except (OSError, ValueError):
                            continue
            except (OSError, ValueError):
                continue
    except OSError:
        return None
    return None


def prefetch_file(path: Path) -> None:
    """Hint the kernel to readahead *path* with WILLNEED + SEQUENTIAL.

    Best-effort. Silent on platforms missing ``posix_fadvise`` (macOS) or
    when the file isn't openable for reading. The actual decode pass will
    surface any real read errors.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    if fadvise is None:
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        # SEQUENTIAL hints the kernel to do larger-window readahead.
        # WILLNEED kicks off the readahead now so by the time libraw opens
        # the file most of it is already in page cache.
        try:
            fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        except OSError:
            pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
