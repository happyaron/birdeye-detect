"""Resume support for the batch pipeline.

Reads an existing ``results.csv`` and returns the set of resume keys for rows
already on disk. Each key is ``(abs_path: str, mtime: int, size: int)`` —
the same tuple ``key_for`` produces given a filesystem path.

Schema-drift detection lives in :func:`birdeye.output.csv_writer.check_batch_csv_header`
and is called before this module so the resume read can assume a known
column layout.
"""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path

from ..output.csv_writer import BATCH_COLUMNS, CsvSchemaMismatch

log = logging.getLogger(__name__)

ResumeKey = tuple[str, int, int]


def key_for(path: Path) -> ResumeKey:
    """Resume-key tuple for a candidate input file."""
    p = Path(path)
    st = p.stat()
    return (str(p.resolve()), int(st.st_mtime), int(st.st_size))


def load_done(results_csv: Path) -> set[ResumeKey]:
    """Return the set of resume keys present in ``results_csv``.

    Empty / absent file -> empty set. Rows with malformed ``mtime`` / ``size``
    are skipped (with a DEBUG log) — those rows simply won't suppress a
    re-process, which is the safe fallback.
    """
    results_csv = Path(results_csv)
    if not results_csv.exists() or os.path.getsize(results_csv) == 0:
        return set()

    done: set[ResumeKey] = set()
    try:
        with open(results_csv, encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                return set()
            if tuple(header) != BATCH_COLUMNS:
                # Fail loud on schema drift instead of silently returning an
                # empty resume set (which would re-process every file and
                # corrupt the CSV further). The CLI maps CsvSchemaMismatch ->
                # exit 2; --force is the documented escape hatch.
                raise CsvSchemaMismatch(
                    f"results.csv header mismatch; pass --force or delete the file: {results_csv}"
                )
            idx_file = header.index("file")
            idx_mtime = header.index("mtime")
            idx_size = header.index("size")
            for row in reader:
                if len(row) <= max(idx_file, idx_mtime, idx_size):
                    continue
                try:
                    done.add((row[idx_file], int(row[idx_mtime]), int(row[idx_size])))
                except (ValueError, TypeError) as exc:
                    log.debug("skipping malformed row in %s: %s", results_csv, exc)
    except OSError as exc:
        log.warning("could not read %s: %s; resume disabled", results_csv, exc)
        return set()
    return done
