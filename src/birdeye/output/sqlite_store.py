"""SQLite sink for batch results.

Schema is idempotent (``CREATE TABLE IF NOT EXISTS``). The ``results`` table
has one row per file (primary key ``file``); reruns ``INSERT OR REPLACE``.
The ``runs`` table records each batch invocation with the resolved config.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from ..core.result import FocusResult

log = logging.getLogger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    file TEXT PRIMARY KEY,
    mtime INTEGER,
    size INTEGER,
    verdict TEXT,
    focus_score REAL,
    confidence TEXT,
    eye_x INTEGER,
    eye_y INTEGER,
    af_source TEXT,
    sharpness_eye REAL,
    sharpness_surround REAL,
    sharpness_global_p95 REAL,
    detection_bbox TEXT,
    detection_confidence REAL,
    camera TEXT,
    lens TEXT,
    aperture REAL,
    shutter TEXT,
    iso INTEGER,
    suggestions TEXT,
    run_id TEXT,
    run_ts TEXT,
    triage_skipped INTEGER DEFAULT 0,
    score_substrate TEXT DEFAULT 'libraw'
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    run_ts TEXT,
    n_files INTEGER,
    cfg_json TEXT
);
"""


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply additive schema migrations for pre-triage DBs.

    ``ALTER TABLE … ADD COLUMN`` is idempotent only if guarded; the
    ``OperationalError`` on a re-add is benign.
    """
    try:
        conn.execute(
            "ALTER TABLE results ADD COLUMN triage_skipped INTEGER DEFAULT 0"
        )
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute(
            "ALTER TABLE results ADD COLUMN score_substrate TEXT DEFAULT 'libraw'"
        )
    except sqlite3.OperationalError:
        pass


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(_SCHEMA)
    _migrate(conn)
    return conn


def init_db(db_path: Path) -> None:
    """Create the schema if missing. Safe to call repeatedly."""
    with _connect(Path(db_path)) as conn:
        conn.commit()


def record_run(
    db_path: Path,
    run_id: str,
    run_ts: str,
    n_files: int,
    cfg_json: str,
) -> None:
    """Insert or replace the row for this batch invocation in ``runs``."""
    with _connect(Path(db_path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO runs(run_id, run_ts, n_files, cfg_json) "
            "VALUES (?, ?, ?, ?)",
            (run_id, run_ts, int(n_files), cfg_json),
        )
        conn.commit()


def upsert_result(
    db_path: Path,
    result: FocusResult,
    mtime: int,
    size: int,
    run_id: str,
    run_ts: str,
) -> None:
    """Insert/replace one ``results`` row."""
    eye_x, eye_y = (
        (None, None) if result.eye_location is None else result.eye_location
    )
    bbox = (
        None
        if result.detection_bbox is None
        else ";".join(str(v) for v in result.detection_bbox)
    )
    suggestions = ";".join(s.replace(";", ",") for s in result.suggestions)
    with _connect(Path(db_path)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO results(
                file, mtime, size, verdict, focus_score, confidence,
                eye_x, eye_y, af_source,
                sharpness_eye, sharpness_surround, sharpness_global_p95,
                detection_bbox, detection_confidence,
                camera, lens, aperture, shutter, iso,
                suggestions, run_id, run_ts, triage_skipped,
                score_substrate
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                result.file,
                int(mtime),
                int(size),
                result.verdict,
                result.focus_score,
                result.confidence,
                None if eye_x is None else int(eye_x),
                None if eye_y is None else int(eye_y),
                result.af_source,
                result.sharpness_eye,
                result.sharpness_surround,
                result.sharpness_global_p95,
                bbox,
                result.detection_confidence,
                result.camera,
                result.lens,
                result.aperture,
                result.shutter,
                result.iso,
                suggestions,
                run_id,
                run_ts,
                1 if result.triage_skipped else 0,
                result.score_substrate,
            ),
        )
        conn.commit()


def config_to_json(cfg_dict: dict[str, Any]) -> str:
    """Serialize a resolved Config dict for ``runs.cfg_json``.

    Path values are stringified; tuples become lists; booleans stay booleans.
    """
    def _default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, tuple):
            return list(value)
        return str(value)

    return json.dumps(cfg_dict, default=_default, sort_keys=True)
