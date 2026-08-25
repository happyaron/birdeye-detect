"""Spec § 6.8 / § 7.18 — SQLite ``score_substrate`` migration is idempotent.

The Mode B feature adds a ``score_substrate`` column to ``results``.
Existing pre-Mode-B databases must be migrated additively without
data loss; re-opening a migrated DB must NOT raise.

The migration runs inside ``sqlite_store._connect`` via
``_migrate(conn)`` which calls
``ALTER TABLE results ADD COLUMN score_substrate ...`` wrapped in
``try / except sqlite3.OperationalError`` so the second call is a
no-op (sqlite raises OperationalError when the column already exists).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

_OLD_SCHEMA = """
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
    run_ts TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    run_ts TEXT,
    n_files INTEGER,
    cfg_json TEXT
);
"""


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def test_migration_adds_score_substrate_to_legacy_db(tmp_path: Path) -> None:
    db_path = tmp_path / "results.sqlite"
    # Create the OLD schema by hand.
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(_OLD_SCHEMA)
        # Seed one row to make sure migration preserves data.
        conn.execute(
            "INSERT INTO results(file, verdict) VALUES (?, ?)",
            ("legacy.cr3", "good"),
        )
        conn.commit()

    pre_cols = []
    with sqlite3.connect(str(db_path)) as c:
        pre_cols = _columns(c, "results")
    assert "score_substrate" not in pre_cols, pre_cols
    # The `triage_skipped` column is also added by a prior migration —
    # this old schema is intentionally older than both, so the migration
    # runs end-to-end.
    assert "triage_skipped" not in pre_cols, pre_cols

    # Open via the Mode B-aware store — runs _migrate inside _connect.
    from birdeye.output.sqlite_store import init_db

    init_db(db_path)

    with sqlite3.connect(str(db_path)) as c:
        post_cols = _columns(c, "results")
    assert "score_substrate" in post_cols, post_cols
    assert "triage_skipped" in post_cols, post_cols

    # Legacy data preserved.
    with sqlite3.connect(str(db_path)) as c:
        rows = list(
            c.execute("SELECT file, verdict, score_substrate FROM results")
        )
    assert len(rows) == 1
    assert rows[0][0] == "legacy.cr3"
    assert rows[0][1] == "good"
    # Default value applies to the pre-existing row.
    assert rows[0][2] == "libraw"


def test_migration_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "results.sqlite"
    from birdeye.output.sqlite_store import init_db

    # First open: creates the table with the new column.
    init_db(db_path)
    # Second open: the ALTER TABLE attempt must be caught and ignored.
    init_db(db_path)
    init_db(db_path)  # third open for good measure

    with sqlite3.connect(str(db_path)) as c:
        cols = _columns(c, "results")
    # The column appears exactly once.
    assert cols.count("score_substrate") == 1, cols


def test_upsert_writes_substrate_field(tmp_path: Path) -> None:
    """End-to-end: a FocusResult with score_substrate='preview' is
    persisted as such, and the default 'libraw' is persisted otherwise."""
    from birdeye.core.result import FocusResult
    from birdeye.output.sqlite_store import init_db, upsert_result

    db_path = tmp_path / "results.sqlite"
    init_db(db_path)

    libraw_result = FocusResult(
        file="a.cr3", verdict="good", focus_score=0.7, confidence="medium",
        eye_location=None, af_source="canon",
        sharpness_eye=10.0, sharpness_surround=5.0,
        sharpness_global_p95=8.0, tenengrad_eye=12.0,
        camera="Canon EOS R5", lens=None, aperture=4.0, shutter="0.005",
        iso=800,
    )
    preview_result = FocusResult(
        file="b.cr3", verdict="good", focus_score=0.8, confidence="high",
        eye_location=None, af_source="canon",
        sharpness_eye=10.0, sharpness_surround=5.0,
        sharpness_global_p95=8.0, tenengrad_eye=12.0,
        camera="Canon EOS R5", lens=None, aperture=4.0, shutter="0.005",
        iso=800,
        score_substrate="preview",
    )
    upsert_result(db_path, libraw_result, 0, 0, "run", "ts")
    upsert_result(db_path, preview_result, 0, 0, "run", "ts")

    with sqlite3.connect(str(db_path)) as c:
        rows = dict(
            c.execute("SELECT file, score_substrate FROM results").fetchall()
        )
    assert rows == {"a.cr3": "libraw", "b.cr3": "preview"}
