"""
Database models and CRUD operations for deepfake detection results.
"""

import os
import json
import sqlite3
from typing import Dict, Any, List, Optional

# Default database path: results.db in the project root
DEFAULT_DB = os.path.join(os.path.dirname(__file__), '..', 'results.db')


def _get_connection(db_path: str) -> sqlite3.Connection:
    """Create a connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str = DEFAULT_DB) -> None:
    """
    Create tables if they don't exist. Safe to call multiple times.
    Enables PRAGMA foreign_keys = ON.
    """
    conn = _get_connection(db_path)
    try:
        conn.executescript("""
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS analyses (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp           TEXT DEFAULT (datetime('now')),

                -- Video info
                video_name          TEXT NOT NULL,
                video_path          TEXT,

                -- Final output
                verdict             TEXT NOT NULL,
                final_score         REAL NOT NULL,

                -- Module scores
                blink_score         REAL,
                blink_rate          REAL,
                blink_interval_cv   REAL,
                sync_score          REAL,
                av_correlation      REAL,
                av_lag              REAL,
                texture_score       REAL,
                texture_var         REAL,
                vsr_score           REAL,

                -- Metadata
                sync_status         TEXT,
                percent_reliable    REAL,
                reasons             TEXT,
                output_dir          TEXT
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id     INTEGER NOT NULL
                                    REFERENCES analyses(id) ON DELETE CASCADE,
                submitted_at    TEXT DEFAULT (datetime('now')),
                system_verdict  TEXT NOT NULL,
                ground_truth    TEXT NOT NULL,
                notes           TEXT
            );
        """)
        conn.commit()
    finally:
        conn.close()


def save_analysis(db_path: str, data: Dict[str, Any]) -> int:
    """
    Insert one forensic analysis result.

    Args:
        db_path: Path to SQLite database
        data: Dictionary containing at minimum:
            - video_name (required)
            - verdict (required)
            - final_score (required)
            All other fields are optional.

    Returns:
        int: The new analysis ID (from cursor.lastrowid)
    """
    # Convert reasons list to JSON string if needed
    reasons = data.get('reasons')
    if isinstance(reasons, list):
        reasons = json.dumps(reasons)

    conn = _get_connection(db_path)
    try:
        cursor = conn.execute("""
            INSERT INTO analyses (
                video_name, video_path, verdict, final_score,
                blink_score, blink_rate, blink_interval_cv,
                sync_score, av_correlation, av_lag,
                texture_score, texture_var, vsr_score,
                sync_status, percent_reliable, reasons, output_dir
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data['video_name'],
            data.get('video_path'),
            data['verdict'],
            data['final_score'],
            data.get('blink_score'),
            data.get('blink_rate'),
            data.get('blink_interval_cv'),
            data.get('sync_score'),
            data.get('av_correlation'),
            data.get('av_lag'),
            data.get('texture_score'),
            data.get('texture_var'),
            data.get('vsr_score'),
            data.get('sync_status'),
            data.get('percent_reliable'),
            reasons,
            data.get('output_dir'),
        ))
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def save_feedback(
    db_path: str,
    analysis_id: int,
    ground_truth: str,
    notes: Optional[str] = None
) -> None:
    """
    Attach ground-truth label to an existing analysis.

    Args:
        db_path: Path to SQLite database
        analysis_id: ID of the analysis to label
        ground_truth: Must be exactly 'REAL' or 'FAKE' (case-insensitive input)
        notes: Optional text notes

    Raises:
        ValueError: If ground_truth not in ['REAL', 'FAKE']
        ValueError: If analysis_id doesn't exist
    """
    ground_truth = ground_truth.strip().upper()
    if ground_truth not in ('REAL', 'FAKE'):
        raise ValueError(
            f"ground_truth must be 'REAL' or 'FAKE', got '{ground_truth}'"
        )

    conn = _get_connection(db_path)
    try:
        # Fetch the system verdict from the linked analysis
        row = conn.execute(
            "SELECT id, verdict FROM analyses WHERE id = ?", (analysis_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Analysis ID {analysis_id} does not exist")

        system_verdict = row['verdict']

        # Delete existing feedback if any (allow re-labeling)
        conn.execute(
            "DELETE FROM feedback WHERE analysis_id = ?", (analysis_id,)
        )

        # Insert new feedback with system verdict
        conn.execute("""
            INSERT INTO feedback (analysis_id, system_verdict, ground_truth, notes)
            VALUES (?, ?, ?, ?)
        """, (analysis_id, system_verdict, ground_truth, notes))
        conn.commit()
    finally:
        conn.close()


def get_all_results(db_path: str) -> List[Dict]:
    """
    Return all analyses joined with feedback (if any).

    Returns:
        List of dicts with all analyses columns plus:
        - ground_truth (None if no feedback)
        - feedback_notes
        - feedback_date
        - result_status: 'CORRECT', 'WRONG', or 'PENDING'
    """
    conn = _get_connection(db_path)
    try:
        rows = conn.execute("""
            SELECT
                a.*,
                f.system_verdict AS feedback_system_verdict,
                f.ground_truth,
                f.notes AS feedback_notes,
                f.submitted_at AS feedback_date
            FROM analyses a
            LEFT JOIN feedback f ON a.id = f.analysis_id
            ORDER BY a.id DESC
        """).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            # Compute result_status
            if d['ground_truth'] is None:
                d['result_status'] = 'PENDING'
            else:
                # Normalize verdict for comparison (strip parenthetical suffixes)
                verdict_normalized = d['verdict'].split('(')[0].strip().upper()
                gt = d['ground_truth'].strip().upper()
                if verdict_normalized == gt:
                    d['result_status'] = 'CORRECT'
                else:
                    d['result_status'] = 'WRONG'
            results.append(d)
        return results
    finally:
        conn.close()


def get_by_id(db_path: str, analysis_id: int) -> Optional[Dict]:
    """
    Get single analysis by ID with feedback.

    Returns:
        Dict with same fields as get_all_results(), or None if not found.
    """
    conn = _get_connection(db_path)
    try:
        row = conn.execute("""
            SELECT
                a.*,
                f.system_verdict AS feedback_system_verdict,
                f.ground_truth,
                f.notes AS feedback_notes,
                f.submitted_at AS feedback_date
            FROM analyses a
            LEFT JOIN feedback f ON a.id = f.analysis_id
            WHERE a.id = ?
        """, (analysis_id,)).fetchone()

        if row is None:
            return None

        d = dict(row)
        if d['ground_truth'] is None:
            d['result_status'] = 'PENDING'
        else:
            verdict_normalized = d['verdict'].split('(')[0].strip().upper()
            gt = d['ground_truth'].strip().upper()
            if verdict_normalized == gt:
                d['result_status'] = 'CORRECT'
            else:
                d['result_status'] = 'WRONG'
        return d
    finally:
        conn.close()
