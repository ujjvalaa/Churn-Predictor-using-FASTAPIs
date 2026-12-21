import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "churn.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    n_customers INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_id INTEGER NOT NULL REFERENCES uploads(id),
    customer_id TEXT NOT NULL,
    churn_prob REAL NOT NULL,
    risk_label TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_upload ON predictions(upload_id);
"""


def init_db(path=DB_PATH):
    """Open a connection (use ':memory:' in tests) and make sure tables exist."""
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def save_results(conn, filename, results_df):
    """Store one upload and all its predictions. Returns the new upload id."""
    with conn:  # one transaction: all rows saved, or none
        cur = conn.execute(
            "INSERT INTO uploads (filename, uploaded_at, n_customers) VALUES (?, ?, ?)",
            (filename, datetime.now(timezone.utc).isoformat(), len(results_df)),
        )
        upload_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO predictions (upload_id, customer_id, churn_prob, risk_label) "
            "VALUES (?, ?, ?, ?)",
            [
                (upload_id, r.customer_id, float(r.churn_prob), r.risk_label)
                for r in results_df.itertuples(index=False)
            ],
        )
    return upload_id


def get_upload(conn, upload_id):
    row = conn.execute("SELECT * FROM uploads WHERE id = ?", (upload_id,)).fetchone()
    return dict(row) if row else None


def get_results(conn, upload_id):
    """Predictions for an upload, highest risk first. Empty list if none."""
    rows = conn.execute(
        "SELECT customer_id, churn_prob, risk_label FROM predictions "
        "WHERE upload_id = ? ORDER BY churn_prob DESC",
        (upload_id,),
    ).fetchall()
    return [dict(r) for r in rows]
