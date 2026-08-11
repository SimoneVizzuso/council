import sqlite3
from pathlib import Path

from src.config import settings
from src.state import AgentState

DB_PATH = Path("data/concilio.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    final_score INTEGER,
    total_iterations INTEGER,
    unified_proposal TEXT,
    model_agent_a TEXT,
    model_agent_b TEXT,
    model_slm TEXT,
    score_threshold INTEGER,
    max_iterations INTEGER,
    converged INTEGER,
    duration_seconds REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS iterations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    iteration_number INTEGER NOT NULL,
    proposal_a TEXT,
    proposal_b TEXT,
    unified_proposal TEXT,
    critique TEXT,
    score INTEGER,
    feedback TEXT,
    proposal_a_chars INTEGER,
    proposal_b_chars INTEGER,
    unified_proposal_chars INTEGER,
    critique_chars INTEGER,
    feedback_chars INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS node_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    iteration_number INTEGER,
    node_name TEXT NOT NULL,
    duration_seconds REAL,
    output_chars INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

_SESSIONS_COLUMNS: dict[str, str] = {
    "model_agent_a": "TEXT",
    "model_agent_b": "TEXT",
    "model_slm": "TEXT",
    "score_threshold": "INTEGER",
    "max_iterations": "INTEGER",
    "converged": "INTEGER",
    "duration_seconds": "REAL",
}

_ITERATIONS_COLUMNS: dict[str, str] = {
    "proposal_a_chars": "INTEGER",
    "proposal_b_chars": "INTEGER",
    "unified_proposal_chars": "INTEGER",
    "critique_chars": "INTEGER",
    "feedback_chars": "INTEGER",
}


def _migrate_columns(
    conn: sqlite3.Connection, table: str, columns: dict[str, str]
) -> None:
    """Add columns to a table that predates them, without touching its data.

    `CREATE TABLE IF NOT EXISTS` is a no-op on a table that already exists,
    so a `data/concilio.db` created before these columns were added would
    otherwise keep the old schema forever and every `INSERT` referencing a
    new column would fail with `sqlite3.OperationalError`.
    """
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, column_type in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {column_type}")


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA)
    _migrate_columns(conn, "sessions", _SESSIONS_COLUMNS)
    _migrate_columns(conn, "iterations", _ITERATIONS_COLUMNS)
    conn.commit()
    return conn


def save_session(conn: sqlite3.Connection, state: AgentState) -> int:
    node_metrics = state.get("node_metrics", [])
    total_duration = sum(m.get("duration_seconds") or 0 for m in node_metrics)
    converged = 1 if state["score"] >= settings.score_threshold else 0

    cursor = conn.execute(
        "INSERT INTO sessions "
        "(topic, final_score, total_iterations, unified_proposal, model_agent_a, "
        "model_agent_b, model_slm, score_threshold, max_iterations, converged, "
        "duration_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            state["topic"],
            state["score"],
            state["iterations"],
            state["unified_proposal"],
            settings.model_agent_a,
            settings.model_agent_b,
            settings.model_slm,
            settings.score_threshold,
            settings.max_iterations,
            converged,
            round(total_duration, 2),
        ),
    )
    session_id = cursor.lastrowid
    assert session_id is not None

    for entry in state["history"]:
        conn.execute(
            "INSERT INTO iterations "
            "(session_id, iteration_number, proposal_a, proposal_b, unified_proposal, "
            "critique, score, feedback, proposal_a_chars, proposal_b_chars, "
            "unified_proposal_chars, critique_chars, feedback_chars) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                entry.get("iteration"),
                entry.get("proposal_a"),
                entry.get("proposal_b"),
                entry.get("unified_proposal"),
                entry.get("critique"),
                entry.get("score"),
                entry.get("feedback"),
                len(entry.get("proposal_a") or ""),
                len(entry.get("proposal_b") or ""),
                len(entry.get("unified_proposal") or ""),
                len(entry.get("critique") or ""),
                len(entry.get("feedback") or ""),
            ),
        )

    for metric in node_metrics:
        conn.execute(
            "INSERT INTO node_metrics "
            "(session_id, iteration_number, node_name, duration_seconds, output_chars, "
            "tokens_in, tokens_out) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                metric.get("iteration"),
                metric.get("node"),
                metric.get("duration_seconds"),
                metric.get("output_chars"),
                metric.get("tokens_in"),
                metric.get("tokens_out"),
            ),
        )

    conn.commit()
    return session_id
