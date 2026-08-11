import sqlite3
from pathlib import Path

import pytest

from src.config import settings
from src.state import AgentState
from src.storage.db import get_connection, save_session


def _sample_state() -> AgentState:
    return {
        "topic": "AI note-taking apps",
        "search_data": "raw search results",
        "proposal_a": "structured proposal",
        "proposal_b": "creative proposal",
        "unified_proposal": "merged proposal",
        "critique": "risks and gaps",
        "score": 9,
        "iterations": 2,
        "feedback": "",
        "history": [
            {
                "iteration": 1,
                "proposal_a": "structured proposal v1",
                "proposal_b": "creative proposal v1",
                "unified_proposal": "merged v1",
                "critique": "critique v1",
                "score": 6,
                "feedback": "sharpen pricing",
            },
            {
                "iteration": 2,
                "proposal_a": "structured proposal",
                "proposal_b": "creative proposal",
                "unified_proposal": "merged proposal",
                "critique": "risks and gaps",
                "score": 9,
                "feedback": "",
            },
        ],
        "node_metrics": [
            {
                "node": "strategist_a",
                "iteration": 1,
                "duration_seconds": 12.5,
                "output_chars": 200,
                "tokens_in": 100,
                "tokens_out": 50,
            },
            {
                "node": "slm_judge",
                "iteration": 2,
                "duration_seconds": 3.2,
                "output_chars": 40,
                "tokens_in": 500,
                "tokens_out": 60,
            },
        ],
    }


def test_get_connection_creates_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "concilio.db"

    conn = get_connection(db_path)

    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {"sessions", "iterations", "node_metrics"}.issubset(tables)
    conn.close()


def test_get_connection_migrates_pre_metrics_schema(tmp_path: Path) -> None:
    """Regression test: a DB created before the metrics feature must not break.

    Reproduces the exact failure from a real run against a pre-existing
    `data/concilio.db`: `CREATE TABLE IF NOT EXISTS` is a no-op on tables that
    already exist, so the old (pre-metrics) `sessions`/`iterations` columns
    were never added, and `save_session` crashed with
    `sqlite3.OperationalError: table sessions has no column named model_agent_a`.
    """
    db_path = tmp_path / "concilio.db"
    old_schema_conn = sqlite3.connect(db_path)
    old_schema_conn.executescript(
        """
        CREATE TABLE sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            final_score INTEGER,
            total_iterations INTEGER,
            unified_proposal TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE iterations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id),
            iteration_number INTEGER NOT NULL,
            proposal_a TEXT,
            proposal_b TEXT,
            unified_proposal TEXT,
            critique TEXT,
            score INTEGER,
            feedback TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    old_schema_conn.commit()
    old_schema_conn.close()

    conn = get_connection(db_path)
    session_id = save_session(conn, _sample_state())

    assert session_id is not None
    model_a = conn.execute(
        "SELECT model_agent_a FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()[0]
    assert model_a == settings.model_agent_a
    conn.close()


def test_save_session_persists_session_and_iterations(tmp_path: Path) -> None:
    db_path = tmp_path / "concilio.db"
    conn = get_connection(db_path)
    state = _sample_state()

    session_id = save_session(conn, state)

    session_row = conn.execute(
        "SELECT topic, final_score, total_iterations, unified_proposal FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    assert session_row == ("AI note-taking apps", 9, 2, "merged proposal")

    iteration_rows = conn.execute(
        "SELECT iteration_number, score FROM iterations WHERE session_id = ? ORDER BY iteration_number",
        (session_id,),
    ).fetchall()
    assert iteration_rows == [(1, 6), (2, 9)]
    conn.close()


def test_save_session_persists_run_config_and_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    db_path = tmp_path / "concilio.db"
    conn = get_connection(db_path)
    state = _sample_state()

    session_id = save_session(conn, state)

    row = conn.execute(
        "SELECT model_agent_a, model_agent_b, model_slm, score_threshold, "
        "max_iterations, converged, duration_seconds FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    assert row == (
        settings.model_agent_a,
        settings.model_agent_b,
        settings.model_slm,
        8,
        settings.max_iterations,
        1,  # score 9 >= threshold 8 -> converged
        15.7,  # sum of the two node_metrics durations (12.5 + 3.2)
    )
    conn.close()


def test_save_session_marks_non_converged_when_below_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 10)
    conn = get_connection(tmp_path / "concilio.db")
    state = _sample_state()

    session_id = save_session(conn, state)

    converged = conn.execute(
        "SELECT converged FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()[0]
    assert converged == 0
    conn.close()


def test_save_session_persists_node_metrics_and_text_lengths(tmp_path: Path) -> None:
    conn = get_connection(tmp_path / "concilio.db")
    state = _sample_state()

    session_id = save_session(conn, state)

    metric_rows = conn.execute(
        "SELECT node_name, iteration_number, duration_seconds, output_chars, "
        "tokens_in, tokens_out FROM node_metrics WHERE session_id = ? "
        "ORDER BY iteration_number",
        (session_id,),
    ).fetchall()
    assert metric_rows == [
        ("strategist_a", 1, 12.5, 200, 100, 50),
        ("slm_judge", 2, 3.2, 40, 500, 60),
    ]

    char_row = conn.execute(
        "SELECT proposal_a_chars, proposal_b_chars, unified_proposal_chars "
        "FROM iterations WHERE session_id = ? AND iteration_number = 1",
        (session_id,),
    ).fetchone()
    assert char_row == (
        len("structured proposal v1"),
        len("creative proposal v1"),
        len("merged v1"),
    )
    conn.close()
