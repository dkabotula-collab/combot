# SQLite connection + schema for student accounts, chat history, and usage.
# No business logic here.

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_DB_PATH = Path(os.getenv("APP_DB_PATH", "./data/app.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    username    TEXT NOT NULL UNIQUE,
    pw_hash     TEXT NOT NULL,
    salt        TEXT NOT NULL,
    token_limit INTEGER NOT NULL,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    period_start TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id         TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_user ON chat_sessions(user_id);

CREATE TABLE IF NOT EXISTS chat_messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    timestamp  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);

CREATE TABLE IF NOT EXISTS quiz_history (
    id         TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    topic      TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    task       TEXT NOT NULL,
    score      INTEGER NOT NULL,
    total      INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    data       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quiz_history_user ON quiz_history(user_id);

CREATE TABLE IF NOT EXISTS usage_events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind      TEXT NOT NULL,
    tokens    INTEGER NOT NULL,
    timestamp TEXT NOT NULL
);
"""


@contextmanager
def connect():
    """Short-lived connection per operation (safe across worker threads).

    journal_mode stays at the default (rollback journal, not WAL) so the single
    .db file stays self-contained.
    """
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(_SCHEMA)
        _migrate(conn)
        _migrate_session_memory(conn)


def _migrate(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
    if "period_start" in columns:
        return

    # One-time: usage used to be a lifetime total (default 20,000). It's now a
    # per-24-hour allowance, so start every existing account's window now and
    # move accounts still on the old default up to the new one.
    now = datetime.now(timezone.utc).isoformat()
    new_default = int(os.getenv("DEFAULT_TOKEN_LIMIT", "150000"))
    conn.execute("ALTER TABLE users ADD COLUMN period_start TEXT NOT NULL DEFAULT ''")
    conn.execute(
        "UPDATE users SET period_start = ?, tokens_used = 0, "
        "token_limit = CASE WHEN token_limit = 20000 THEN ? ELSE token_limit END",
        (now, new_default),
    )


def _migrate_session_memory(conn: sqlite3.Connection) -> None:
    """Add the short per-session chat memory column to older databases."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(chat_sessions)")}
    if "memory" not in columns:
        conn.execute("ALTER TABLE chat_sessions ADD COLUMN memory TEXT NOT NULL DEFAULT ''")


init_db()
