# Per-account chat history stored in SQLite. Every function is scoped to a
# user_id, so one account can never read or modify another's chats.

import uuid
from datetime import datetime, timezone

from app.auth.db import connect


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_sessions(user_id: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT s.id, s.name, s.created_at, "
            "(SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count "
            "FROM chat_sessions s WHERE s.user_id = ? ORDER BY s.created_at DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def create_session(user_id: int, name: str | None = None) -> dict:
    session_id = str(uuid.uuid4())
    now = _now()
    if not name:
        name = datetime.now().strftime("Chat %b %d, %I:%M %p")
    with connect() as conn:
        conn.execute(
            "INSERT INTO chat_sessions (id, user_id, name, created_at) VALUES (?, ?, ?, ?)",
            (session_id, user_id, name, now),
        )
    return {"id": session_id, "name": name, "created_at": now}


def get_session(user_id: int, session_id: str) -> dict | None:
    with connect() as conn:
        s = conn.execute(
            "SELECT id, name, created_at FROM chat_sessions WHERE id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
        if not s:
            return None
        msgs = conn.execute(
            "SELECT role, content, timestamp FROM chat_messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return {**dict(s), "messages": [dict(m) for m in msgs]}


def append_message(user_id: int, session_id: str, role: str, content: str) -> bool:
    with connect() as conn:
        owned = conn.execute(
            "SELECT 1 FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
        ).fetchone()
        if not owned:
            return False
        conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, _now()),
        )
    return True


def rename_session(user_id: int, session_id: str, name: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE chat_sessions SET name = ? WHERE id = ? AND user_id = ?",
            (name, session_id, user_id),
        )
    return cur.rowcount > 0


def delete_session(user_id: int, session_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "DELETE FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
        )
    return cur.rowcount > 0


def get_memory(user_id: int, session_id: str) -> str:
    """The session's stored short chat memory ('' if none or not this user's session)."""
    with connect() as conn:
        row = conn.execute(
            "SELECT memory FROM chat_sessions WHERE id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
    return (row["memory"] if row else "") or ""


def set_memory(user_id: int, session_id: str, memory: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE chat_sessions SET memory = ? WHERE id = ? AND user_id = ?",
            (memory, session_id, user_id),
        )
    return cur.rowcount > 0
