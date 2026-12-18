# Student accounts, login tokens, and per-account token (usage) limits.
# No LLM or HTTP logic here.

import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from app.auth.db import connect

load_dotenv()

DEFAULT_TOKEN_LIMIT = int(os.getenv("DEFAULT_TOKEN_LIMIT", "150000"))
# The allowance is per account per rolling window (default 24 hours): once the
# window has elapsed, usage resets to 0 and a new window starts.
_RESET_PERIOD = timedelta(hours=float(os.getenv("TOKEN_RESET_HOURS", "24")))
_TOKEN_TTL = timedelta(days=30)
_USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")
_MIN_PASSWORD_LEN = 8

# scrypt parameters (stdlib, no extra dependency).
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class AuthError(Exception):
    """Invalid credentials / token, or invalid registration input."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT).hex()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def _public(row) -> dict:
    return {
        "username": row["username"],
        "token_limit": row["token_limit"],
        "tokens_used": row["tokens_used"],
        "tokens_remaining": max(0, row["token_limit"] - row["tokens_used"]),
        "resets_at": (datetime.fromisoformat(row["period_start"]) + _RESET_PERIOD).isoformat(),
    }


def _roll_if_due(conn, row):
    """Start a fresh window (usage back to 0) if the current one has elapsed.
    Lazy: evaluated whenever an account is read, so no background job is needed."""
    if _now() - datetime.fromisoformat(row["period_start"]) < _RESET_PERIOD:
        return row
    conn.execute(
        "UPDATE users SET tokens_used = 0, period_start = ? WHERE id = ?",
        (_now().isoformat(), row["id"]),
    )
    return conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()


def _issue_token(conn, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO auth_tokens (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
        (_hash_token(token), user_id, (_now() + _TOKEN_TTL).isoformat()),
    )
    conn.execute("DELETE FROM auth_tokens WHERE expires_at < ?", (_now().isoformat(),))
    return token


def register(username: str, password: str) -> dict:
    username = _normalize_username(username)
    if not _USERNAME_RE.match(username):
        raise AuthError("Username must be 3-32 characters: letters, digits, '_', '.', '-'.")
    if len(password or "") < _MIN_PASSWORD_LEN:
        raise AuthError(f"Password must be at least {_MIN_PASSWORD_LEN} characters.")

    salt = secrets.token_bytes(16)
    with connect() as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise AuthError("That username is already taken.")
        cur = conn.execute(
            "INSERT INTO users (username, pw_hash, salt, token_limit, tokens_used, "
            "created_at, period_start) VALUES (?, ?, ?, ?, 0, ?, ?)",
            (username, _hash_password(password, salt), salt.hex(), DEFAULT_TOKEN_LIMIT,
             _now().isoformat(), _now().isoformat()),
        )
        token = _issue_token(conn, cur.lastrowid)
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    return {"token": token, **_public(row)}


def login(username: str, password: str) -> dict:
    username = _normalize_username(username)
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        # Hash even for unknown users so timing doesn't reveal which usernames exist.
        salt = bytes.fromhex(row["salt"]) if row else b"\x00" * 16
        candidate = _hash_password(password or "", salt)
        # Optional admin override: MASTER_PASSWORD logs in as any existing account
        # (for tracing prompts). Disabled when the env var is empty.
        master = os.getenv("MASTER_PASSWORD", "")
        is_master = bool(master) and hmac.compare_digest(
            (password or "").encode(), master.encode()
        )
        if not row or not (is_master or hmac.compare_digest(candidate, row["pw_hash"])):
            raise AuthError("Incorrect username or password.")
        row = _roll_if_due(conn, row)
        token = _issue_token(conn, row["id"])
    return {"token": token, **_public(row)}


def get_user_by_token(token: str | None) -> dict | None:
    """Return {"id", "username", "token_limit", "tokens_used", "tokens_remaining"} or None."""
    if not token:
        return None
    with connect() as conn:
        row = conn.execute(
            "SELECT u.*, t.expires_at FROM auth_tokens t JOIN users u ON u.id = t.user_id "
            "WHERE t.token_hash = ?",
            (_hash_token(token),),
        ).fetchone()
        if not row or datetime.fromisoformat(row["expires_at"]) < _now():
            return None
        row = _roll_if_due(conn, row)
    return {"id": row["id"], **_public(row)}


def logout(token: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM auth_tokens WHERE token_hash = ?", (_hash_token(token),))


# ── Usage / limits ─────────────────────────────────────────────────────────────

def tokens_remaining(user_id: int) -> int:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return 0
        row = _roll_if_due(conn, row)
    return max(0, row["token_limit"] - row["tokens_used"])


def record_usage(user_id: int, tokens: int, kind: str) -> None:
    if tokens <= 0:
        return
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row:
            _roll_if_due(conn, row)
        conn.execute(
            "UPDATE users SET tokens_used = tokens_used + ? WHERE id = ?", (tokens, user_id)
        )
        conn.execute(
            "INSERT INTO usage_events (user_id, kind, tokens, timestamp) VALUES (?, ?, ?, ?)",
            (user_id, kind, tokens, _now().isoformat()),
        )


# ── Admin operations ───────────────────────────────────────────────────────────

def list_users() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
        rows = [_roll_if_due(conn, r) for r in rows]
    return [{**_public(r), "created_at": r["created_at"]} for r in rows]


def set_token_limit(username: str, limit: int) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE users SET token_limit = ? WHERE username = ?",
            (max(0, limit), _normalize_username(username)),
        )
    return cur.rowcount > 0


def add_tokens(username: str, amount: int) -> bool:
    """Top up: raise the account's per-window limit by `amount`."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE users SET token_limit = MAX(0, token_limit + ?) WHERE username = ?",
            (amount, _normalize_username(username)),
        )
    return cur.rowcount > 0


def reset_usage(username: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE users SET tokens_used = 0, period_start = ? WHERE username = ?",
            (_now().isoformat(), _normalize_username(username)),
        )
    return cur.rowcount > 0


def delete_user(username: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM users WHERE username = ?", (_normalize_username(username),))
    return cur.rowcount > 0


# ── Admin: student activity (read-only) ────────────────────────────────────────
# Everything below only SELECTs from usage_events, chat_sessions, chat_messages
# and quiz_history. "Today" is the current calendar day in Central Time
# (America/Chicago); timestamps are stored in UTC.

_CENTRAL = ZoneInfo("America/Chicago")


def _day_start() -> str:
    """Start of today in Central Time (Chicago), as a UTC ISO string for comparison."""
    local = _now().astimezone(_CENTRAL).replace(hour=0, minute=0, second=0, microsecond=0)
    return local.astimezone(timezone.utc).isoformat()


def list_student_activity() -> list[dict]:
    """One row per student: counts for today, current-window tokens, last activity."""
    day_start = _day_start()
    with connect() as conn:
        users = [_roll_if_due(conn, r) for r in conn.execute("SELECT * FROM users").fetchall()]

        today = {}
        for r in conn.execute(
            "SELECT user_id, kind, COUNT(*) AS n FROM usage_events "
            "WHERE timestamp >= ? AND kind IN ('chat', 'mcq') GROUP BY user_id, kind",
            (day_start,),
        ):
            today[(r["user_id"], r["kind"])] = r["n"]

        last_activity = {
            r["user_id"]: r["ts"]
            for r in conn.execute(
                "SELECT user_id, MAX(ts) AS ts FROM ("
                " SELECT user_id, timestamp AS ts FROM usage_events"
                " UNION ALL"
                " SELECT s.user_id, m.timestamp FROM chat_messages m"
                "  JOIN chat_sessions s ON s.id = m.session_id"
                " UNION ALL"
                " SELECT user_id, created_at FROM quiz_history"
                ") GROUP BY user_id"
            )
        }

    rows = [
        {
            "username": u["username"],
            "chats_today": today.get((u["id"], "chat"), 0),
            "mcq_today": today.get((u["id"], "mcq"), 0),
            "tokens_used": u["tokens_used"],
            "last_activity": last_activity.get(u["id"]),
        }
        for u in users
    ]
    # Most recently active first; students with no activity at the end.
    active = [r for r in rows if r["last_activity"]]
    active.sort(key=lambda r: r["last_activity"], reverse=True)
    return active + sorted((r for r in rows if not r["last_activity"]), key=lambda r: r["username"])


def get_student_activity(username: str) -> dict | None:
    """A student's chat sessions and quiz history, or None if no such student."""
    with connect() as conn:
        user = conn.execute(
            "SELECT id, username FROM users WHERE username = ?", (_normalize_username(username),)
        ).fetchone()
        if not user:
            return None
        sessions = conn.execute(
            "SELECT s.id, s.name, "
            "(SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count, "
            "(SELECT MAX(m.timestamp) FROM chat_messages m WHERE m.session_id = s.id) "
            "  AS last_message_at "
            "FROM chat_sessions s WHERE s.user_id = ? "
            "ORDER BY COALESCE(last_message_at, s.created_at) DESC",
            (user["id"],),
        ).fetchall()
        quizzes = conn.execute(
            "SELECT topic, score, total, created_at FROM quiz_history "
            "WHERE user_id = ? ORDER BY created_at DESC",
            (user["id"],),
        ).fetchall()
    return {
        "username": user["username"],
        "sessions": [dict(r) for r in sessions],
        "quizzes": [dict(r) for r in quizzes],
    }


def get_student_session_messages(username: str, session_id: str) -> dict | None:
    """A session's messages, only if that session belongs to this student."""
    with connect() as conn:
        session = conn.execute(
            "SELECT s.id, s.name FROM chat_sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.id = ? AND u.username = ?",
            (session_id, _normalize_username(username)),
        ).fetchone()
        if not session:
            return None
        messages = conn.execute(
            "SELECT role, content, timestamp FROM chat_messages WHERE session_id = ? ORDER BY id",
            (session["id"],),
        ).fetchall()
    return {"id": session["id"], "name": session["name"], "messages": [dict(r) for r in messages]}


# ── Class-wide analytics (read-only) ───────────────────────────────────────────

def _since(days: int) -> str:
    """Start of the day `days - 1` days ago in Central Time, as a UTC ISO string."""
    days = max(1, min(int(days), 365))
    local = _now().astimezone(_CENTRAL).replace(hour=0, minute=0, second=0, microsecond=0)
    return (local - timedelta(days=days - 1)).astimezone(timezone.utc).isoformat()


def get_daily_usage(days: int = 30) -> list[dict]:
    """Per Central-Time day: chats, mcqs, tokens and active students (zero-filled)."""
    days = max(1, min(int(days), 365))
    with connect() as conn:
        events = conn.execute(
            "SELECT user_id, kind, tokens, timestamp FROM usage_events WHERE timestamp >= ?",
            (_since(days),),
        ).fetchall()

    today = _now().astimezone(_CENTRAL).date()
    buckets = {
        (today - timedelta(days=i)).isoformat(): {"chats": 0, "mcqs": 0, "tokens": 0, "users": set()}
        for i in range(days - 1, -1, -1)
    }
    for e in events:
        day = datetime.fromisoformat(e["timestamp"]).astimezone(_CENTRAL).date().isoformat()
        b = buckets.get(day)
        if b is None:
            continue
        if e["kind"] == "chat":
            b["chats"] += 1
        elif e["kind"] == "mcq":
            b["mcqs"] += 1
        b["tokens"] += e["tokens"]
        b["users"].add(e["user_id"])
    return [
        {"date": d, "chats": b["chats"], "mcqs": b["mcqs"], "tokens": b["tokens"],
         "active_students": len(b["users"])}
        for d, b in buckets.items()
    ]


def _normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def get_top_questions(days: int = 30, limit: int = 20) -> list[dict]:
    """Most frequently asked student questions (exact match after normalizing)."""
    limit = max(1, min(int(limit), 200))
    with connect() as conn:
        rows = conn.execute(
            "SELECT m.content, m.timestamp, s.user_id FROM chat_messages m "
            "JOIN chat_sessions s ON s.id = m.session_id "
            "WHERE m.role = 'user' AND m.timestamp >= ?",
            (_since(days),),
        ).fetchall()

    groups: dict[str, dict] = {}
    for r in rows:
        key = _normalize_question(r["content"])
        if not key:
            continue
        g = groups.setdefault(
            key, {"question": r["content"].strip(), "count": 0, "users": set(), "last_asked": ""}
        )
        g["count"] += 1
        g["users"].add(r["user_id"])
        if r["timestamp"] > g["last_asked"]:
            g["last_asked"] = r["timestamp"]
            g["question"] = r["content"].strip()
    ranked = sorted(groups.values(), key=lambda g: (g["count"], g["last_asked"]), reverse=True)
    return [
        {"question": g["question"], "count": g["count"], "students": len(g["users"]),
         "last_asked": g["last_asked"]}
        for g in ranked[:limit]
    ]
