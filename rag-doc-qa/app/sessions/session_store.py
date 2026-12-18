# Session persistence — stores chat history as JSON files, no LLM logic here

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_SESSIONS_DIR = Path(os.getenv("SESSIONS_DIR", "./data/sessions"))


def _session_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.json"


def _load(session_id: str) -> dict | None:
    path = _session_path(session_id)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _save(session: dict) -> None:
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_session_path(session["id"]), "w") as f:
        json.dump(session, f, indent=2)


def list_sessions() -> list[dict]:
    """Return all sessions sorted newest-first."""
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for p in _SESSIONS_DIR.glob("*.json"):
        with open(p) as f:
            s = json.load(f)
        sessions.append({
            "id": s["id"],
            "name": s["name"],
            "created_at": s["created_at"],
            "message_count": len(s.get("messages", [])),
        })
    return sorted(sessions, key=lambda s: s["created_at"], reverse=True)


def create_session(name: str | None = None) -> dict:
    session_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    if not name:
        name = datetime.now().strftime("Chat %b %d, %I:%M %p")
    session = {"id": session_id, "name": name, "created_at": now, "messages": []}
    _save(session)
    return {"id": session_id, "name": name, "created_at": now}


def get_session(session_id: str) -> dict | None:
    return _load(session_id)


def append_message(session_id: str, role: str, content: str) -> None:
    session = _load(session_id)
    if session is None:
        return
    session.setdefault("messages", []).append({
        "role": role,
        "content": content,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    _save(session)


def rename_session(session_id: str, name: str) -> bool:
    session = _load(session_id)
    if session is None:
        return False
    session["name"] = name
    _save(session)
    return True


def delete_session(session_id: str) -> bool:
    path = _session_path(session_id)
    if not path.exists():
        return False
    path.unlink()
    return True
