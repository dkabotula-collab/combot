# Per-account MCQ quiz history stored in SQLite. Every function is scoped to a
# user_id, so one account can never read another's quizzes.

import json
import uuid
from datetime import datetime, timezone

from app.auth.db import connect


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_quiz(
    user_id: int,
    topic: str,
    difficulty: str,
    task: str,
    questions: list[dict],
    answers: list[str | None],
) -> dict:
    """Store a finished quiz (questions + the student's chosen answers)."""
    score = sum(1 for q, a in zip(questions, answers) if a and a == q.get("correct"))
    quiz_id = str(uuid.uuid4())
    created_at = _now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO quiz_history "
            "(id, user_id, topic, difficulty, task, score, total, created_at, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                quiz_id, user_id, topic, difficulty, task, score, len(questions),
                created_at, json.dumps({"questions": questions, "answers": answers}),
            ),
        )
    return {"id": quiz_id, "score": score, "total": len(questions), "created_at": created_at}


def list_quizzes(user_id: int, limit: int = 100) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, topic, difficulty, task, score, total, created_at "
            "FROM quiz_history WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_quiz(user_id: int, quiz_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT id, topic, difficulty, task, score, total, created_at, data "
            "FROM quiz_history WHERE id = ? AND user_id = ?",
            (quiz_id, user_id),
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    result.update(json.loads(result.pop("data")))
    return result
