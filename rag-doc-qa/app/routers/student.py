"""Student-facing API: accounts, per-account chat history, token-limited chat/MCQ,
plus admin endpoints for managing accounts and token allowances.

Student identity comes from `Authorization: Bearer <token>` (issued by
/auth/register or /auth/login). The backend is only reachable from the Gradio
processes on 127.0.0.1, so the /admin/* routes are protected the same way as
/upload and /collection: by the admin UI's own password.
"""

import asyncio
import json
import logging
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.auth import quiz_history, user_sessions, user_store
from app.auth.user_store import AuthError
from app.retrieval.mcq_chain import generate_mcqs
from app.retrieval.rag_chain import ask_stream, update_memory
from app.vectorstore.chroma_store import list_collections

router = APIRouter()

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="student-worker")

# Used only if the LLM backend reports no usage metadata (some OpenAI-compatible
# servers don't stream usage): ~4 characters per token plus a fixed allowance
# for the retrieved context and system prompt that never appear in the answer.
_FALLBACK_CONTEXT_TOKENS = 1500

# A single chat answer typically costs several thousand tokens (retrieved
# context + moderation + model reasoning), so don't start one with less left.
_MIN_TOKENS_TO_START = int(os.getenv("MIN_TOKENS_TO_START", "3000"))

# Throttle repeated failed logins per username.
_MAX_FAILED_LOGINS = 8
_LOGIN_WINDOW_SECONDS = 15 * 60
_failed_logins: dict[str, list[float]] = defaultdict(list)


# ── Schemas ────────────────────────────────────────────────────────────────────

class Credentials(BaseModel):
    username: str
    password: str


class UserChatRequest(BaseModel):
    question: str
    search_web: bool = False
    session_id: str | None = None


class UserMCQRequest(BaseModel):
    topic: str
    n: int = 5
    difficulty: str = "medium"
    task: str = "diagnosis"


class QuizSaveRequest(BaseModel):
    topic: str
    difficulty: str = "medium"
    task: str = ""
    questions: list[dict]
    answers: list[str | None]


class NameRequest(BaseModel):
    name: str | None = None


class AmountRequest(BaseModel):
    amount: int


# ── Helpers ────────────────────────────────────────────────────────────────────

def current_user(authorization: str | None = Header(default=None)) -> dict:
    token = authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None
    user = user_store.get_user_by_token(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in again.")
    return user


def _require_quota(user: dict) -> None:
    # Usage is only known after a request finishes, so the limit is soft: a
    # request is allowed to start whenever at least _MIN_TOKENS_TO_START remain,
    # and the one in flight may push the account slightly past its limit.
    remaining = user_store.tokens_remaining(user["id"])
    if remaining < _MIN_TOKENS_TO_START:
        resets_in = datetime.fromisoformat(user["resets_at"]) - datetime.now(timezone.utc)
        hours, minutes = divmod(max(0, int(resets_in.total_seconds())) // 60, 60)
        raise HTTPException(
            status_code=403,
            detail=(
                f"Token limit reached ({user['token_limit']:,} tokens per 24 hours). "
                f"Your allowance resets in {hours}h {minutes}m."
            ),
        )


def _total_tokens(cb_usage: dict) -> int:
    return sum(int(u.get("total_tokens", 0) or 0) for u in cb_usage.values())


def _throttle_check(username: str) -> None:
    now = time.time()
    recent = [t for t in _failed_logins[username] if now - t < _LOGIN_WINDOW_SECONDS]
    _failed_logins[username] = recent
    if len(recent) >= _MAX_FAILED_LOGINS:
        raise HTTPException(status_code=429, detail="Too many failed attempts. Try again in 15 minutes.")


# ── Auth ───────────────────────────────────────────────────────────────────────

@router.post("/auth/register")
def register(body: Credentials):
    try:
        return user_store.register(body.username, body.password)
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/auth/login")
def login(body: Credentials):
    username = body.username.strip().lower()
    _throttle_check(username)
    try:
        return user_store.login(body.username, body.password)
    except AuthError as exc:
        _failed_logins[username].append(time.time())
        raise HTTPException(status_code=401, detail=str(exc))


@router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return {k: v for k, v in user.items() if k != "id"}


@router.post("/auth/logout")
def logout(authorization: str | None = Header(default=None)):
    if authorization and authorization.lower().startswith("bearer "):
        user_store.logout(authorization[7:])
    return {"status": "ok"}


# ── Per-account chat sessions ──────────────────────────────────────────────────

@router.get("/user/sessions")
def list_my_sessions(user: dict = Depends(current_user)):
    return {"sessions": user_sessions.list_sessions(user["id"])}


@router.post("/user/sessions")
def create_my_session(body: NameRequest, user: dict = Depends(current_user)):
    return user_sessions.create_session(user["id"], body.name)


@router.get("/user/sessions/{session_id}")
def get_my_session(session_id: str, user: dict = Depends(current_user)):
    session = user_sessions.get_session(user["id"], session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@router.patch("/user/sessions/{session_id}")
def rename_my_session(session_id: str, body: NameRequest, user: dict = Depends(current_user)):
    if not body.name or not user_sessions.rename_session(user["id"], session_id, body.name):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "renamed"}


@router.delete("/user/sessions/{session_id}")
def delete_my_session(session_id: str, user: dict = Depends(current_user)):
    if not user_sessions.delete_session(user["id"], session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "deleted"}


# ── Token-limited chat + MCQ ───────────────────────────────────────────────────

def _lectures_markdown(titles: list[str]) -> str:
    """A short 'Relevant lectures' list of lecture titles (no file names or page numbers)."""
    titles = [t.strip() for t in titles if t and t.strip()]
    if not titles:
        return ""
    return "\n\n**Relevant lectures:**\n" + "\n".join(f"- {t}" for t in titles)


@router.post("/user/chat")
async def user_chat(body: UserChatRequest, user: dict = Depends(current_user)):
    _require_quota(user)

    collection_names = list_collections()
    if not collection_names:
        raise HTTPException(status_code=400, detail="No course materials have been uploaded yet.")
    if body.session_id and user_sessions.get_session(user["id"], body.session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    loop = asyncio.get_event_loop()
    q: asyncio.Queue = asyncio.Queue()
    # Short per-session memory; only sent to the model if the question needs it.
    session_memory = (
        user_sessions.get_memory(user["id"], body.session_id) if body.session_id else ""
    )

    def _worker():
        answer = ""
        remember = False
        try:
            with get_usage_metadata_callback() as cb:
                for event in ask_stream(
                    body.question, collection_names, search_web=body.search_web,
                    memory=session_memory,
                ):
                    if event.get("type") == "done":
                        remember = not (event.get("moderated") or event.get("moderation_fallback"))
                    if event.get("type") == "token":
                        answer += event.get("content", "")
                    elif event.get("type") == "clear":
                        answer = ""
                    asyncio.run_coroutine_threadsafe(q.put(event), loop)
            used = _total_tokens(cb.usage_metadata) or (
                (len(body.question) + len(answer)) // 4 + _FALLBACK_CONTEXT_TOKENS
            )
            user_store.record_usage(user["id"], used, "chat")
        except Exception as exc:
            logging.exception("user chat failed")
            asyncio.run_coroutine_threadsafe(q.put({"type": "error", "content": str(exc)}), loop)
        finally:
            asyncio.run_coroutine_threadsafe(q.put(None), loop)

        # After the stream has ended, so the student never waits on it.
        if body.session_id and remember and answer.strip():
            try:
                with get_usage_metadata_callback() as mem_cb:
                    new_memory = update_memory(session_memory, body.question, answer)
                user_sessions.set_memory(user["id"], body.session_id, new_memory)
                user_store.record_usage(user["id"], _total_tokens(mem_cb.usage_metadata), "memory")
            except Exception:
                logging.exception("chat memory update failed")

    _executor.submit(_worker)

    async def event_generator():
        full_answer = ""
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if item.get("type") == "token":
                    full_answer += item.get("content", "")
                elif item.get("type") == "clear":
                    full_answer = ""
                # Students don't get retrieved document chunks, but do get web links.
                if item.get("type") == "done":
                    web_only = item.get("web_sources") or []
                    # Document sources only count when the answer came from the
                    # course material (not the web fallback or a general answer).
                    lectures_md = "" if web_only else _lectures_markdown(item.get("lectures") or [])
                    item = {"type": "done", "web_sources": web_only, "lectures_md": lectures_md}
                    if lectures_md:
                        full_answer += lectures_md
                    links = [
                        f"- [{s.get('title') or s['href']}]({s['href']})"
                        for s in item["web_sources"]
                        if s.get("href")
                    ]
                    if links:
                        # Saved with the answer so links survive a page reload.
                        full_answer += "\n\n**Web sources:**\n" + "\n".join(links)
                yield {"data": json.dumps(item)}
        finally:
            if body.session_id and full_answer:
                user_sessions.append_message(user["id"], body.session_id, "user", body.question)
                user_sessions.append_message(user["id"], body.session_id, "assistant", full_answer)

    return EventSourceResponse(event_generator())


@router.post("/user/mcq/generate")
async def user_mcq(body: UserMCQRequest, user: dict = Depends(current_user)):
    _require_quota(user)
    if not body.topic.strip():
        raise HTTPException(status_code=400, detail="Please enter a topic.")
    if not list_collections():
        raise HTTPException(status_code=400, detail="No course materials have been uploaded yet.")

    n = max(1, min(body.n, 10))

    def _run():
        with get_usage_metadata_callback() as cb:
            result = generate_mcqs(body.topic.strip(), n, body.difficulty, body.task)
        used = _total_tokens(cb.usage_metadata) or (
            len(json.dumps(result["questions"])) // 4 + _FALLBACK_CONTEXT_TOKENS * 3
        )
        user_store.record_usage(user["id"], used, "mcq")
        # Students don't get retrieved-chunk details.
        return {"questions": result["questions"]}

    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(_executor, _run)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/user/quizzes")
def user_save_quiz(body: QuizSaveRequest, user: dict = Depends(current_user)):
    if not body.questions:
        raise HTTPException(status_code=400, detail="No questions to save.")
    answers = (body.answers + [None] * len(body.questions))[: len(body.questions)]
    return quiz_history.save_quiz(
        user["id"], body.topic, body.difficulty, body.task, body.questions, answers
    )


@router.get("/user/quizzes")
def user_list_quizzes(user: dict = Depends(current_user)):
    return {"quizzes": quiz_history.list_quizzes(user["id"])}


@router.get("/user/quizzes/{quiz_id}")
def user_get_quiz(quiz_id: str, user: dict = Depends(current_user)):
    quiz = quiz_history.get_quiz(user["id"], quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found.")
    return quiz


# ── Admin: manage accounts + allowances ────────────────────────────────────────

@router.get("/admin/users")
def admin_list_users():
    return {"users": user_store.list_users()}


@router.get("/admin/activity")
def admin_activity():
    return {"students": user_store.list_student_activity()}


@router.get("/admin/analytics/usage")
def admin_analytics_usage(days: int = 30):
    return {"days": user_store.get_daily_usage(days)}


@router.get("/admin/analytics/top-questions")
def admin_analytics_top_questions(days: int = 30, limit: int = 20):
    return {"questions": user_store.get_top_questions(days, limit)}


@router.get("/admin/users/{username}/activity")
def admin_user_activity(username: str):
    activity = user_store.get_student_activity(username)
    if activity is None:
        raise HTTPException(status_code=404, detail="User not found.")
    return activity


@router.get("/admin/users/{username}/sessions/{session_id}")
def admin_user_session(username: str, session_id: str):
    session = user_store.get_student_session_messages(username, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found for this user.")
    return session


@router.post("/admin/users/{username}/add-tokens")
def admin_add_tokens(username: str, body: AmountRequest):
    if not user_store.add_tokens(username, body.amount):
        raise HTTPException(status_code=404, detail="User not found.")
    return {"status": "ok"}


@router.post("/admin/users/{username}/set-limit")
def admin_set_limit(username: str, body: AmountRequest):
    if not user_store.set_token_limit(username, body.amount):
        raise HTTPException(status_code=404, detail="User not found.")
    return {"status": "ok"}


@router.post("/admin/users/{username}/reset-usage")
def admin_reset_usage(username: str):
    if not user_store.reset_usage(username):
        raise HTTPException(status_code=404, detail="User not found.")
    return {"status": "ok"}


@router.delete("/admin/users/{username}")
def admin_delete_user(username: str):
    if not user_store.delete_user(username):
        raise HTTPException(status_code=404, detail="User not found.")
    return {"status": "deleted"}
