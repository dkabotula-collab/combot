import json
import os
import re
import time
from collections.abc import Generator
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import gradio as gr

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")

# Unlimited read timeout for SSE streams; short connect timeout.
_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=None, pool=None)

# Gemini's streaming API can return the answer as just a handful of large
# chunks (a whole paragraph at once) rather than one small piece per token,
# which makes the chat look like it renders all at once even though it's
# technically SSE. Re-reveal each chunk word-by-word on the client with a
# small delay so the UI always feels like a smooth stream regardless of how
# chunky the upstream SSE events are.
_TYPEWRITER_DELAY_SECONDS = 0.02
# Leading whitespace is part of the token: Gemini chunks often start with a
# space, and dropping it glues words together at chunk boundaries.
_WORD_SPLIT_RE = re.compile(r"\s*\S+\s*|\s+")


# ── API helpers ────────────────────────────────────────────────────────────────

def get_collections() -> list[str]:
    try:
        resp = httpx.get(f"{BASE_URL}/collections", timeout=10)
        resp.raise_for_status()
        return resp.json().get("collections", [])
    except Exception:
        return []


def fetch_sessions() -> list[tuple[str, str]]:
    """Return list of (display_label, session_id) tuples, newest first."""
    try:
        resp = httpx.get(f"{BASE_URL}/sessions", timeout=10)
        resp.raise_for_status()
        sessions = resp.json().get("sessions", [])
        return [(f"{s['name']}  ({s['message_count']} msg)", s["id"]) for s in sessions]
    except Exception:
        return []


def api_create_session() -> dict:
    resp = httpx.post(f"{BASE_URL}/sessions", json={}, timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_get_session(session_id: str) -> list[dict]:
    resp = httpx.get(f"{BASE_URL}/sessions/{session_id}", timeout=10)
    resp.raise_for_status()
    return resp.json().get("messages", [])


def api_rename_session(session_id: str, name: str) -> None:
    httpx.patch(f"{BASE_URL}/sessions/{session_id}", json={"name": name}, timeout=10)


def api_delete_session(session_id: str) -> None:
    httpx.delete(f"{BASE_URL}/sessions/{session_id}", timeout=10)


def api_delete_collection(collection_name: str) -> None:
    resp = httpx.delete(f"{BASE_URL}/collection/{collection_name}", timeout=30)
    resp.raise_for_status()


# ── Event handlers ─────────────────────────────────────────────────────────────

def upload_file(file):
    if file is None:
        return "No file selected.", gr.update(choices=get_collections())
    try:
        with open(file.name, "rb") as f:
            resp = httpx.post(
                f"{BASE_URL}/upload",
                files={"file": (file.name.split("/")[-1], f)},
                # Big PDFs go through slow per-page vision extraction; allow up to
                # 50 min (Cloud Run's request limit is 60) instead of 10.
                timeout=httpx.Timeout(connect=10.0, read=3000.0, write=600.0, pool=None),
            )
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") == "already_ingested":
            status = f"Already ingested: {data['collection_name']}"
        else:
            status = (
                f"Ingested '{data['collection_name']}' — "
                f"{data['chunk_count']} chunks ({data['file_type'].upper()})"
            )
    except httpx.HTTPStatusError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = e.response.text or str(e)
        status = f"Error {e.response.status_code}: {detail}"
    except Exception as e:
        status = f"Upload failed: {str(e)}"
    return status, gr.update(choices=get_collections())


def delete_document(collection_name):
    """Delete a document's Chroma collection (embeddings) entirely."""
    if not collection_name:
        return "⚠️ Select a document to delete first.", gr.update()
    try:
        api_delete_collection(collection_name)
        status = f"Deleted '{collection_name}' and its embeddings."
    except httpx.HTTPStatusError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = e.response.text or str(e)
        status = f"Error {e.response.status_code}: {detail}"
    except Exception as e:
        status = f"Delete failed: {str(e)}"
    return status, gr.update(choices=get_collections(), value=None)


def _users_table() -> list[list]:
    try:
        resp = httpx.get(f"{BASE_URL}/admin/users", timeout=10)
        resp.raise_for_status()
        return [
            [u["username"], u["tokens_used"], u["token_limit"], u["tokens_remaining"], u["created_at"][:10]]
            for u in resp.json().get("users", [])
        ]
    except Exception:
        return []


def _user_choices() -> list[str]:
    return [row[0] for row in _users_table()]


def refresh_accounts():
    return _users_table(), gr.update(choices=_user_choices())


def account_action(action, username, amount):
    """action: add-tokens | set-limit | reset-usage | delete"""
    if not username:
        return "⚠️ Select an account first.", gr.update(), gr.update()
    try:
        if action == "delete":
            resp = httpx.delete(f"{BASE_URL}/admin/users/{username}", timeout=10)
        else:
            body = {"amount": int(amount or 0)} if action != "reset-usage" else None
            resp = httpx.post(f"{BASE_URL}/admin/users/{username}/{action}", json=body, timeout=10)
        resp.raise_for_status()
        status = f"Done: {action} for '{username}'."
    except httpx.HTTPStatusError as e:
        try:
            status = f"Error: {e.response.json().get('detail', str(e))}"
        except Exception:
            status = f"Error: {e}"
    except Exception as e:
        status = f"Failed: {e}"
    choices = _user_choices()
    keep = username if username in choices else None
    return status, _users_table(), gr.update(choices=choices, value=keep)


# ── Student activity (read-only) ───────────────────────────────────────────────

_CENTRAL = ZoneInfo("America/Chicago")


def _fmt_ts(iso: str | None) -> str:
    """ISO UTC timestamp -> 'YYYY-MM-DD hh:mm AM/PM CST|CDT' in Central Time (blank if missing)."""
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_CENTRAL).strftime("%Y-%m-%d %I:%M %p %Z")
    except ValueError:
        return iso


# ── Analytics (read-only, class-wide) ──────────────────────────────────────────

def refresh_analytics(days):
    """Daily usage chart data + most frequently asked questions."""
    days = int(days)
    try:
        resp = httpx.get(f"{BASE_URL}/admin/analytics/usage", params={"days": days}, timeout=30)
        resp.raise_for_status()
        daily = resp.json().get("days", [])
    except Exception:
        daily = []
    try:
        resp = httpx.get(
            f"{BASE_URL}/admin/analytics/top-questions",
            params={"days": days, "limit": 25}, timeout=30,
        )
        resp.raise_for_status()
        questions = resp.json().get("questions", [])
    except Exception:
        questions = []
    tokens = pd.DataFrame(
        {"Date": [d["date"] for d in daily], "Tokens": [d["tokens"] for d in daily]}
    )
    interactions = pd.DataFrame(
        [
            {"Date": d["date"], "Type": "Chats", "Count": d["chats"]} for d in daily
        ] + [
            {"Date": d["date"], "Type": "MCQs", "Count": d["mcqs"]} for d in daily
        ],
        columns=["Date", "Type", "Count"],
    )
    daily_rows = [
        [d["date"], d["chats"], d["mcqs"], d["tokens"], d["active_students"]] for d in daily
    ]
    q_rows = [
        [q["question"], q["count"], q["students"], _fmt_ts(q["last_asked"])] for q in questions
    ]
    return tokens, interactions, daily_rows, q_rows


def refresh_activity():
    """Fill the activity table and the student dropdown."""
    try:
        resp = httpx.get(f"{BASE_URL}/admin/activity", timeout=15)
        resp.raise_for_status()
        students = resp.json().get("students", [])
    except Exception:
        students = []
    table = [
        [
            s["username"], s["chats_today"], s["mcq_today"], s["tokens_used"],
            _fmt_ts(s["last_activity"]) or "—",
        ]
        for s in students
    ]
    return table, gr.update(choices=[s["username"] for s in students])


def load_student_activity(username):
    """Sessions + quiz history for one student; clears the transcript."""
    empty = (gr.update(choices=[], value=None), [], [])
    if not username:
        return empty
    try:
        resp = httpx.get(f"{BASE_URL}/admin/users/{username}/activity", timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return empty
    sessions = [
        (f"{s['name']} ({s['message_count']} msg) — {_fmt_ts(s['last_message_at']) or 'no messages'}",
         s["id"])
        for s in data.get("sessions", [])
    ]
    quizzes = [
        [q["topic"], q["score"], q["total"], _fmt_ts(q["created_at"])]
        for q in data.get("quizzes", [])
    ]
    return gr.update(choices=sessions, value=None), quizzes, []


def load_student_transcript(username, session_id):
    """Read-only transcript of one of the student's sessions."""
    if not username or not session_id:
        return []
    try:
        resp = httpx.get(f"{BASE_URL}/admin/users/{username}/sessions/{session_id}", timeout=15)
        resp.raise_for_status()
        messages = resp.json().get("messages", [])
    except Exception as e:
        return [{"role": "assistant", "content": f"⚠️ Could not load this session: {e}"}]
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def new_chat():
    """Create a new session, clear the chat, and refresh the session list."""
    try:
        session = api_create_session()
        session_id = session["id"]
    except Exception as e:
        return [], gr.update(), None, f"Failed to create session: {e}", ""

    choices = fetch_sessions()
    return (
        [],
        gr.update(choices=choices, value=session_id),
        session_id,
        "",
        "",
    )


def switch_session(session_id):
    """Load the selected session's history into the chatbot."""
    if not session_id:
        return [], None, ""
    try:
        messages = api_get_session(session_id)
        history = [{"role": m["role"], "content": m["content"]} for m in messages]
        resp = httpx.get(f"{BASE_URL}/sessions/{session_id}", timeout=10)
        name = resp.json().get("name", "")
    except Exception:
        history = []
        name = ""
    return history, session_id, name


def rename_session(session_id, new_name):
    if not session_id or not new_name.strip():
        update = gr.update()
        return update, update
    try:
        api_rename_session(session_id, new_name.strip())
    except Exception:
        pass
    choices = fetch_sessions()
    update = gr.update(choices=choices, value=session_id)
    return update, update


def delete_session(session_id):
    if not session_id:
        return [], gr.update(choices=[], value=None), None, ""
    try:
        api_delete_session(session_id)
    except Exception:
        pass
    choices = fetch_sessions()
    first_id = choices[0][1] if choices else None
    history = []
    name = ""
    if first_id:
        try:
            messages = api_get_session(first_id)
            history = [{"role": m["role"], "content": m["content"]} for m in messages]
            resp = httpx.get(f"{BASE_URL}/sessions/{first_id}", timeout=10)
            name = resp.json().get("name", "")
        except Exception:
            pass
    return (
        history,
        gr.update(choices=choices, value=first_id),
        first_id,
        name,
    )


def ask_question(
    question, search_web, session_id, chat_history
) -> Generator:
    if not question.strip():
        notice = "⚠️ Please enter a question."
        yield (
            chat_history + [{"role": "assistant", "content": notice}], [], [],
            gr.update(visible=False), gr.update(visible=False),
            gr.update(),
        )
        return

    active_session_id = session_id
    if not active_session_id:
        try:
            active_session_id = api_create_session()["id"]
        except Exception:
            active_session_id = None

    # Immediately show user message + thinking indicator so the browser
    # has something to render while the cloud model starts responding.
    pending = chat_history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "▌"},
    ]
    yield (
        pending, [], [],
        gr.update(visible=False), gr.update(visible=False),
        gr.update(),
    )

    current_answer = ""
    sources: list = []
    web_sources: list = []

    try:
        with httpx.stream(
            "POST",
            f"{BASE_URL}/chat",
            json={
                "question": question,
                # Omitted/empty means "search every uploaded document" (main.py).
                "search_web": search_web,
                "session_id": active_session_id,
            },
            timeout=_STREAM_TIMEOUT,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                try:
                    event = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")
                if etype == "token":
                    piece = event.get("content", "")
                    words = _WORD_SPLIT_RE.findall(piece) or [piece]
                    for i, word in enumerate(words):
                        if not word:
                            continue
                        current_answer += word
                        # Re-rendering the whole markdown on every word makes the
                        # browser crawl on long answers, so update in small batches.
                        if (i + 1) % 6 and i != len(words) - 1:
                            continue
                        updated = chat_history + [
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": current_answer + "▌"},
                        ]
                        yield (
                            updated, [], [],
                            gr.update(visible=False), gr.update(visible=False),
                            gr.update(),
                        )
                        time.sleep(_TYPEWRITER_DELAY_SECONDS)
                elif etype == "clear":
                    current_answer = ""
                elif etype == "done":
                    sources = event.get("sources", [])
                    web_sources = event.get("web_sources", [])
                    links = [
                        f"- [{s.get('title') or s['href']}]({s['href']})"
                        for s in (web_sources or [])
                        if s.get("href")
                    ]
                    if links:
                        current_answer += "\n\n**Web sources:**\n" + "\n".join(links)
                    break
                elif etype == "error":
                    current_answer = f"Error: {event.get('content', 'Unknown error')}"
                    break

    except Exception as exc:
        current_answer = f"Request failed: {str(exc)}"

    final_history = chat_history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": current_answer or "(no response)"},
    ]
    choices = fetch_sessions()
    yield (
        final_history,
        sources,
        web_sources,
        gr.update(visible=bool(sources)),
        gr.update(visible=bool(web_sources)),
        gr.update(choices=choices, value=active_session_id),
    )


# ── Layout ─────────────────────────────────────────────────────────────────────

with gr.Blocks(title="COM BOT") as demo:
    gr.Markdown("## COM BOT")

    current_session_id = gr.State(None)

    with gr.Tabs():
        with gr.Tab("Chat & Documents"):
            with gr.Row():
                # ── Left sidebar ──────────────────────────────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("### Documents")
                    file_input = gr.File(
                        label="Upload PDF or PPTX",
                        file_types=[".pdf", ".pptx"],
                    )
                    upload_btn = gr.Button("Upload & Ingest")
                    status_box = gr.Textbox(label="Status", interactive=False)
                    documents_dropdown = gr.Dropdown(
                        label="Ingested Documents (all are searched automatically)",
                        choices=[],
                        value=None,
                        interactive=True,
                    )
                    delete_doc_btn = gr.Button("Delete Selected Document", variant="stop")
                    web_search_toggle = gr.Checkbox(
                        label="Search internet if not found in documents",
                        value=False,
                    )

                    gr.Markdown("---")
                    gr.Markdown("### Chat Sessions")
                    new_chat_btn = gr.Button("+ New Chat", variant="primary")
                    sessions_radio = gr.Radio(
                        label="",
                        choices=[],
                        value=None,
                        interactive=True,
                    )
                    with gr.Row():
                        rename_box = gr.Textbox(
                            label="Rename session",
                            placeholder="New name…",
                            scale=3,
                            show_label=False,
                        )
                        rename_btn = gr.Button("Rename", scale=1)
                        delete_btn = gr.Button("Delete", scale=1, variant="stop")

                # ── Main chat area ────────────────────────────────────────────────────
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(label="Chat", height=500)
                    question_box = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask something about your uploaded document(s)…",
                    )
                    ask_btn = gr.Button("Ask", variant="primary")
                    sources_json = gr.JSON(label="Document Sources", visible=False)
                    web_sources_json = gr.JSON(label="Web Sources", visible=False)

        # ── Students page: accounts + activity ────────────────────────────────────
        with gr.Tab("Students") as students_tab:
            gr.Markdown("### Student accounts & token allowances")
            accounts_table = gr.Dataframe(
                headers=["Username", "Used (24h window)", "Daily limit", "Remaining", "Created"],
                value=[],
                interactive=False,
            )
            with gr.Row():
                account_dropdown = gr.Dropdown(label="Account", choices=[], value=None, scale=2)
                amount_box = gr.Number(label="Tokens", value=150000, precision=0, scale=1)
            with gr.Row():
                add_tokens_btn = gr.Button("Add tokens to daily limit")
                set_limit_btn = gr.Button("Set daily limit to this amount")
                reset_usage_btn = gr.Button("Reset usage now (restart 24h window)")
                delete_account_btn = gr.Button("Delete account", variant="stop")
            accounts_status = gr.Markdown("")
            refresh_accounts_btn = gr.Button("Refresh accounts")


            gr.Markdown("---")
            gr.Markdown("### Student activity")
            gr.Markdown(
                "Counts are for today (Central Time, Chicago). "
                "Tokens are for each student's current window."
            )
            activity_table = gr.Dataframe(
                headers=["Student", "Chats today", "MCQs today", "Tokens used (window)", "Last activity"],
                value=[],
                interactive=False,
            )
            refresh_activity_btn = gr.Button("Refresh activity")
            with gr.Row():
                activity_student = gr.Dropdown(label="Student", choices=[], value=None, scale=1)
                activity_sessions = gr.Dropdown(
                    label="Chat sessions (newest first)", choices=[], value=None, scale=2
                )
            activity_quizzes = gr.Dataframe(
                label="Quiz history",
                headers=["Topic", "Score", "Out of", "Taken"],
                value=[],
                interactive=False,
            )
            activity_transcript = gr.Chatbot(label="Session transcript (read-only)", height=400)

        # ── Analytics page: usage trends + top questions ──────────────────────────
        with gr.Tab("Analytics") as analytics_tab:
            gr.Markdown(
                "### Usage analytics (all students)\n"
                "Days are Central Time (Chicago). Tokens and interactions come from recorded usage."
            )
            with gr.Row():
                analytics_days = gr.Dropdown(
                    label="Period (days)", choices=[7, 14, 30, 60, 90], value=30, scale=1
                )
                refresh_analytics_btn = gr.Button("Refresh analytics", scale=1)
            tokens_plot = gr.LinePlot(
                x="Date", y="Tokens", title="Tokens used per day", height=280
            )
            interactions_plot = gr.BarPlot(
                x="Date", y="Count", color="Type", title="Interactions per day", height=280
            )
            daily_table = gr.Dataframe(
                label="Daily totals",
                headers=["Date", "Chats", "MCQs", "Tokens", "Active students"],
                value=[],
                interactive=False,
            )
            gr.Markdown("### Most frequently asked questions")
            gr.Markdown(
                "Questions are grouped when they match exactly after ignoring case and punctuation."
            )
            top_questions_table = gr.Dataframe(
                headers=["Question", "Times asked", "Students", "Last asked"],
                value=[],
                interactive=False,
                wrap=True,
            )

    # ── Wiring ────────────────────────────────────────────────────────────────

    def refresh_on_load():
        table, choices = refresh_accounts()
        return (
            gr.update(choices=get_collections()), gr.update(choices=fetch_sessions()),
            table, choices,
        )

    demo.load(
        fn=refresh_on_load,
        inputs=[],
        outputs=[documents_dropdown, sessions_radio, accounts_table, account_dropdown],
    )

    refresh_accounts_btn.click(
        fn=refresh_accounts, inputs=[], outputs=[accounts_table, account_dropdown]
    )
    _activity_refresh = dict(
        fn=refresh_activity, inputs=[], outputs=[activity_table, activity_student]
    )
    students_tab.select(**_activity_refresh)
    refresh_activity_btn.click(**_activity_refresh)
    activity_student.change(
        fn=load_student_activity,
        inputs=[activity_student],
        outputs=[activity_sessions, activity_quizzes, activity_transcript],
    )
    activity_sessions.change(
        fn=load_student_transcript,
        inputs=[activity_student, activity_sessions],
        outputs=[activity_transcript],
    )

    _analytics_refresh = dict(
        fn=refresh_analytics,
        inputs=[analytics_days],
        outputs=[tokens_plot, interactions_plot, daily_table, top_questions_table],
    )
    analytics_tab.select(**_analytics_refresh)
    refresh_analytics_btn.click(**_analytics_refresh)
    analytics_days.change(**_analytics_refresh)

    _account_io = dict(
        inputs=[account_dropdown, amount_box],
        outputs=[accounts_status, accounts_table, account_dropdown],
    )
    add_tokens_btn.click(fn=lambda u, a: account_action("add-tokens", u, a), **_account_io)
    set_limit_btn.click(fn=lambda u, a: account_action("set-limit", u, a), **_account_io)
    reset_usage_btn.click(fn=lambda u, a: account_action("reset-usage", u, a), **_account_io)
    delete_account_btn.click(fn=lambda u, a: account_action("delete", u, a), **_account_io)

    upload_btn.click(
        fn=upload_file,
        inputs=[file_input],
        outputs=[status_box, documents_dropdown],
    )

    delete_doc_btn.click(
        fn=delete_document,
        inputs=[documents_dropdown],
        outputs=[status_box, documents_dropdown],
    )

    new_chat_btn.click(
        fn=new_chat,
        inputs=[],
        outputs=[chatbot, sessions_radio, current_session_id, rename_box, question_box],
    )

    sessions_radio.change(
        fn=switch_session,
        inputs=[sessions_radio],
        outputs=[chatbot, current_session_id, rename_box],
    )

    rename_btn.click(
        fn=rename_session,
        inputs=[current_session_id, rename_box],
        outputs=[sessions_radio, sessions_radio],
    )

    delete_btn.click(
        fn=delete_session,
        inputs=[current_session_id],
        outputs=[chatbot, sessions_radio, current_session_id, rename_box],
    )

    ask_btn.click(
        fn=ask_question,
        inputs=[question_box, web_search_toggle, current_session_id, chatbot],
        outputs=[
            chatbot, sources_json, web_sources_json,
            sources_json, web_sources_json,
            sessions_radio,
        ],
    )

demo.queue(default_concurrency_limit=10)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
